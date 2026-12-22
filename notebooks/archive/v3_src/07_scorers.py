%%cc_stage 07_scorers
# ---------- Score store: mỗi scorer chấm một lần, ghi theo shard claim để resume giữa các phiên ----------
SCORE_DIR = CACHE_DIR / "scores"
SCORES = {}  # tên cột -> {(claim key, chỉ số abstract): điểm}
SCORER_INFO = {}


def plan_scorer(name, signature, pairs_of):
    keys = [k for k in CLAIM_ORDER if pairs_of.get(k)]
    shards = []
    for shard in batches(keys, SHARD_CLAIMS):
        payload = [(k, list(pairs_of[k])) for k in shard]
        digest = fingerprint([name, signature, [(k[0], k[1], [doc_ids[i] for i in idxs]) for k, idxs in payload]])
        shards.append((SCORE_DIR / name / f"{digest[:40]}.npz", payload))
    return shards


def run_scorer(name, role, signature, pairs_of, score_batch, columns, batch_size, tuned=None):
    """score_batch(pairs, tokenizer, model, device) -> mảng (len(pairs), len(columns)). Trả về {cột: {(key, idx): điểm}}."""
    shards = plan_scorer(name, signature, pairs_of)
    missing = [s for s in shards if not s[0].is_file()]
    if missing:
        check_budget(f"chấm {name}")
        print(f"{name}: chấm {len(missing)}/{len(shards)} shard "
              f"({sum(len(v) for _, p in missing for _, v in p):,} cặp)", flush=True)

        def process(job, tokenizer, model, device):
            path, payload = job
            if time.time() > RUN_START + TIME_BUDGET_HOURS * 3600:
                return False
            flat = [(k, i) for k, idxs in payload for i in idxs]
            order = sorted(range(len(flat)), key=lambda j: len(documents[flat[j][1]]))
            out = np.zeros((len(flat), len(columns)), dtype="float32")
            for chunk in batches(order, batch_size):
                out[chunk] = score_batch([flat[j] for j in chunk], tokenizer, model, device)
            if not np.isfinite(out).all():
                raise ValueError(f"{name}: điểm không hữu hạn")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(f".{RUN_ID}.tmp")
            with temp.open("wb") as f:
                np.savez(f, score=out, doc_id=np.asarray([doc_ids[i] for _, i in flat], dtype="int64"))
            temp.replace(path)
            return True

        if not all(parallel_inference(role, missing, process, tuned)):
            raise BudgetExceeded(f"Hết ngân sách thời gian khi chấm {name}; các shard đã xong được giữ trong cache.")
    result = {c: {} for c in columns}
    for path, payload in shards:
        data = np.load(path, allow_pickle=False)
        flat = [(k, i) for k, idxs in payload for i in idxs]
        if data["score"].shape != (len(flat), len(columns)) or data["doc_id"].tolist() != [doc_ids[i] for _, i in flat]:
            raise ValueError(f"Shard {path} không khớp; xóa tệp này rồi chạy lại.")
        for j, c in enumerate(columns):
            result[c].update(zip(flat, data["score"][:, j].tolist()))
    SCORER_INFO[name] = {"shards": len(shards), "pairs": sum(len(v) for _, p in shards for _, v in p),
                         "computed_shards": len(missing)}
    return result


def text_sig(view):
    return fingerprint(sorted((k[0], k[1], t) for k, t in VIEW_TEXT[view].items()))


def ce_logits(pairs, texts, tokenizer, model, device, length):
    tokens = tokenizer([texts[k] for k, _ in pairs], [documents[i] for _, i in pairs], padding=True,
                       truncation="only_second", max_length=length, return_tensors="pt").to(device)
    logits = model(**tokens).logits.float()
    if logits.shape != (len(pairs), 1) or not torch.isfinite(logits).all():
        raise ValueError("Điểm cross-encoder không hợp lệ.")
    return logits[:, 0]


def ce_scorer(view):
    texts = VIEW_TEXT[view]
    return lambda pairs, tokenizer, model, device: ce_logits(pairs, texts, tokenizer, model, device, RANK_LENGTH).cpu().numpy()[:, None]


VIEW_SUFFIX = {"orig": "original", "en": VIEWS[0]}
pool_pairs = {k: POOL[k] for k in CLAIM_ORDER}
for suffix, view in VIEW_SUFFIX.items():
    SCORES.update(run_scorer(f"bge0_{suffix}", "rank", [model_ids["rank"], RANK_LENGTH, text_sig(view), "ce-v1"],
                             pool_pairs, ce_scorer(view), [f"bge0_{suffix}"], RANK_BATCH))
SCORES.update(run_scorer("minilm_en", "rank_en", [model_ids["rank_en"], RANK_LENGTH, text_sig(VIEWS[0]), "ce-v1"],
                         pool_pairs, ce_scorer(VIEWS[0]), ["minilm_en"], MINI_BATCH))


def order_by(key, column):
    """Pool của claim sắp theo cột giảm dần; cặp chưa có điểm bị loại khỏi danh sách này."""
    if column == "pool":
        return POOL[key]
    values = SCORES[column]
    present = [i for i in POOL[key] if (key, i) in values]
    return sorted(present, key=lambda i: (-values[key, i], doc_ids[i]))


def rrf_rank(key, spec):
    order = rrf([(w, order_by(key, c)) for c, w in spec], k=20)
    seen = set(order)
    return order + [i for i in POOL[key] if i not in seen]


# Cascade zero-shot, không học: chọn ứng viên cho các scorer đắt (Qwen, NLI, BGE fine-tune).
CASCADE = {k: rrf_rank(k, V2_RRF) for k in CLAIM_ORDER}
VALIDATION["cascade_recall"] = {lang: {cut: recall_at(by_lang(train_keys, lang), CASCADE, cut) for cut in (10, 30, 60, 100, 200)}
                                for lang in LANGUAGES}
print("Recall cascade zero-shot (train):", json.dumps(VALIDATION["cascade_recall"]))


# ---------- Qwen3-Reranker-4B zero-shot trên top QWEN_POOL của cascade (claim gốc, giống qwen4 của v2) ----------
def qwen_batch(pairs, tokenizer, model, device):
    prefix = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. '
              'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    pre = tokenizer.encode(prefix, add_special_tokens=False)
    post = tokenizer.encode(suffix, add_special_tokens=False)
    yes, no = (tokenizer.convert_tokens_to_ids(t) for t in ("yes", "no"))
    if yes == no or any(t is None or t == tokenizer.unk_token_id for t in (yes, no)):
        raise ValueError("Token yes/no của Qwen không hợp lệ")
    inputs = []
    for key, idx in pairs:
        header = f"<Instruct>: {QWEN_INSTRUCTION}\n<Query>: {claims[key]}\n<Document>: "
        room = QWEN_LENGTH - len(pre) - len(post)
        if len(tokenizer.encode(header, add_special_tokens=False)) >= room:
            raise ValueError("QWEN_LENGTH quá ngắn cho claim và instruction")
        body = tokenizer.encode(header + documents[idx], add_special_tokens=False, truncation=True, max_length=room)
        inputs.append(pre + body + post)
    tokens = tokenizer.pad({"input_ids": inputs, "attention_mask": [[1] * len(x) for x in inputs]},
                           padding=True, return_tensors="pt").to(device)
    hidden = model.model(**tokens, use_cache=False).last_hidden_state[:, -1, :]
    rows_yn = model.get_output_embeddings().weight[[no, yes]]
    scores = torch.nn.functional.linear(hidden, rows_yn).float()
    return (scores[:, 1] - scores[:, 0]).cpu().numpy()[:, None]


if "qwen4" in NEEDED_SCORERS:
    SCORES.update(run_scorer("qwen4_orig", "qwen", [model_ids["qwen"], QWEN_LENGTH, QWEN_INSTRUCTION, text_sig("original"), "yesno-v1"],
                             {k: CASCADE[k][:QWEN_POOL] for k in CLAIM_ORDER}, qwen_batch, ["qwen4_orig"], QWEN_BATCH))


# ---------- NLI zero-shot: abstract đầy đủ + cửa sổ bằng chứng (như v2) ----------
def evidence(key, idx):
    doc, title = documents[idx], doc_titles[idx]
    abstract = doc[len(title) + 2:] if title else doc
    sentences = re.split(r"(?<=[.!?])\s+", abstract)
    if len(sentences) <= 3:
        return doc
    words = set(terms(english[key]))
    overlaps = [len(words.intersection(terms(s))) / max(1, len(terms(s))) ** 0.5 for s in sentences]
    if max(overlaps) == 0:
        return doc
    best = max(range(len(sentences)), key=lambda i: overlaps[i])
    return " ".join(([title] if title else []) + sentences[max(0, best - 1):best + 2])


NLI_NAMES = {"entailment": LABELS[0], "contradiction": LABELS[1], "neutral": LABELS[2]}
NLI_COLUMNS = [f"{part}_{tag}" for part in ("full", "win") for tag in ("S", "R", "N")]


def label_columns(model):
    official = {NLI_NAMES[name.lower()]: int(i) for i, name in model.config.id2label.items()}
    if set(official) != set(LABELS):
        raise ValueError("Nhãn NLI không hợp lệ")
    return [official[label] for label in LABELS]


def nli_logits(pairs, tokenizer, model, device, window=False):
    tokens = tokenizer([evidence(k, i) if window else documents[i] for k, i in pairs], [english[k] for k, _ in pairs],
                       padding=True, truncation="only_first", max_length=NLI_LENGTH, return_tensors="pt").to(device)
    logits = model(**tokens).logits.float()[:, label_columns(model)]
    if not torch.isfinite(logits).all():
        raise ValueError("Logit NLI không hữu hạn")
    return logits


def nli_batch(pairs, tokenizer, model, device):
    full = nli_logits(pairs, tokenizer, model, device).softmax(-1)
    win = nli_logits(pairs, tokenizer, model, device, window=True).softmax(-1)
    return torch.cat([full, win], dim=1).cpu().numpy()


NLI_SIG = [model_ids.get("nli"), NLI_LENGTH, text_sig(VIEWS[0]), "full+window-v1"]
NLI_PAIRS = {k: list(dict.fromkeys(CASCADE[k][:NLI_POOL] + sorted(judgments.get(k, {})))) for k in CLAIM_ORDER}


def add_nli0(pairs_of, suffix=""):
    found = run_scorer(f"nli0{suffix}", "nli", NLI_SIG, pairs_of, nli_batch, NLI_COLUMNS, NLI_BATCH)
    for c in NLI_COLUMNS:
        SCORES.setdefault(f"nli0_{c}", {}).update(found[c])


if "nli0" in NEEDED_SCORERS:
    add_nli0(NLI_PAIRS)
print("Score store:", json.dumps(SCORER_INFO))
