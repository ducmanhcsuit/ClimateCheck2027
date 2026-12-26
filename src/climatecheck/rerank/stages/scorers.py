# ---------- Score store: mỗi scorer chấm một lần, ghi theo shard claim để resume giữa các phiên ----------
SCORE_DIR = CACHE_DIR / "scores"
SCORES = {}  # tên cột -> {(claim key, chỉ số abstract): điểm}
SCORER_INFO = defaultdict(lambda: {"shards": 0, "pairs": 0, "computed_shards": 0, "reused_pairs": 0})


def plan_scorer(name, signature, pairs_of):
    keys = [k for k in CLAIM_ORDER if pairs_of.get(k)]
    shards = []
    for shard in batches(keys, SHARD_CLAIMS):
        payload = [(k, list(pairs_of[k])) for k in shard]
        digest = fingerprint([name, signature, [(k[0], k[1], [doc_ids[i] for i in idxs]) for k, idxs in payload]])
        shards.append((SCORE_DIR / name / f"{digest[:40]}.npz", payload))
    return shards


def load_shard(path, payload, columns):
    data = np.load(path, allow_pickle=False)
    flat = [(k, i) for k, idxs in payload for i in idxs]
    if data["score"].shape != (len(flat), len(columns)) or data["doc_id"].tolist() != [doc_ids[i] for _, i in flat]:
        raise ValueError(f"Shard {path} không khớp; xóa tệp này rồi chạy lại.")
    return {c: dict(zip(flat, data["score"][:, j].tolist())) for j, c in enumerate(columns)}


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
        for c, values in load_shard(path, payload, columns).items():
            result[c].update(values)
    info = SCORER_INFO[name]
    info["shards"] += len(shards)
    info["pairs"] += sum(len(v) for _, p in shards for _, v in p)
    info["computed_shards"] += len(missing)
    return result


def delta_pairs(pairs_of, known):
    todo = {k: [i for i in v if (k, i) not in known] for k, v in pairs_of.items()}
    return {k: v for k, v in todo.items() if v}


def cached_scores(name, signature, pairs_of, columns):
    """Điểm của những shard ĐÃ có trong cache theo kế hoạch pairs_of; shard thiếu thì bỏ qua, không chấm."""
    result = {c: {} for c in columns}
    for path, payload in plan_scorer(name, signature, pairs_of):
        if path.is_file():
            for c, values in load_shard(path, payload, columns).items():
                result[c].update(values)
    return result


# ---------- Kho điểm theo cặp (V5): điểm của phần mở rộng được lưu theo từng cặp, nên pool nào cũng dùng lại được ----------
def pair_folder(label, signature):
    return CACHE_DIR / "pairs" / label / fingerprint(signature)[:32]


def load_pairs(label, signature, columns):
    found = {c: {} for c in columns}
    for path in sorted(pair_folder(label, signature).glob("*.npz")):
        data = np.load(path, allow_pickle=False)
        if data["columns"].tolist() != list(columns):
            raise ValueError(f"{path}: cột điểm khác mã hiện tại")
        pairs = [((lang, qid), id_to_row[d]) for lang, qid, d in zip(data["lang"].tolist(), data["claim_id"].tolist(), data["doc_id"].tolist())]
        for j, c in enumerate(columns):
            found[c].update(zip(pairs, data["score"][:, j].tolist()))
    return found


def save_pairs(label, signature, result, pairs, columns):
    if not pairs:
        return
    pairs = sorted(pairs)
    path = pair_folder(label, signature) / f"{RUN_ID}-{fingerprint([[*k, i] for k, i in pairs])[:12]}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, columns=np.asarray(columns), lang=np.asarray([k[0] for k, _ in pairs]), claim_id=np.asarray([k[1] for k, _ in pairs]),
                            doc_id=np.asarray([doc_ids[i] for _, i in pairs], dtype="int64"),
                            score=np.asarray([[result[c][p] for c in columns] for p in pairs], dtype="float64"))
    temp.replace(path)


def reuse_scores(label, signature, result, layers, old, columns, lookup):
    """Nạp điểm đã có cho cặp ở layers[1:]: trước hết từ kho theo cặp, rồi từ shard của các phiên V4.

    Tên shard V4 phụ thuộc cả lô cặp, nên phải dựng lại đúng kế hoạch của phiên cũ. Phiên A-D chấm phần ngoài lớp đầu; V4.4 chấm
    phần còn lại sau khi đã lấy điểm của A-D. Vì vậy dò hai lượt: lượt đầu trừ lớp đầu, lượt sau trừ thêm điểm của phiên khác.
    Chỉ giữ cặp thuộc layers, nên kết quả không có thêm cặp nào so với khi chấm mới. Trả về các cặp lấy từ kho."""
    first = set(result[columns[0]])
    wanted = {(k, i) for pairs_of in layers[1:] for k, v in pairs_of.items() for i in v} - first

    def keep(found):
        for c in columns:
            result[c].update({p: v for p, v in found[c].items() if p in wanted and p not in result[c]})

    keep(load_pairs(label, signature, columns))
    stored = set(result[columns[0]]) - first
    if old and len(stored) < len(wanted):
        found_by = [lookup(delta_pairs(pairs_of, first)) for pairs_of in old]
        for found in found_by:
            keep(found)
        for n, pairs_of in enumerate(old):
            others = first.union(*(found[columns[0]] for m, found in enumerate(found_by) if m != n))
            keep(lookup(delta_pairs(pairs_of, others)))
    reused = len(result[columns[0]]) - len(first)
    SCORER_INFO[label]["reused_pairs"] += reused
    if wanted:
        print(f"{label}: dùng lại {reused:,}/{len(wanted):,} cặp mở rộng ({len(stored):,} từ kho V5, {reused - len(stored):,} từ shard V4)", flush=True)
    return stored


def run_layers(name, role, signature, layers, score_batch, columns, batch_size, tuned=None, old=()):
    """Chấm lần lượt từng lớp cặp; lớp sau chỉ chấm cặp chưa có điểm (delta). Lớp đầu giữ nguyên kế hoạch shard
    của v3, nên shard v3 trong cache được dùng lại; mỗi lớp delta có shard riêng (digest theo cặp).
    old: tập cặp của các phiên trước, để lấy lại điểm đã chấm trước khi chấm lớp delta."""
    result = {c: {} for c in columns}
    for n, pairs_of in enumerate(layers):
        if n == 1:
            first = set(result[columns[0]])
            stored = reuse_scores(name, signature, result, layers, old, columns, lambda todo: cached_scores(name, signature, todo, columns))
        todo = delta_pairs(pairs_of, result[columns[0]])
        if todo:
            for c, values in run_scorer(name, role, signature, todo, score_batch, columns, batch_size, tuned).items():
                result[c].update(values)
    if len(layers) > 1:
        save_pairs(name, signature, result, set(result[columns[0]]) - first - stored, columns)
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
POOL_LAYERS = [POOL_BASE, POOL]  # pool gốc (shard v3) rồi phần mở rộng v4
for suffix, view in VIEW_SUFFIX.items():
    SCORES.update(run_layers(f"bge0_{suffix}", "rank", [model_ids["rank"], RANK_LENGTH, text_sig(view), "ce-v1"],
                             POOL_LAYERS, ce_scorer(view), [f"bge0_{suffix}"], RANK_BATCH, old=OLD_POOLS))
SCORES.update(run_layers("minilm_en", "rank_en", [model_ids["rank_en"], RANK_LENGTH, text_sig(VIEWS[0]), "ce-v1"],
                         POOL_LAYERS, ce_scorer(VIEWS[0]), ["minilm_en"], MINI_BATCH, old=OLD_POOLS))


def order_by(key, column, pool=None):
    """Pool của claim sắp theo cột giảm dần; cặp chưa có điểm bị loại khỏi danh sách này."""
    pool = POOL[key] if pool is None else pool
    if column == "pool":
        return pool
    values = SCORES[column]
    present = [i for i in pool if (key, i) in values]
    return sorted(present, key=lambda i: (-values[key, i], doc_ids[i]))


def rrf_rank(key, spec, pool=None):
    pool = POOL[key] if pool is None else pool
    order = rrf([(w, order_by(key, c, pool)) for c, w in spec], k=20)
    seen = set(order)
    return order + [i for i in pool if i not in seen]


# Cascade zero-shot trên POOL GỐC (đúng v3): kế hoạch shard Qwen/NLI/BGE-ft và negative fine-tune dựa trên nó,
# nên cache v3 dùng lại được. Không học gì.
CASCADE = {k: rrf_rank(k, V2_RRF, POOL_BASE[k]) for k in CLAIM_ORDER}
VALIDATION["cascade_recall"] = {lang: {cut: recall_at(by_lang(train_keys, lang), CASCADE, cut) for cut in (10, 30, 60, 100, 200)}
                                for lang in LANGUAGES}
print("Recall cascade zero-shot (train):", json.dumps(VALIDATION["cascade_recall"]))


# ---------- Hàm feature dùng chung (cascade học được ở đây và bảng feature ở 09) ----------
def claim_stats(values, gids):
    """z-score, hạng phần trăm (1 = cao nhất), khoảng cách tới max, trong từng claim; NaN giữ nguyên."""
    s = pd.Series(values)
    grouped = s.groupby(gids)
    std = grouped.transform("std").fillna(0).replace(0, 1)
    return (((s - grouped.transform("mean")) / std).to_numpy(), grouped.rank(pct=True, ascending=False).to_numpy(),
            (grouped.transform("max") - s).to_numpy())


def retrieval_features(row_keys_):
    """Vị trí trong pool, nguồn pool, điểm RRF, hạng/điểm từng nhánh, số nhánh đưa abstract vào top 50."""
    out = {}
    pool_rank = {(k, i): r for k in CLAIM_ORDER for r, i in enumerate(POOL[k], start=1)}
    out["pool_rank"] = np.log1p([pool_rank[p] for p in row_keys_])
    out["pool_src"] = np.asarray([POOL_SOURCE[p] for p in row_keys_], dtype="float32")
    pool_score = {}
    for k in CLAIM_ORDER:
        contrib = defaultdict(float)
        for w, ranking in branch_views(k):
            for r, i in enumerate(ranking, start=1):
                contrib[i] += w / (RRF_K + r)
        pool_score.update({(k, i): contrib[i] for i in POOL[k]})
    out["pool_rrf"] = np.asarray([pool_score[p] for p in row_keys_])
    top50 = np.zeros(len(row_keys_), dtype="float32")
    for branch in sorted(BRANCHES):
        rank_of, score_of = {}, {}
        for k in CLAIM_ORDER:
            idxs, scores = BRANCHES[branch][k]
            rank_of.update({(k, i): r for r, i in enumerate(idxs, start=1)})
            score_of.update({(k, i): s for i, s in zip(idxs, scores)})
        ranks = np.asarray([rank_of.get(p, np.nan) for p in row_keys_], dtype="float32")
        out[f"rank_{branch}"] = np.log1p(ranks)
        out[f"score_{branch}"] = np.asarray([score_of.get(p, np.nan) for p in row_keys_], dtype="float32")
        top50 += np.nan_to_num(ranks, nan=1e9) <= 50
    out["n_top50"] = top50
    return out


# ---------- v4: cascade học được (STAGE1) chọn thêm ứng viên cho scorer đắt ----------
# LightGBM LambdaRank OOF trên feature rẻ, có cho mọi cặp trong pool (truy hồi, prior, bge0, minilm). Thứ hạng
# train là out-of-fold, test là trung bình 5 model fold, nên quy tắc chọn giống nhau cho train và test.
STAGE1_RANK = {}
if STAGE1:
    s1_keys = [(k, i) for k in CLAIM_ORDER for i in POOL[k]]
    gid_of = {k: g for g, k in enumerate(CLAIM_ORDER)}
    s1_gids = np.asarray([gid_of[k] for k, _ in s1_keys], dtype="int32")
    cols = retrieval_features(s1_keys)
    for column in ("bge0_orig", "bge0_en", "minilm_en"):
        raw = np.asarray([SCORES[column].get(p, np.nan) for p in s1_keys], dtype="float32")
        cols[column] = raw
        cols[f"{column}__z"], cols[f"{column}__rk"], cols[f"{column}__gap"] = claim_stats(raw, s1_gids)
    names = sorted(cols)
    base = np.stack([np.asarray(cols[n], dtype="float32") for n in names], 1)
    y1 = np.asarray([2 if SPLIT[k] == "train" and judgments[k].get(i) in LABELS[:2] else
                     1 if SPLIT[k] == "train" and i in judgments[k] else 0 for k, i in s1_keys], dtype="int8")
    is_test1 = np.asarray([SPLIT[k] == "test" for k, _ in s1_keys])
    fold1 = np.asarray([-1 if SPLIT[k] == "test" else FOLD[k[1]] for k, _ in s1_keys])
    s1_sig = fingerprint(["stage1-v1", hashlib.sha256(base.tobytes()).hexdigest(), names,
                          hashlib.sha256(y1.tobytes()).hexdigest(), PRIOR_KNN, N_FOLDS, SEED, LGBM_PARAMS, len(s1_keys)])
    s1_path = CACHE_DIR / "stage1" / f"{s1_sig[:40]}.json"
    if s1_path.is_file():
        saved = json.loads(s1_path.read_text())
        STAGE1_RANK = {(lang, qid): [id_to_row[d] for d in order] for lang, qid, order in saved}
    else:
        score1 = np.zeros(len(s1_keys))
        for f in range(N_FOLDS):
            prior = PRIOR.columns(s1_keys, f)
            X = np.hstack([base, np.stack([prior[c] for c in PriorIndex.COLUMNS], 1)])
            held, inner = fold1 == f, fold1 == (f + 1) % N_FOLDS
            fit = ~is_test1 & ~held & ~inner
            params = dict(LGBM_PARAMS, seed=SEED, deterministic=True, num_threads=4)
            sizes = lambda m: np.unique(s1_gids[m], return_counts=True)[1]
            model = lgb.train(params, lgb.Dataset(X[fit], y1[fit], group=sizes(fit)), LGBM_ROUNDS,
                              valid_sets=[lgb.Dataset(X[inner], y1[inner], group=sizes(inner))],
                              callbacks=[lgb.early_stopping(LGBM_EARLY_STOP, verbose=False), lgb.log_evaluation(0)])
            pred = model.predict(X, num_iteration=model.best_iteration)
            score1[held] = pred[held]
            score1[is_test1] += pred[is_test1] / N_FOLDS
        order = np.lexsort((np.asarray([doc_ids[i] for _, i in s1_keys]), -score1, s1_gids))
        for j in order:
            STAGE1_RANK.setdefault(s1_keys[j][0], []).append(s1_keys[j][1])
        depth = max(QWEN_POOL, NLI_POOL, FT_POOL, QWEN_EN_POOL)
        s1_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = s1_path.with_suffix(".tmp")
        tmp.write_text(json.dumps([[k[0], k[1], [doc_ids[i] for i in v[:depth]]] for k, v in STAGE1_RANK.items()]))
        tmp.replace(s1_path)
    VALIDATION["stage1_recall"] = {lang: {cut: recall_at(by_lang(train_keys, lang), STAGE1_RANK, cut) for cut in (10, 30, 60, 100)}
                                   for lang in LANGUAGES}
    print("Recall cascade học được (train, OOF):", json.dumps(VALIDATION["stage1_recall"]))


def eligible(key, depth):
    """Ứng viên cho scorer đắt: top-depth của cascade zero-shot (như v3), hợp với top-depth của cascade học được."""
    items = CASCADE[key][:depth]
    if STAGE1:
        items = list(dict.fromkeys(items + STAGE1_RANK[key][:depth]))
    return items


# v4.4: cascade học được của các phiên trước (tệp stage1/ trong cache), chỉ để tìm lại shard điểm cũ của scorer đắt.
OLD_STAGE1 = []
if STAGE1:
    for path in sorted((CACHE_DIR / "stage1").glob("*.json")):
        saved = {(lang, qid): ds for lang, qid, ds in json.loads(path.read_text())}
        if path != s1_path and set(saved) == set(CLAIM_ORDER):
            OLD_STAGE1.append({k: [id_to_row[d] for d in ds] for k, ds in saved.items()})


def old_eligible(depth):
    """Tập eligible(k, depth) của từng phiên trước."""
    return [{k: list(dict.fromkeys(CASCADE[k][:depth] + rank[k][:depth])) for k in CLAIM_ORDER} for rank in OLD_STAGE1]


# Tập cặp mà feature của từng scorer được phép lấy (cùng một quy tắc cho train và test, xem features).
ELIGIBLE = {"bge0": None, "minilm": None}  # None = mọi cặp trong pool


# ---------- Qwen3-Reranker-4B zero-shot (claim gốc như qwen4 của v2; tùy chọn thêm bản dịch) ----------
def qwen_logits(pairs, texts, tokenizer, model, device):
    """logit(yes) - logit(no) cho từng cặp; dùng chung cho chấm zero-shot, huấn luyện LoRA và chấm qwenft."""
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
        header = f"<Instruct>: {QWEN_INSTRUCTION}\n<Query>: {texts[key]}\n<Document>: "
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
    return scores[:, 1] - scores[:, 0]


def qwen_scorer(texts):
    return lambda pairs, tokenizer, model, device: qwen_logits(pairs, texts, tokenizer, model, device).cpu().numpy()[:, None]


if "qwen4" in NEEDED_SCORERS:
    ELIGIBLE["qwen4_orig"] = {k: eligible(k, QWEN_POOL) for k in CLAIM_ORDER}
    SCORES.update(run_layers("qwen4_orig", "qwen", [model_ids["qwen"], QWEN_LENGTH, QWEN_INSTRUCTION, text_sig("original"), "yesno-v1"],
                             [{k: CASCADE[k][:QWEN_POOL] for k in CLAIM_ORDER}, ELIGIBLE["qwen4_orig"]],
                             qwen_scorer(claims), ["qwen4_orig"], QWEN_BATCH, old=old_eligible(QWEN_POOL)))
    if QWEN_EN_POOL:
        ELIGIBLE["qwen4_en"] = {k: eligible(k, QWEN_EN_POOL) for k in CLAIM_ORDER}
        SCORES.update(run_layers("qwen4_en", "qwen", [model_ids["qwen"], QWEN_LENGTH, QWEN_INSTRUCTION, text_sig(VIEWS[0]), "yesno-v1"],
                                 [ELIGIBLE["qwen4_en"]], qwen_scorer(english), ["qwen4_en"], QWEN_BATCH))


# ---------- NLI zero-shot: abstract đầy đủ + cửa sổ bằng chứng (như v2) ----------
def evidence(key, idx, texts):
    doc, title = documents[idx], doc_titles[idx]
    abstract = doc[len(title) + 2:] if title else doc
    sentences = re.split(r"(?<=[.!?])\s+", abstract)
    if len(sentences) <= 3:
        return doc
    words = set(terms(texts[key]))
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


def nli_logits(pairs, tokenizer, model, device, window=False, texts=english):
    tokens = tokenizer([evidence(k, i, texts) if window else documents[i] for k, i in pairs], [texts[k] for k, _ in pairs],
                       padding=True, truncation="only_first", max_length=NLI_LENGTH, return_tensors="pt").to(device)
    logits = model(**tokens).logits.float()[:, label_columns(model)]
    if not torch.isfinite(logits).all():
        raise ValueError("Logit NLI không hữu hạn")
    return logits


def nli_batch(pairs, tokenizer, model, device, texts=english):
    full = nli_logits(pairs, tokenizer, model, device, texts=texts).softmax(-1)
    win = nli_logits(pairs, tokenizer, model, device, window=True, texts=texts).softmax(-1)
    return torch.cat([full, win], dim=1).cpu().numpy()


NLI_SIG = [model_ids.get("nli"), NLI_LENGTH, text_sig(VIEWS[0]), "full+window-v1"]
# Lớp 1 đúng như v3 (top NLI_POOL của cascade zero-shot + cặp train có annotation); lớp 2 là phần thêm của STAGE1.
NLI_PAIRS = {k: list(dict.fromkeys(CASCADE[k][:NLI_POOL] + sorted(judgments.get(k, {})))) for k in CLAIM_ORDER}
ELIGIBLE["nli0"] = ELIGIBLE["nliFT"] = {k: eligible(k, NLI_POOL) for k in CLAIM_ORDER}
NLI_LAYERS = [NLI_PAIRS, ELIGIBLE["nli0"]]


def add_nli0(layers, suffix="", old=()):
    found = run_layers(f"nli0{suffix}", "nli", NLI_SIG, layers, nli_batch, NLI_COLUMNS, NLI_BATCH, old=old)
    for c in NLI_COLUMNS:
        SCORES.setdefault(f"nli0_{c}", {}).update(found[c])


if "nli0" in NEEDED_SCORERS:
    add_nli0(NLI_LAYERS, old=old_eligible(NLI_POOL))
print("Score store:", json.dumps(SCORER_INFO))
