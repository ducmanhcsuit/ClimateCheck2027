# Task 2: gán nhãn cho top 10.
#   "nli0" / "nliFT": NLI, hiệu chỉnh window weight và neutral bias trên các cặp train có annotation (như v3;
#                     điểm e2e trên train vì vậy hơi lạc quan).
#   "stack" (v4): logistic regression 3 lớp trên các cặp train có annotation, OOF theo fold. Feature: xác suất
#                 nli0 + nliFT (đầy đủ, cửa sổ), log S/R, P(không trung tính), điểm reranker, hạng trong
#                 thứ hạng của thí nghiệm. Test = trung bình xác suất của 5 model fold.
#   "stack_llm" (v4.1): như "stack", thêm xác suất A/B/C của LLM gán nhãn (zero-shot, chấm ở đây).
#   "stack_llm2" (v5.7): như "stack_llm", nhưng xác suất lấy từ LLM lớn hơn (llm_t2s) thay cho llm_t2.
#   "stack_llm3" (v5.9): như "stack_llm", nhưng xác suất đọc từ tệp chấm sẵn (T2_Q9_FILE).
def f1_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    counts = np.bincount(y, minlength=3)
    f = []
    for c in range(3):
        tp = ((y == c) & (p == c)).sum()
        fp = ((y != c) & (p == c)).sum()
        fn = ((y == c) & (p != c)).sum()
        f.append(float(2 * tp / max(1, 2 * tp + fp + fn)))
    return {"macro_f1": float(np.mean(f)), "weighted_f1": float(np.dot(counts, f) / max(1, len(y))),
            "f1_per_class": dict(zip(LABELS, f))}


def verifiers_of(name):
    t2 = EXPERIMENTS[name].get("t2", "nli0")
    return ["nli0", "nliFT"] if t2.startswith("stack") else [t2]


# Bổ sung NLI cho cặp top 10 chưa được chấm (ngoài tập NLI đã chấm).
for verifier in sorted({v for n in RUN_EXPERIMENTS for v in verifiers_of(n)}):
    need = defaultdict(set)
    for name in RUN_EXPERIMENTS:
        if verifier not in verifiers_of(name):
            continue
        for ranks in (RESULTS[name]["train_rank"], RESULTS[name]["test_rank"]):
            for k, order in ranks.items():
                need[k].update(i for i in order[:TOP_K] if (k, i) not in SCORES[f"{verifier}_full_N"])
    extra = {k: sorted(v) for k, v in need.items() if v}
    if extra:
        print(f"{verifier}: chấm thêm {sum(map(len, extra.values()))} cặp top 10", flush=True)
        (add_nli0 if verifier == "nli0" else add_nliFT)([extra], suffix="_extra")


# ---------- v4.1: LLM gán nhãn Task 2 (zero-shot, đáp án một chữ cái A/B/C) ----------
# Prompt có claim gốc và bản dịch của CHÍNH claim đó (view chính); không dùng claim ở ngôn ngữ kia.
LLM_T2_SYSTEM = "You are an expert fact-checker for climate science. Judge only from the abstract you are given."
LLM_T2_PROMPT = (
    "Decide whether the scientific abstract provides evidence for or against the claim.\n\n"
    "Claim ({lang}): {claim}\n"
    "Claim (English translation): {english}\n\n"
    "Abstract:\n{abstract}\n\n"
    "Options:\n"
    "A. Supports: the abstract provides evidence that the claim is true.\n"
    "B. Refutes: the abstract provides evidence that the claim is false.\n"
    "C. Not enough information: the abstract does not provide enough evidence to support or refute the claim.\n\n"
    "Answer with a single letter: A, B or C.")
LLM_T2_COLUMNS = ["llm_S", "llm_R", "llm_N"]
LLM_T2_SLOT = "<<<ABSTRACT_SLOT>>>"
LLM_T2_SIG = [model_ids.get("llm_t2"), LLM_T2_LENGTH, LLM_T2_SYSTEM, LLM_T2_PROMPT, LLM_T2_ANSWERS,
              text_sig("original"), text_sig(VIEWS[0]), "abc-first-token-v1"]
_llm_t2_parts = {}


def llm_t2_parts(tokenizer, key):
    """Token của phần prompt trước và sau abstract (theo claim), để cắt riêng abstract cho vừa LLM_T2_LENGTH."""
    cached = _llm_t2_parts.get((id(tokenizer), key))
    if cached is None:
        user = LLM_T2_PROMPT.format(lang=LANG_NAME[key[0]], claim=claims[key], english=english[key], abstract=LLM_T2_SLOT)
        text = tokenizer.apply_chat_template([{"role": "system", "content": LLM_T2_SYSTEM}, {"role": "user", "content": user}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if text.count(LLM_T2_SLOT) != 1:
            raise ValueError("Chat template của llm_t2 làm hỏng chỗ chèn abstract.")
        head, tail = text.split(LLM_T2_SLOT)
        cached = (tokenizer.encode(head, add_special_tokens=False), tokenizer.encode(tail, add_special_tokens=False))
        _llm_t2_parts[id(tokenizer), key] = cached
    return cached


def llm_t2_batch(pairs, tokenizer, model, device):
    answer_ids = [tokenizer.convert_tokens_to_ids(a) for a in LLM_T2_ANSWERS]
    if any(t is None or t == tokenizer.unk_token_id for t in answer_ids) or len(set(answer_ids)) != len(LLM_T2_ANSWERS):
        raise ValueError(f"Đáp án {LLM_T2_ANSWERS} phải là các token khác nhau có trong từ vựng: {answer_ids}")
    inputs = []
    for key, idx in pairs:
        head, tail = llm_t2_parts(tokenizer, key)
        room = LLM_T2_LENGTH - len(head) - len(tail)
        if room < 64:
            raise ValueError("LLM_T2_LENGTH quá ngắn cho prompt và claim")
        inputs.append(head + tokenizer.encode(documents[idx], add_special_tokens=False)[:room] + tail)
    tokens = tokenizer.pad({"input_ids": inputs, "attention_mask": [[1] * len(x) for x in inputs]},
                           padding=True, return_tensors="pt").to(device)
    # Chỉ cần trạng thái ẩn ở vị trí cuối (padding bên trái) nhân với 3 hàng của lm_head: không tính logit cả từ vựng.
    hidden = model.model(**tokens, use_cache=False).last_hidden_state[:, -1, :]
    rows = model.get_output_embeddings().weight[answer_ids]
    logits = torch.nn.functional.linear(hidden, rows).float()
    if not torch.isfinite(logits).all():
        raise ValueError("Logit llm_t2 không hữu hạn")
    return logits.softmax(-1).cpu().numpy()


def score_llm_t2(role, experiments, signature, columns, batch_size):
    """Chấm A/B/C cho các cặp mà `experiments` cần; ghi vào SCORES và VALIDATION["<role>_zero_shot"]."""
    _llm_t2_parts.clear()  # khóa là id(tokenizer), có thể trùng với tokenizer đã giải phóng của model trước
    # Lớp 1: mọi cặp train có annotation (cố định, dùng lại được giữa các phiên). Lớp 2: top 10 test cần gán nhãn.
    llm_layers = [{k: sorted(judgments[k]) for k in train_keys if judgments.get(k)}, defaultdict(set)]
    for name in experiments:
        for k, order in RESULTS[name]["test_rank"].items():
            llm_layers[1][k].update(order[:TOP_K])
    llm_layers[1] = {k: sorted(v) for k, v in llm_layers[1].items()}
    SCORES.update(run_layers(role, role, signature, llm_layers, llm_t2_batch, columns, batch_size))
    # Chẩn đoán: LLM một mình (argmax, không hiệu chỉnh) trên cặp train có annotation.
    VALIDATION[f"{role}_zero_shot"] = {}
    for lang in LANGUAGES:
        pairs = [(k, i) for k in by_lang(train_keys, lang) for i in sorted(judgments[k])]
        probs = np.asarray([[SCORES[c][p] for c in columns] for p in pairs])
        VALIDATION[f"{role}_zero_shot"][lang] = f1_metrics([LABELS.index(judgments[k][i]) for k, i in pairs], probs.argmax(1)) | {
            "pred_share": dict(zip(LABELS, np.bincount(probs.argmax(1), minlength=3).astype(float) / max(1, len(pairs))))}
    print(f"LLM Task 2 zero-shot {MODELS[role][0]} (cặp train có annotation):",
          {l: round(m["macro_f1"], 4) for l, m in VALIDATION[f"{role}_zero_shot"].items()}, flush=True)


LLM_T2_EXPERIMENTS = [n for n in RUN_EXPERIMENTS if EXPERIMENTS[n].get("t2") == "stack_llm"]
if LLM_T2_EXPERIMENTS:
    score_llm_t2("llm_t2", LLM_T2_EXPERIMENTS, LLM_T2_SIG, LLM_T2_COLUMNS, LLM_T2_BATCH)
T2S_COLUMNS = ["llm2_S", "llm2_R", "llm2_N"]
T2S_EXPERIMENTS = [n for n in RUN_EXPERIMENTS if EXPERIMENTS[n].get("t2") == "stack_llm2"]
if T2S_EXPERIMENTS:
    score_llm_t2("llm_t2s", T2S_EXPERIMENTS, [model_ids["llm_t2s"], *LLM_T2_SIG[1:], T2S_QUANT], T2S_COLUMNS, T2S_BATCH)

if T2_Q9:
    # Thứ hạng test có thể khác lúc chấm sẵn. Thiếu cặp thì bỏ các thí nghiệm này và ghi danh sách cần chấm thêm, không làm hỏng cả lượt chạy.
    T2_Q9_EXPERIMENTS = [n for n in RUN_EXPERIMENTS if EXPERIMENTS[n].get("t2") == "stack_llm3"]
    lacking = {n: {(*k, int(doc_ids[i])) for k, order in RESULTS[n]["test_rank"].items() for i in order[:TOP_K] if (k, i) not in T2_Q9_SCORES}
               for n in T2_Q9_EXPERIMENTS}
    absent = sorted(set().union(*lacking.values()))
    VALIDATION["t2_q9"] = {"missing_test_pairs": len(absent), "ran": not absent}
    if absent:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / f"t2_q9_missing-{RUN_ID}.json").write_text(json.dumps(absent), encoding="utf-8")
        dropped = [n for n in T2_Q9_EXPERIMENTS if lacking[n]]  # v5.10: thí nghiệm đủ cặp vẫn chạy
        RUN_EXPERIMENTS = [n for n in RUN_EXPERIMENTS if n not in dropped]
        for n in dropped:
            del RESULTS[n]
        print(f"CẢNH BÁO: điểm Task 2 chấm sẵn thiếu {len(absent)} cặp test, nên BỎ {dropped}. Danh sách cặp cần chấm thêm: submissions/t2_q9_missing-{RUN_ID}.json", flush=True)
    for j, column in enumerate(("llm3_S", "llm3_R", "llm3_N")):
        SCORES[column] = {pair: p[j] for pair, p in T2_Q9_SCORES.items()}


def nli_probs(verifier, pair, w):
    full = np.asarray([SCORES[f"{verifier}_full_{t}"][pair] for t in ("S", "R", "N")])
    win = np.asarray([SCORES[f"{verifier}_win_{t}"][pair] for t in ("S", "R", "N")])
    return (1 - w) * full + w * win


def predict(verifier, pair, w, bias):
    scores = np.log(np.maximum(nli_probs(verifier, pair, w), 1e-8))
    scores[2] += bias
    return int(scores.argmax())


JUDGED_PAIRS = [(k, i) for k in train_keys for i in sorted(judgments[k])]
JUDGED_Y = np.asarray([LABELS.index(judgments[k][i]) for k, i in JUDGED_PAIRS])
CAL_GRID = [(w, b) for w in (0., .25, .5) for b in (-.5, 0., .5)]
CALIBRATION = {}
for verifier in sorted({EXPERIMENTS[n].get("t2", "nli0") for n in RUN_EXPERIMENTS} - {"stack", "stack_llm", "stack_llm2", "stack_llm3"}):
    measures = {str(v): f1_metrics(JUDGED_Y, [predict(verifier, p, *v) for p in JUDGED_PAIRS]) for v in CAL_GRID}
    chosen = max(CAL_GRID, key=lambda v: measures[str(v)]["macro_f1"] + measures[str(v)]["weighted_f1"])
    CALIBRATION[verifier] = {"window_weight": chosen[0], "neutral_bias": chosen[1], "grid": measures}
    print(f"Hiệu chỉnh {verifier}: window={chosen[0]} bias={chosen[1]}",
          {m: round(measures[str(chosen)][m], 4) for m in ("macro_f1", "weighted_f1")})

STACK_SCORERS = ("qwen4_orig", "qwen4_en", "bgeft_en", "bgeft_orig", "bge0_en", "minilm_en")


STACK_LLM = {"stack_llm": "llm_", "stack_llm2": "llm2_", "stack_llm3": "llm3_"}  # bộ gán nhãn -> tiền tố cột xác suất của LLM


def stack_matrix(pairs, ranks, llm=""):
    cols = []
    sources = [f"{v}_{part}_" for v in ("nli0", "nliFT") for part in ("full", "win")] + ([llm] if llm else [])
    for prefix in sources:
        probs = {t: np.asarray([SCORES[f"{prefix}{t}"].get(p, np.nan) for p in pairs]) for t in "SRN"}
        if prefix == llm and np.isnan(probs["S"]).any():
            raise ValueError(f"Thiếu điểm {llm} cho cặp cần gán nhãn (train có annotation hoặc top 10 test).")
        cols += [probs["S"], probs["R"], probs["N"],
                 np.log(probs["S"] + 1e-6) - np.log(probs["R"] + 1e-6), 1 - probs["N"]]
    for column in STACK_SCORERS:
        if column in SCORES:
            cols.append(np.asarray([SCORES[column].get(p, np.nan) for p in pairs]))
    position = {(k, i): r for k, order in ranks.items() for r, i in enumerate(order, start=1)}
    cols.append(np.log1p([position.get(p, 1000) for p in pairs]))
    cols.append(np.asarray([k[0] == "ar" for k, _ in pairs], dtype="float64"))
    return np.stack(cols, 1).astype("float64")


def stack_prepare(M, fit):
    missing = np.isnan(M)
    fill = np.nan_to_num(np.nanmedian(np.where(missing[fit], np.nan, M[fit]), axis=0))
    Z = np.where(missing, fill, M)
    mu, sd = Z[fit].mean(0), Z[fit].std(0)
    sd[sd == 0] = 1
    flags = missing[:, missing[fit].any(0)].astype("float64")
    return np.hstack([(Z - mu) / sd, flags])


def run_stack(result, llm=""):
    """Trả về (nhãn OOF cho cặp train có annotation, nhãn test cho top 10 test)."""
    test_pairs = [(k, i) for k, order in result["test_rank"].items() for i in order[:TOP_K]]
    M_train = stack_matrix(JUDGED_PAIRS, result["train_rank"], llm)
    M_test = stack_matrix(test_pairs, result["test_rank"], llm)
    M = np.vstack([M_train, M_test])
    n = len(JUDGED_PAIRS)
    folds = np.asarray([FOLD[k[1]] for k, _ in JUDGED_PAIRS])
    oof = np.zeros((n, 3))
    test = np.zeros((len(test_pairs), 3))
    for f in range(N_FOLDS):
        fit = np.zeros(len(M), bool)
        fit[:n] = folds != f
        Z = stack_prepare(M, fit)
        model = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced", random_state=SEED)
        model.fit(Z[fit], JUDGED_Y[fit[:n]])
        proba = model.predict_proba(Z)
        held = np.flatnonzero(folds == f)
        oof[held] = proba[held]
        test += proba[n:] / N_FOLDS
    train_labels = dict(zip(JUDGED_PAIRS, (LABELS[c] for c in oof.argmax(1))))
    test_labels = dict(zip(test_pairs, (LABELS[c] for c in test.argmax(1))))
    return train_labels, test_labels, f1_metrics(JUDGED_Y, oof.argmax(1))


for name in RUN_EXPERIMENTS:
    t2 = EXPERIMENTS[name].get("t2", "nli0")
    result = RESULTS[name]
    if t2.startswith("stack"):
        train_labels, result["test_labels"], result["t2_judged_oof"] = run_stack(result, llm=STACK_LLM.get(t2, ""))
    else:
        cal = (CALIBRATION[t2]["window_weight"], CALIBRATION[t2]["neutral_bias"])
        result["test_labels"] = {(k, i): LABELS[predict(t2, (k, i), *cal)] for k, order in result["test_rank"].items() for i in order[:TOP_K]}
        train_labels = {(k, i): LABELS[predict(t2, (k, i), *cal)] for k, order in result["train_rank"].items() for i in order[:TOP_K]}
    result["train_labels"] = train_labels  # stack: chỉ cặp có annotation; nliFT/nli0: chỉ cặp top 10
    e2e, detail = {}, {}
    for lang in LANGUAGES:
        gp = [(k, i) for k in by_lang(train_keys, lang) for i in sorted(judgments[k])]
        top = {k: set(result["train_rank"][k][:TOP_K]) for k in by_lang(train_keys, lang)}
        # Cặp gold không nằm trong top 10 bị tính là NEI (end-to-end).
        y = np.asarray([LABELS.index(judgments[k][i]) for k, i in gp])
        pred = np.asarray([LABELS.index(train_labels.get((k, i), LABELS[2])) if i in top[k] else 2 for k, i in gp])
        e2e[lang] = f1_metrics(y, pred) | {"n_pairs": len(gp)}
        claim_index = {k: j for j, k in enumerate(dict.fromkeys(k for k, _ in gp))}
        detail[lang] = (np.asarray([claim_index[k] for k, _ in gp]), y, pred)
    result["t2_oof_e2e"], result["t2_e2e_detail"] = e2e, detail


# ---------- So sánh Task 2 có ghép cặp: cùng thứ hạng, chỉ khác bộ gán nhãn (ví dụ v4_ens_llm so với v4_ens) ----------
def macro_f1_fast(y, p):
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
    return float(np.mean(2 * np.diag(cm) / np.maximum(1, cm.sum(0) + cm.sum(1))))


def t2_bootstrap(name_a, name_b, lang, rng):
    """Bootstrap theo claim (2,000 mẫu) cho chênh lệch macro-F1 e2e của a so với b trên cùng các cặp gold."""
    claim_a, y, pred_a = RESULTS[name_a]["t2_e2e_detail"][lang]
    claim_b, y_b, pred_b = RESULTS[name_b]["t2_e2e_detail"][lang]
    if not (np.array_equal(claim_a, claim_b) and np.array_equal(y, y_b)):
        raise ValueError(f"{name_a} và {name_b} không cùng tập cặp gold")
    members = np.split(np.argsort(claim_a, kind="stable"), np.cumsum(np.bincount(claim_a))[:-1])
    diffs = np.empty(BOOTSTRAP_SAMPLES)
    for b in range(BOOTSTRAP_SAMPLES):
        idx = np.concatenate([members[c] for c in rng.integers(0, len(members), len(members))])
        diffs[b] = macro_f1_fast(y[idx], pred_a[idx]) - macro_f1_fast(y[idx], pred_b[idx])
    lo, hi = np.quantile(diffs, [0.05, 0.95])
    return {"base": name_b, "delta": macro_f1_fast(y, pred_a) - macro_f1_fast(y, pred_b),
            "ci90": [float(lo), float(hi)], "ci95": np.quantile(diffs, [0.025, 0.975]).tolist(), "better": bool(lo > 0)}


def same_ranking(a, b):
    strip = lambda spec: {k: v for k, v in spec.items() if k not in {"t2", "base"}}
    return strip(EXPERIMENTS[a]) == strip(EXPERIMENTS[b])


rng_t2 = np.random.default_rng(SEED)
for name in LLM_T2_EXPERIMENTS:
    base = next((b for b in RUN_EXPERIMENTS if EXPERIMENTS[b].get("t2") == "stack" and same_ranking(name, b)), None)
    if base is None:
        print(f"{name}: không có thí nghiệm t2='stack' cùng thứ hạng để so Task 2.")
        continue
    RESULTS[name]["t2_vs_base"] = {lang: t2_bootstrap(name, base, lang, rng_t2) for lang in LANGUAGES}
    print(f"Task 2 e2e {name} so với {base}: " + " · ".join(
        f"{lang} {r['delta']:+.4f} [{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}]{'*' if r['better'] else ''}"
        for lang, r in RESULTS[name]["t2_vs_base"].items()), flush=True)

# v4.3: thêm hai loại so sánh Task 2 cho paper, ghi vào t2_comparisons.
#   - cùng thứ hạng, "stack" so với "nliFT" (nliFT hiệu chỉnh trên chính train nên mốc này hơi lạc quan, tức Δ là thận trọng);
#   - thí nghiệm có khóa base và cùng bộ gán nhãn (ví dụ v4_ens_np so với v4_ens): tác động của thứ hạng.
rng_t2_extra = np.random.default_rng(SEED)
for name in RUN_EXPERIMENTS:
    spec = EXPERIMENTS[name]
    bases = [b for b in RUN_EXPERIMENTS if spec.get("t2") == "stack" and EXPERIMENTS[b].get("t2") == "nliFT" and same_ranking(name, b)]
    if spec.get("base") in RESULTS and EXPERIMENTS[spec["base"]].get("t2", "nli0") == spec.get("t2", "nli0"):
        bases.append(spec["base"])
    if not bases:
        continue
    RESULTS[name]["t2_comparisons"] = {b: {lang: t2_bootstrap(name, b, lang, rng_t2_extra) for lang in LANGUAGES} for b in bases}
    for b, found in RESULTS[name]["t2_comparisons"].items():
        print(f"Task 2 e2e {name} so với {b}: " + " · ".join(
            f"{lang} {r['delta']:+.4f} CI95 [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]" for lang, r in found.items()), flush=True)


# v5.7: quy tắc nhận của t2_strong, đăng ký trước (PROGRESS.md, 2026-12-24 và 2026-12-25). Mốc luôn là mt2, cùng thứ hạng.
def t2_avg_delta(new, base):
    """Δ macro-F1 e2e trung bình AR và DE, CI 95% ghép cặp theo claim (claim AR và DE song song đi cùng nhau)."""
    ids = {lang: list(dict.fromkeys(k[1] for k in by_lang(train_keys, lang) if judgments[k])) for lang in LANGUAGES}
    if any(ids[lang] != ids[LANGUAGES[0]] for lang in LANGUAGES):
        raise ValueError("AR và DE không cùng danh sách claim có annotation")
    counts = []  # [ngôn ngữ][bản mới, mốc]: ma trận nhầm lẫn 3x3 của từng claim, để lấy mẫu AR và DE của cùng claim đi cùng nhau
    for lang in LANGUAGES:
        for r in (new, base):
            claim, y, pred = r["t2_e2e_detail"][lang]
            table = np.zeros((len(ids[lang]), 9))
            np.add.at(table, (claim, y * 3 + pred), 1)
            counts.append(table)
    counts = np.stack(counts).reshape(len(LANGUAGES), 2, -1, 9)

    def average_delta(cm):
        cm = cm.reshape(*cm.shape[:-1], 3, 3)
        hit = np.diagonal(cm, axis1=-2, axis2=-1)
        f1 = (2 * hit / np.maximum(1, cm.sum(-1) + cm.sum(-2))).mean(-1)
        return (f1[:, 0] - f1[:, 1]).mean(0)

    n = counts.shape[2]
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=10000).astype("float64")
    ci95 = np.percentile(average_delta(np.einsum("bc,lrck->lrbk", weights, counts)), [2.5, 97.5]).tolist()
    return float(average_delta(counts.sum(2))), ci95


def t2_strong_rule(name="t2_strong"):
    new, base = RESULTS[name], RESULTS["mt2"]
    if new["train_rank"] != base["train_rank"] or new["test_rank"] != base["test_rank"]:
        raise ValueError(f"{name} phải giữ nguyên thứ hạng của mt2")
    delta, ci95 = t2_avg_delta(new, base)
    return {"base": "mt2", "metric": "macro-F1 e2e, trung bình AR và DE", "avg_delta": delta, "avg_ci95": ci95, "accepted": bool(ci95[0] > 0)}


if "t2_strong" in RESULTS or "t2_q9" in RESULTS:
    for name in ("t2_strong", "t2_q9"):  # v5.9: t2_q9 dùng cùng quy tắc, đăng ký trước 2026-12-25
        if name not in RESULTS:
            continue
        rng_strong = np.random.default_rng(SEED)
        RESULTS[name]["t2_vs_base"] = {lang: t2_bootstrap(name, "mt2", lang, rng_strong) for lang in LANGUAGES}
        print(f"Task 2 e2e {name} so với mt2: " + " · ".join(
            f"{lang} {r['delta']:+.4f} CI95 [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]" for lang, r in RESULTS[name]["t2_vs_base"].items()), flush=True)
        rule = VALIDATION[f"{name}_rule"] = t2_strong_rule(name)
        print(f"QUY TẮC {name.upper()}: {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'} (so với mt2, cùng thứ hạng: Δ T2 e2e TB {rule['avg_delta']:+.4f}, CI 95% "
              f"[{rule['avg_ci95'][0]:+.4f}, {rule['avg_ci95'][1]:+.4f}], cần cận dưới > 0)", flush=True)

# v5.10: T2 của lượt gộp cuối so với cùng thứ hạng dùng bộ gán nhãn cũ (stack_llm). Chỉ mô tả, không có quy tắc.
for name, twin in (("final", RUN_FINAL), ("final_mlft", "mlft"), ("final_full", "mlft_full")):
    if name in RESULTS:
        if RESULTS[name]["test_rank"] != RESULTS[twin]["test_rank"]:
            raise ValueError(f"{name} phải giữ nguyên thứ hạng của {twin}")
        rng_final = np.random.default_rng(SEED)
        RESULTS[name]["t2_vs_base"] = {lang: t2_bootstrap(name, twin, lang, rng_final) for lang in LANGUAGES}
        print(f"Task 2 e2e {name} so với {twin} (mô tả): " + " · ".join(
            f"{lang} {r['delta']:+.4f} CI95 [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]" for lang, r in RESULTS[name]["t2_vs_base"].items()), flush=True)


# v5.12: quy tắc của final_full, đăng ký trước (PROGRESS.md, 2026-12-27).
def final_full_rule():
    new, base = RESULTS["final_full"], RESULTS["final"]
    delta = {l: new["t2_oof_e2e"][l]["macro_f1"] - base["t2_oof_e2e"][l]["macro_f1"] for l in LANGUAGES}
    avg, ci95 = t2_avg_delta(new, base)
    ranking = VALIDATION["mlft_full_rule"]["accepted"]
    return {"base": "final", "t1_rule_mlft_full": ranking, "t2_delta": delta, "t2_avg_delta": avg, "t2_avg_ci95": ci95, "max_t2_drop": FINAL_FULL_MAX_T2_DROP,
            "accepted": bool(ranking and min(delta.values()) >= -FINAL_FULL_MAX_T2_DROP)}


if "final_full" in RESULTS:
    rule = VALIDATION["final_full_rule"] = final_full_rule()
    print(f"QUY TẮC FINAL_FULL: {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'} → {'final_full' if rule['accepted'] else 'giữ final'} (quy tắc mlft_full "
          f"{'đạt' if rule['t1_rule_mlft_full'] else 'không đạt'}; Δ T2 e2e so với final: AR {rule['t2_delta']['ar']:+.4f}, DE {rule['t2_delta']['de']:+.4f}, "
          f"cần ≥ −{FINAL_FULL_MAX_T2_DROP}; TB {rule['t2_avg_delta']:+.4f}, CI 95% [{rule['t2_avg_ci95'][0]:+.4f}, {rule['t2_avg_ci95'][1]:+.4f}] chỉ mô tả)", flush=True)
