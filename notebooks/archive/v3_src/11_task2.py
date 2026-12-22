%%cc_stage 11_task2
# Task 2: gán nhãn cho top 10 bằng NLI (zero-shot hoặc fine-tune OOF), hiệu chỉnh window weight và neutral bias
# trên các cặp train có annotation (điểm train của nliFT là OOF). Điểm e2e trên train vì vậy hơi lạc quan.
def f1_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    counts = np.bincount(y, minlength=3)
    f = []
    for c in range(3):
        tp = ((y == c) & (p == c)).sum()
        fp = ((y != c) & (p == c)).sum()
        fn = ((y == c) & (p != c)).sum()
        f.append(float(2 * tp / max(1, 2 * tp + fp + fn)))
    return {"macro_f1": float(np.mean(f)), "weighted_f1": float(np.dot(counts, f) / max(1, len(y)))}


# Bổ sung NLI cho cặp top 10 chưa được chấm (ngoài top NLI_POOL của cascade).
for verifier in sorted({EXPERIMENTS[n].get("t2", "nli0") for n in RUN_EXPERIMENTS}):
    need = defaultdict(set)
    for name in RUN_EXPERIMENTS:
        if EXPERIMENTS[name].get("t2", "nli0") != verifier:
            continue
        for ranks in (RESULTS[name]["train_rank"], RESULTS[name]["test_rank"]):
            for k, order in ranks.items():
                need[k].update(i for i in order[:TOP_K] if (k, i) not in SCORES[f"{verifier}_full_N"])
    extra = {k: sorted(v) for k, v in need.items() if v}
    if extra:
        print(f"{verifier}: chấm thêm {sum(map(len, extra.values()))} cặp top 10", flush=True)
        (add_nli0 if verifier == "nli0" else add_nliFT)(extra, suffix="_extra")


def nli_probs(verifier, pair, w):
    full = np.asarray([SCORES[f"{verifier}_full_{t}"][pair] for t in ("S", "R", "N")])
    win = np.asarray([SCORES[f"{verifier}_win_{t}"][pair] for t in ("S", "R", "N")])
    return (1 - w) * full + w * win


def predict(verifier, pair, w, bias):
    scores = np.log(np.maximum(nli_probs(verifier, pair, w), 1e-8))
    scores[2] += bias
    return int(scores.argmax())


CAL_GRID = [(w, b) for w in (0., .25, .5) for b in (-.5, 0., .5)]
CALIBRATION = {}
for verifier in sorted({EXPERIMENTS[n].get("t2", "nli0") for n in RUN_EXPERIMENTS}):
    judged_pairs = [(k, i) for k in train_keys for i in sorted(judgments[k])]
    y = [LABELS.index(judgments[k][i]) for k, i in judged_pairs]
    measures = {str(v): f1_metrics(y, [predict(verifier, p, *v) for p in judged_pairs]) for v in CAL_GRID}
    chosen = max(CAL_GRID, key=lambda v: sum(measures[str(v)].values()))
    CALIBRATION[verifier] = {"window_weight": chosen[0], "neutral_bias": chosen[1], "grid": measures}
    print(f"Hiệu chỉnh {verifier}: window={chosen[0]} bias={chosen[1]}", measures[str(chosen)])

for name in RUN_EXPERIMENTS:
    verifier = EXPERIMENTS[name].get("t2", "nli0")
    cal = (CALIBRATION[verifier]["window_weight"], CALIBRATION[verifier]["neutral_bias"])
    result = RESULTS[name]
    result["test_labels"] = {(k, i): LABELS[predict(verifier, (k, i), *cal)] for k, order in result["test_rank"].items() for i in order[:TOP_K]}
    train_labels = {(k, i): LABELS[predict(verifier, (k, i), *cal)] for k, order in result["train_rank"].items() for i in order[:TOP_K]}
    e2e = {}
    for lang in LANGUAGES:
        gp = [(k, i) for k in by_lang(train_keys, lang) for i in sorted(judgments[k])]
        e2e[lang] = f1_metrics([LABELS.index(judgments[k][i]) for k, i in gp],
                               [LABELS.index(train_labels.get(p, LABELS[2])) for p in gp]) | {"n_pairs": len(gp)}
    result["t2_oof_e2e"] = e2e
