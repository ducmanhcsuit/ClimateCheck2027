"""Kiểm tra stage twopass trên dữ liệu tổng hợp nhỏ (dưới một phút, CPU):
  1. đổi nhãn của fold 0 thì mọi thứ dùng để đánh giá fold 0 (điểm lượt một, feature lượt hai, dự đoán lượt hai ở fold 0) không đổi,
     còn của fold 1 phải đổi (đối chứng dương);
  2. feature độ giống khớp một cách tính trực tiếp bằng vòng lặp;
  3. quy tắc nhận chọn đúng ở các tình huống dựng sẵn.
    py -3.14 tests/mock/test_twopass.py"""
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
STAGES = Path(__file__).resolve().parents[2] / "src/climatecheck/rerank/stages"
LABELS = ("Supports", "Refutes", "Not Enough Information")
CLAIMS, TEST, DOCS, POOL_N, DIM = 40, 6, 300, 30, 16


def cut(name, start, end):
    text = (STAGES / name).read_text(encoding="utf-8")
    return text[text.index(start):text.index(end)]


def build(flip):
    rng = np.random.default_rng(0)
    ids = [f"q{i:02d}" for i in range(CLAIMS + TEST)]
    order = sorted((lang, q) for lang in ("ar", "de") for q in ids)
    train = [k for k in order if int(k[1][1:]) < CLAIMS]
    fold = {q: i % 5 for i, q in enumerate(ids[:CLAIMS])}
    pool = {k: rng.choice(DOCS, POOL_N, replace=False).tolist() for k in order}
    judged = {q: {} for q in ids[:CLAIMS]}
    for q in judged:
        for i in rng.choice(DOCS, 25, replace=False):
            judged[q][int(i)] = LABELS[rng.integers(3)]
        for i in pool["ar", q][:6] + pool["de", q][:6]:
            judged[q][i] = LABELS[rng.integers(3)]
    noise = np.random.default_rng(99)
    if flip is not None:  # đổi nhãn của một fold
        for q in judged:
            if fold[q] == flip:
                judged[q] = {int(i): LABELS[noise.integers(3)] for i in noise.choice(DOCS, 40, replace=False)} | {
                    i: LABELS[noise.integers(3)] for i in pool["ar", q][:15] + pool["de", q][:15]}
    rows = [(k, i) for k in order for i in pool[k]]
    grade = {LABELS[0]: 2, LABELS[1]: 2, LABELS[2]: 1}
    split = {k: "train" if k in set(train) else "test" for k in order}
    frame = pd.DataFrame({
        "gid": np.repeat(np.arange(len(order)), POOL_N), "idx": [i for _, i in rows], "is_test": [split[k] == "test" for k, _ in rows],
        "fold": [fold.get(k[1], -1) for k, _ in rows], "y_A": [grade.get(judged.get(k[1], {}).get(i), 0) for k, i in rows]})
    for c in range(6):
        frame[f"x{c}"] = rng.normal(size=len(frame)).astype("float32")
    space = dict(
        np=np, pd=pd, lgb=lgb, LogisticRegression=LogisticRegression, TfidfVectorizer=TfidfVectorizer, defaultdict=defaultdict, time=time, Path=Path,
        SEED=27, N_FOLDS=5, LABELS=LABELS, LANGUAGES=("ar", "de"), LGBM_ROUNDS=60, LGBM_EARLY_STOP=10, PASS1_ROUNDS=15, PASS1_SEEDS=2, PASS2_TOPS=(3, 5, 10),
        PASS2_NEIGHBORS=10, LGBM_PARAMS=dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], num_leaves=7, min_data_in_leaf=20, verbose=-1),
        train_keys=train, CLAIM_ORDER=order, FOLD=fold, SPLIT=split, judgments={k: judged[k[1]] for k in train}, FEATURES=frame, row_keys=rows,
        FEATURE_GROUPS={"x": [f"x{c}" for c in range(6)]}, doc_ids=list(range(1000, 1000 + DOCS)), MT2_NEEDED=False, MT2_DE_NEEDED=False, VALIDATION={}, t1_report=lambda keys, ranks: ({}, {keys[0]: {"mean": 0.}}),
        RUN_EXPERIMENTS=["a", "b", "first", "a2", "b2"], EXPERIMENTS={
            "a": dict(ranker="lgbm", features=["x", "prior"], seeds=2), "b": dict(ranker="logreg", features=["x", "prior"]),
            "first": dict(ranker="ens", members=["a", "b"]),
            "a2": dict(ranker="lgbm", features=["x", "prior"], seeds=2, pass1="first"), "b2": dict(ranker="logreg", features=["x", "prior"], pass1="first")})
    exec(cut("pool.py", "class PriorIndex:", "labels_of_claim = "), space)
    texts = np.random.default_rng(1)
    space["PRIOR"] = space["PriorIndex"](5, {k: " ".join(f"w{j}" for j in texts.choice(30, 8)) for k in order})
    exec((STAGES / "twopass.py").read_text(encoding="utf-8"), space)
    exec(cut("experiments.py", "LABEL_OF = ", "def run_rrf"), space)
    folder = Path(tempfile.mkdtemp())
    vectors = np.random.default_rng(2).normal(size=(DOCS, DIM)).astype("float16")
    for s in range(0, DOCS, 128):
        np.save(folder / f"{s}.npy", vectors[s:s + 128])
    space |= {"PASS2_DIR": folder, "PASS2_META": {"n": DOCS, "block": 128}}
    out = {n: space["run_learned"](n, space["EXPERIMENTS"][n])[2]["row_scores"] for n in ("a", "b", "a2", "b2")}
    return space, out, vectors


(base, scores, vectors), (flip, other, _) = build(None), build(0)
is_fold = lambda f: base["FEATURES"]["fold"].to_numpy() == f
p, q = base["pass1_scores"]("first"), flip["pass1_scores"]("first")
F, G = base["PASS2_CACHE"]["first"], flip["PASS2_CACHE"]["first"]
assert (p[0] == q[0]).all() and (F[0] == G[0]).all(), "RÒ NHÃN: đổi nhãn fold 0 làm đổi lượt một hoặc feature dùng để đánh giá fold 0"
assert (p[1] != q[1]).any() and (F[1] != G[1]).any(), "đối chứng dương không đổi: phép thử không có tác dụng"
for n in ("a2", "b2"):
    assert (scores[n][is_fold(0)] == other[n][is_fold(0)]).all(), f"RÒ NHÃN: dự đoán {n} ở fold 0 đổi theo nhãn của fold 0"
    assert (scores[n][is_fold(1)] != other[n][is_fold(1)]).any()
print("1. không rò nhãn: đạt (đối chứng dương đổi như mong đợi)")

frame, ids = base["FEATURES"], np.asarray(base["doc_ids"])
unit = vectors.astype("float64") / np.linalg.norm(vectors.astype("float64"), axis=1, keepdims=True)
worst = 0.
for f, gid in ((0, 0), (2, 17), (4, 45), (3, 91)):
    at = np.flatnonzero(frame["gid"] == gid)
    docs = frame["idx"].to_numpy()[at]
    ranked = sorted(range(POOL_N), key=lambda j: (-p[f, at[j]], ids[docs[j]]))
    raw = []
    for j in range(POOL_N):
        cos = [float(unit[docs[j]] @ unit[docs[t]]) for t in range(POOL_N)]
        line = []
        for k in (3, 5, 10):
            near = [cos[t] for t in ranked[:k] if t != j]
            line += [max(near), sum(near) / len(near)]
        rest = sorted((c for t, c in enumerate(cos) if t != j), reverse=True)
        raw.append(line + [sum(rest[:10]) / 10, sum(rest) / len(rest)])
    raw = np.asarray(raw)
    want = np.hstack([raw, (raw - raw.mean(0)) / (raw.std(0) + 1e-6)])
    worst = max(worst, float(np.abs(want - F[f, at]).max()))
assert worst < 1e-3, worst
print(f"2. feature độ giống khớp cách tính trực tiếp: đạt (lệch tối đa {worst:.1e})")

for chosen, combo_base, low, ar, de, ran, want, valid in (
        ("mt2", "mt2", .001, .01, .0, True, True, True), ("mt2", "mt2", -.001, .01, .01, True, False, True),
        ("mt2", "mt2", .001, .02, -.004, True, False, True), ("mt2", "mt2", .001, -.0029, .02, True, True, True),
        ("v4_ens_br_llm", "br_s10", .001, .01, .01, True, True, True), ("v4_ens_br_llm", "mt2", .001, .01, .01, True, False, False),
        ("mt2_late", "mt2_late", .001, .01, .01, False, False, True)):
    space = dict(np=np, SEED=27, LANGUAGES=("ar", "de"), COMBO_BASE=combo_base, COMBO_MAX_LANG_DROP=.003, compare_t1=lambda *a: None,
                 VALIDATION={"mt2_late_rule": {"chosen": chosen}}, RESULTS={} if not ran else {
                     f"{combo_base}_combo": {"per_claim_A": 0, "vs_base": {"avg": {"ci90": [low, 1]}, "ar": {"delta": ar}, "de": {"delta": de}}},
                     f"{combo_base}_combo_q": {"per_claim_A": 0}})
    exec(cut("experiments.py", "def combo_rule", "if COMBO_BASE:"), space)
    rule = space["combo_rule"]()
    assert (rule["accepted"], rule["valid"], rule["ran"]) == (want, valid, ran), (chosen, combo_base, rule)
print("3. quy tắc nhận đúng ở 7 tình huống: đạt")
