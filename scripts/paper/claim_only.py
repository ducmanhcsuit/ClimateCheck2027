"""KC1: chỉ đọc claim thì đoán được nhãn Task 2 tới đâu, chia theo claim so với chia theo cặp. Đăng ký trước: PROGRESS.md, 2026-12-28.
    py -3.14 scripts/paper/claim_only.py

6.046 cặp train. Mô hình a: TF-IDF 1–2 gram trên bản dịch Claude; b: vector jina-v5-small của claim gốc; cùng hồi quy logistic, C = 1.
CI 95%, bootstrap 10.000 lần theo claim, seed 27. Không dùng claim tiếng Anh gốc."""
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
LABELS, SEEDS, B = ("Supports", "Refutes", "Not Enough Information"), range(27, 32), 10000
J = pd.read_parquet("outputs/v5_local/00/shared/judgments.parquet")
J = J.assign(lang=J["lang"].astype(str), y=J["label"].astype(str).map(LABELS.index)).sort_values(["lang", "claim_id", "abstract_id"]).reset_index(drop=True)
claims = pd.read_parquet("outputs/v5_local/00/shared/claims.parquet")
fold_of = dict(zip(claims["claim_id"], claims["fold"]))
lang, cid, doc, y = (J[c].to_numpy() for c in ("lang", "claim_id", "abstract_id", "y"))
assert len(J) == 6046
text = {(l, c): t for l in ("ar", "de") for c, t in json.load(open(f"src/climatecheck/rerank/data/claims_{l}_mt2.json", encoding="utf-8"))["texts"]}
T = np.array([text[k] for k in zip(lang, cid)], dtype=object)
q = np.load("outputs/dense_trial/jina5s/queries.npz")
vec = dict(zip(zip(q["lang"].tolist(), q["claim_id"].tolist()), q["orig"] / np.linalg.norm(q["orig"], axis=1, keepdims=True)))
V = np.stack([vec[k] for k in zip(lang, cid)])

ids, C = np.unique(cid, return_inverse=True)
W = np.random.default_rng(27).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), B)
by_claim = np.array([int(fold_of[c]) for c in cid])
pairs, P = np.unique(np.array([f"{c}|{a}" for c, a in zip(cid, doc)]), return_inverse=True)


def by_pair(seed):
    f = np.arange(len(pairs)) % 5
    np.random.default_rng(seed).shuffle(f)
    return f[P]


def oof(kind, fold):
    out = np.zeros(len(y), int)
    for f in range(5):
        a, b = fold != f, fold == f
        if kind == "a":
            v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            A, D = v.fit_transform(T[a]), v.transform(T[b])
        else:
            A, D = V[a], V[b]
        out[b] = LogisticRegression(C=1, max_iter=3000, class_weight="balanced").fit(A, y[a]).predict(D)
    return out


def scores(pred, classes=(0, 1, 2), keep=None):
    """(B + 1, 2): macro-F1 AR, DE; hàng 0 là số trên toàn bộ dữ liệu."""
    keep, res = np.ones(len(y), bool) if keep is None else keep, []
    for l in ("ar", "de"):
        m, M = (lang == l) & keep, np.zeros((len(ids), 9))
        np.add.at(M, (C[m], y[m] * 3 + pred[m]), 1)
        cm = (np.vstack([np.ones(len(ids)), W]) @ M).reshape(-1, 3, 3)
        f1 = 2 * np.einsum("bii->bi", cm) / np.maximum(1, cm.sum(1) + cm.sum(2))
        res.append(f1[:, list(classes)].mean(1))
    return np.stack(res, 1)


def show(s):
    m = s.mean(1)
    return f"{s[0, 0]:.4f} | {s[0, 1]:.4f} | {m[0]:.4f} [{np.percentile(m[1:], 2.5):.4f}, {np.percentile(m[1:], 97.5):.4f}]"


if __name__ == "__main__":
    folds = {"theo claim": [by_claim], "theo cặp": [by_pair(s) for s in SEEDS]}
    for f in folds["theo claim"]:                                    # không claim nào nằm ở hai fold
        assert max(len(set(f[C == i])) for i in range(len(ids))) == 1
    S, sr = {}, y < 2
    print("| Mô hình | Cách chia | AR | DE | TB [CI 95%] | Hai lớp S/R trên cặp S/R, TB |\n|---|---|---|---|---|---|")
    for kind, name in (("a", "TF-IDF, bản dịch"), ("b", "jina, claim gốc")):
        for split, fs in folds.items():
            preds = [oof(kind, f) for f in fs]
            S[kind, split] = np.mean([scores(p) for p in preds], 0)
            two = np.mean([scores(p, (0, 1), sr)[0].mean() for p in preds])
            print(f"| {name} | {split} | {show(S[kind, split])} | {two:.4f} |")
    base = {"Lớp phổ biến nhất": np.full(len(y), Counter(y.tolist()).most_common(1)[0][0])}
    group = defaultdict(list)
    for i, k in enumerate(zip(lang, cid)):
        group[k].append(i)
    rep = base["Lớp phổ biến nhất"].copy()
    for idx in group.values():
        for i in idx:
            n = Counter(int(y[j]) for j in idx if j != i)
            if n:
                rep[i] = min(n, key=lambda k: (-n[k], k))
    base["Lặp nhãn các cặp khác cùng claim"] = rep
    for n in ("q9c", "dlft"):
        got = {tuple(r["pair"]): r["p"] for r in map(json.loads, open(f"outputs/llm_gate/t2/{n}.jsonl", encoding="utf-8"))}
        base[f"{n} (có abstract)"] = np.array([int(np.argmax(got[l, c, int(a)])) for l, c, a in zip(lang, cid, doc)])
    for n, p in base.items():
        print(f"| {n} | — | {show(scores(p))} | {scores(p, (0, 1), sr)[0].mean():.4f} |")
    for kind in "ab":
        d = (S[kind, "theo cặp"] - S[kind, "theo claim"]).mean(1)
        print(f"Hiệu theo cặp − theo claim, mô hình {kind}: {d[0]:+.4f} [{np.percentile(d[1:], 2.5):+.4f}, {np.percentile(d[1:], 97.5):+.4f}]")
    best = max(S[k, "theo claim"][0].mean() for k in "ab")
    print(f"Ngưỡng 0,55 khi chia theo claim: cao nhất {best:.4f} → {'CÓ tín hiệu tắt đáng kể, phải công khai' if best >= .55 else 'dưới ngưỡng, chỉ báo số'}")
