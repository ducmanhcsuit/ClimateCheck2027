"""Biến thể fusion học được cho pool: độ sâu union, feature thêm, theo ngôn ngữ. CV 5 fold theo claim_id."""
import json, pickle, random, sys
import numpy as np
from sklearn.linear_model import LogisticRegression

D = pickle.load(open(sys.argv[1], "rb"))
B, J, keys = D["branches"], D["judgments"], D["train_keys"]
gold = {k: {i for i, l in J[k].items() if l in ("Supports", "Refutes")} for k in keys}
keys = [k for k in keys if gold[k]]
BL = ("bm25", "bm25rare", "dense_orig", "dense")
ids = sorted({k[1] for k in keys}); random.Random(27).shuffle(ids)
fold = {q: i % 5 for i, q in enumerate(ids)}


def feats(k, depth, extra):
    pos = {b: {d: n for n, d in enumerate(B[b][k][0][:depth])} for b in BL}
    cand = sorted(set().union(*(pos[b] for b in BL)))
    rows = []
    for i in cand:
        f, ranks = [], []
        for b in BL:
            s = B[b][k][1][:depth]
            if i in pos[b]:
                n = pos[b][i]; ranks.append(n + 1)
                f += [np.log1p(n + 1), 1.0, s[n], s[n] - s[0], 1 / (40 + n + 1)]
            else:
                f += [np.log1p(depth + 1), 0.0, (s[-1] if s else 0), (s[-1] - s[0]) if s else 0, 0.0]
        f += [1.0 if not B["bm25rare"][k][0] else 0.0, np.log1p(D["doc_len"][i])]
        lang = 1.0 if k[0] == "ar" else 0.0
        f.append(lang)
        if extra:
            f += [len(ranks), np.log1p(min(ranks)), lang * f[0], lang * f[10], lang * f[15]]
        rows.append(f)
    return cand, np.asarray(rows, dtype="float32")


def run(depth, extra, per_lang=False, C=1.0):
    FE = {k: feats(k, depth, extra) for k in keys}
    learned = {}
    groups = [("ar",), ("de",)] if per_lang else [("ar", "de")]
    for langs in groups:
        ks = [k for k in keys if k[0] in langs]
        for f in range(5):
            tr = [k for k in ks if fold[k[1]] != f]; te = [k for k in ks if fold[k[1]] == f]
            X = np.concatenate([FE[k][1] for k in tr]); y = np.concatenate([[c in gold[k] for c in FE[k][0]] for k in tr])
            mu, sd = X.mean(0), X.std(0) + 1e-6
            m = LogisticRegression(C=C, max_iter=3000).fit((X - mu) / sd, y)
            for k in te:
                p = m.predict_proba((FE[k][1] - mu) / sd)[:, 1]
                learned[k] = [FE[k][0][j] for j in np.argsort(-p)]
    res = {}
    for l in ("ar", "de"):
        ks = [k for k in keys if k[0] == l]
        res[l] = {c: round(float(np.mean([len(set(learned[k][:c]) & gold[k]) / len(gold[k]) for k in ks])), 4) for c in (100, 280, 400, 600)}
    return res


out = {}
for name, args in {"d1000": (1000, False), "d600": (600, False), "d2000": (2000, False),
                   "d1000_extra": (1000, True), "d1000_extra_perlang": (1000, True, True)}.items():
    out[name] = run(*args)
    print(name, out[name], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
