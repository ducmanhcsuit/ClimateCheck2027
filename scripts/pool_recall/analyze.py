"""Phân tích recall pool trên train (scheme A: S/R là relevant) từ các nhánh đã tái tạo."""
import json, pickle, random, sys, itertools
from collections import defaultdict
import numpy as np

D = pickle.load(open(sys.argv[1], "rb"))
B, J, keys = D["branches"], D["judgments"], D["train_keys"]
doc_ids = D["doc_ids"]
gold = {k: {i for i, l in J[k].items() if l in ("Supports", "Refutes")} for k in keys}
keys = [k for k in keys if gold[k]]
LANGS = ("ar", "de")
BL = {"bm25": "bm25", "bm25rare": "bm25rare", "dense_orig": "dense_orig", "dense": "dense"}
W0 = {"bm25": .3, "bm25rare": .1, "dense_orig": .33, "dense": .27}


def rec(ranks, cut, ks):
    return float(np.mean([len(set(ranks[k][:cut]) & gold[k]) / len(gold[k]) for k in ks]))


def by(lang, ks=None):
    return [k for k in (ks or keys) if k[0] == lang]


def rrf_fuse(k, depth, weights, rrf_k=40, quota=35, limit=280):
    views = []
    rare = B["bm25rare"][k][0][:depth]
    full = B["bm25"][k][0][:depth]
    views.append((weights["dense_orig"], B["dense_orig"][k][0][:depth]))
    if rare:
        views += [(weights["bm25"], full), (weights["bm25rare"], rare)]
    else:
        views.append((weights["bm25"] + weights["bm25rare"], full))
    views.append((weights["dense"], B["dense"][k][0][:depth]))
    sc = defaultdict(float)
    for w, r in views:
        for rank, i in enumerate(r, 1):
            sc[i] += w / (rrf_k + rank)
    fused = sorted(sc, key=lambda i: (-sc[i], doc_ids[i]))
    if not quota:
        return fused[:limit]
    sel = set(i for _, r in views for i in r[:quota])
    for i in fused:
        if len(sel) >= limit:
            break
        sel.add(i)
    return [i for i in fused if i in sel]


out = {}
# 1. Tái tạo số của manifest
out["branch_recall@600"] = {l: {b: rec({k: B[b][k][0] for k in keys}, 600, by(l)) for b in BL} for l in LANGS}
cur = {k: rrf_fuse(k, 600, W0, limit=600) for k in keys}
out["current_curve"] = {l: {c: rec({k: rrf_fuse(k, 600, W0, limit=c) for k in by(l)}, c, by(l)) for c in (100, 200, 280, 400, 600)} for l in LANGS}

# 2. Trần: hợp các nhánh ở độ sâu d; hạng tốt nhất của mỗi tài liệu gold
def union(k, d):
    return set().union(*(B[b][k][0][:d] for b in BL))

out["union_recall"] = {l: {d: float(np.mean([len(union(k, d) & gold[k]) / len(gold[k]) for k in by(l)]))
                           for d in (100, 280, 600, 1000, 2000)} for l in LANGS}
out["union_size_mean"] = {d: float(np.mean([len(union(k, d)) for k in keys])) for d in (100, 280, 600, 1000, 2000)}
# Phân loại gold bị trượt khỏi pool hiện tại @280
cats = {l: defaultdict(int) for l in LANGS}
for k in keys:
    pool = set(rrf_fuse(k, 600, W0))
    for g in gold[k]:
        if g in pool:
            cats[k[0]]["in_pool280"] += 1; continue
        best = min((B[b][k][0].index(g) + 1 for b in BL if g in B[b][k][0]), default=None)
        cat = ("best_rank<=280" if best and best <= 280 else "best_rank281-600" if best and best <= 600 else
               "best_rank601-2000" if best else "not_in_any_top2000")
        cats[k[0]][cat] += 1
out["gold_pairs_by_category"] = {l: dict(c) for l, c in cats.items()}
# số claim có 0 gold trong pool
out["claims_zero_gold_in_pool280"] = {l: sum(1 for k in by(l) if not set(rrf_fuse(k, 600, W0)) & gold[k]) for l in LANGS}
out["n_claims"] = {l: len(by(l)) for l in LANGS}

# 3. Fusion: CV 5 fold theo claim_id, chọn trọng số trên 4 fold, đo trên fold còn lại
ids = sorted({k[1] for k in keys}); random.Random(27).shuffle(ids)
fold = {q: i % 5 for i, q in enumerate(ids)}
grid = []
for wb, wr, wo, wd in itertools.product((.2, .3, .45), (0, .1, .2), (.1, .2, .33, .45), (.27, .4, .55)):
    for rk in (20, 40, 60):
        for q in (0, 35):
            grid.append((dict(bm25=wb, bm25rare=wr, dense_orig=wo, dense=wd), rk, q))
print("grid", len(grid), flush=True)
per = {}  # (gi, depth) -> {k: recall@280}
for gi, (w, rk, q) in enumerate(grid):
    for k in keys:
        r = rrf_fuse(k, 600, w, rk, q)
        per[gi, k] = len(set(r) & gold[k]) / len(gold[k])
cv = {l: [] for l in LANGS}
chosen = []
for f in range(5):
    for l in LANGS:
        tr = [k for k in by(l) if fold[k[1]] != f]; te = [k for k in by(l) if fold[k[1]] == f]
        best = max(range(len(grid)), key=lambda gi: np.mean([per[gi, k] for k in tr]))
        chosen.append((l, f, grid[best]))
        cv[l] += [per[best, k] for k in te]
out["rrf_grid_cv_recall@280"] = {l: float(np.mean(v)) for l, v in cv.items()}
full_best = {l: grid[max(range(len(grid)), key=lambda gi: np.mean([per[gi, k] for k in by(l)]))] for l in LANGS}
out["rrf_grid_best_insample"] = {l: [full_best[l], float(np.mean([per[grid.index(full_best[l]), k] for k in by(l)]))] for l in LANGS}
out["rrf_grid_chosen_per_fold"] = [str(c) for c in chosen]

# 4. Fusion học được: logistic regression trên feature nhánh (union ở độ sâu 1000), CV theo fold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
DEPTH = 1000


def feats(k):
    cand = sorted(union(k, DEPTH))
    rows = []
    for i in cand:
        f = []
        for b in BL:
            r = B[b][k][0][:DEPTH]
            s = B[b][k][1][:DEPTH]
            pos = {d: n for n, d in enumerate(r)}
            if i in pos:
                n = pos[i]
                top = s[0] if s else 0
                f += [np.log1p(n + 1), 1.0, s[n], s[n] - top, 1 / (40 + n + 1)]
            else:
                f += [np.log1p(DEPTH + 1), 0.0, (s[-1] if s else 0), (s[-1] - s[0]) if s else 0, 0.0]
        f += [1.0 if not B["bm25rare"][k][0] else 0.0, np.log1p(D["doc_len"][i]), 1.0 if k[0] == "ar" else 0.0]
        rows.append(f)
    return cand, np.asarray(rows, dtype="float32")


FE = {k: feats(k) for k in keys}
print("features done", flush=True)
for name, make in (("logreg", lambda: LogisticRegression(C=1.0, max_iter=2000)),
                   ("gbdt", lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50))):
    learned = {}
    for f in range(5):
        tr = [k for k in keys if fold[k[1]] != f]; te = [k for k in keys if fold[k[1]] == f]
        X = np.concatenate([FE[k][1] for k in tr]); y = np.concatenate([[c in gold[k] for c in FE[k][0]] for k in tr])
        m = make().fit(X, y)
        for k in te:
            p = m.predict_proba(FE[k][1])[:, 1]
            learned[k] = [FE[k][0][j] for j in np.argsort(-p)]
    out[f"learned_{name}_cv_curve"] = {l: {c: rec(learned, c, by(l)) for c in (100, 200, 280, 400, 600)} for l in LANGS}

json.dump(out, open(sys.argv[2], "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
