"""Task 2 offline: so bộ gán nhãn hiệu chỉnh 2 tham số của v3 với bộ stacking OOF.
python run_t2.py <features.parquet> <data/raw> <cc27-cache> <store.pkl> <t1 scores.pkl> <tên ranking>"""
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
from experiments import Data, to_rankings  # noqa: E402
from load_cache import LABELS, N_FOLDS, SEED  # noqa: E402

features_path, data_dir, cache_dir, store_path, scores_path, ranking = sys.argv[1:7]
data = Data(features_path, data_dir, cache_dir)
store = pickle.load(open(store_path, "rb"))
S = store["scores"]
rank_scores = pickle.load(open(scores_path, "rb"))[ranking]
train_rank = to_rankings(data, rank_scores, ~data.is_test)


def f1(y, p):
    y, p = np.asarray(y), np.asarray(p)
    f = []
    for c in range(3):
        tp = ((y == c) & (p == c)).sum()
        f.append(2 * tp / max(1, 2 * tp + ((y != c) & (p == c)).sum() + ((y == c) & (p != c)).sum()))
    counts = np.bincount(y, minlength=3)
    return float(np.mean(f)), float(np.dot(counts, f) / len(y)), [round(float(x), 3) for x in f]


pairs = [(k, d) for k in data.train_keys for d in sorted(data.judgments[k])]
y = np.asarray([LABELS.index(data.judgments[k][d]) for k, d in pairs])
fold = np.asarray([data.key_fold[k] for k, _ in pairs])
top10 = {k: set(train_rank[k][:10]) for k in data.train_keys}
in_top = np.asarray([d in top10[k] for k, d in pairs])


def col(name, default=np.nan):
    return np.asarray([S[name].get(p, default) for p in pairs], dtype="float64")


def nli_probs(v, w):
    full = np.stack([col(f"{v}_full_{t}") for t in "SRN"], 1)
    win = np.stack([col(f"{v}_win_{t}") for t in "SRN"], 1)
    return (1 - w) * full + w * win


def report(name, pred):
    out = {}
    for lang in ("ar", "de"):
        m = np.asarray([k[0] == lang for k, _ in pairs])
        e2e = np.where(in_top, pred, 2)
        out[lang] = (f1(y[m], pred[m])[0], f1(y[m], e2e[m])[0], f1(y[m], pred[m])[2])
    print(f"{name:<34} judged macroF1 AR {out['ar'][0]:.4f} DE {out['de'][0]:.4f} | e2e AR {out['ar'][1]:.4f} DE {out['de'][1]:.4f}"
          f" | F1 lớp S/R/N AR {out['ar'][2]} DE {out['de'][2]}")


# v3: lưới window weight x neutral bias, chọn trên toàn bộ train (lạc quan)
for v in ("nli0", "nliFT"):
    best = None
    for w in (0., .25, .5):
        for b in (-.5, 0., .5):
            s = np.log(np.maximum(nli_probs(v, w), 1e-8))
            s[:, 2] += b
            p = s.argmax(1)
            score = sum(f1(y, p)[:2])
            if best is None or score > best[0]:
                best = (score, w, b, p)
    report(f"v3 calib {v} (w={best[1]}, b={best[2]})", best[3])

# Stacking OOF
X = {f"{v}_{part}_{t}": col(f"{v}_{part}_{t}") for v in ("nli0", "nliFT") for part in ("full", "win") for t in "SRN"}
for v in ("nli0", "nliFT"):
    for part in ("full", "win"):
        X[f"{v}_{part}_SmR"] = np.log(X[f"{v}_{part}_S"] + 1e-6) - np.log(X[f"{v}_{part}_R"] + 1e-6)
        X[f"{v}_{part}_evid"] = 1 - X[f"{v}_{part}_N"]
F = data.F.set_index(["lang", "claim_id", "abstract_id"])
for c in ("qwen4_orig", "bgeft_en", "bgeft_orig", "bge0_en", "minilm_en"):
    X[c] = col(c)
rank_pos = {(k, d): r for k in data.train_keys for r, d in enumerate(train_rank[k], 1)}
X["rank_pos"] = np.log1p(np.asarray([rank_pos.get(p, 1000) for p in pairs], dtype="float64"))
X["lang_ar"] = np.asarray([k[0] == "ar" for k, _ in pairs], dtype="float64")
names = sorted(X)
M = np.stack([X[n] for n in names], 1)


def oof(model_fn):
    P = np.zeros((len(pairs), 3))
    for f in range(N_FOLDS):
        held = fold == f
        P[held] = model_fn(M, ~held, held)
    return P


def lgbm_fn(M, tr, te):
    inner = np.zeros(len(tr), bool)
    rng = np.random.default_rng(SEED)
    ids = np.unique([k[1] for (k, _), t in zip(pairs, tr) if t])
    val_ids = set(rng.choice(ids, len(ids) // 5, replace=False))
    inner = tr & np.asarray([k[1] in val_ids for k, _ in pairs])
    fit = tr & ~inner
    params = dict(objective="multiclass", num_class=3, learning_rate=0.03, num_leaves=7, min_data_in_leaf=40,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED,
                  deterministic=True, num_threads=8)
    m = lgb.train(params, lgb.Dataset(M[fit], y[fit]), 2000, valid_sets=[lgb.Dataset(M[inner], y[inner])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.predict(M[te], num_iteration=m.best_iteration)


def logreg_fn(M, tr, te):
    Z = np.where(np.isnan(M), np.nanmedian(M[tr], 0), M)
    flags = np.isnan(M)[:, np.isnan(M).any(0)]
    mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-9
    Z = np.hstack([(Z - mu) / sd, flags])
    m = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")
    m.fit(Z[tr], y[tr])
    return m.predict_proba(Z[te])


for name, fn in (("stack lgbm", lgbm_fn), ("stack logreg", logreg_fn)):
    P = oof(fn)
    report(f"{name} argmax", P.argmax(1))
    # bias NEI chọn lồng theo fold (không lạc quan): chọn trên các fold khác, áp vào fold f
    pred = np.zeros(len(pairs), int)
    for f in range(N_FOLDS):
        held = fold == f
        best = max(np.arange(-1, 1.01, .1), key=lambda b: f1(y[~held], (np.log(P[~held] + 1e-9) + [0, 0, b]).argmax(1))[0])
        pred[held] = (np.log(P[held] + 1e-9) + [0, 0, best]).argmax(1)
    report(f"{name} + bias NEI lồng fold", pred)
    np.save(Path(store_path).parent / f"t2_{name.replace(' ', '_')}.npy", P)
