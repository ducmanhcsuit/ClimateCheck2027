"""Xuất dự đoán OOF local (pool A) theo đúng định dạng oof_top10 / oof_gold mà notebook v4.3 ghi ra.

python scripts/paper/export_local_oof.py   (sau run_prior_ablation.py; ghi vào outputs/paper/local/)
Bộ gán nhãn "stack" và "nliFT" viết lại theo notebooks/archive/v4_src/11_task2.py.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "notebooks/archive/v4_src/offline")
from experiments import Data, to_rankings  # noqa: E402
from load_cache import LABELS, N_FOLDS, SEED  # noqa: E402

OUT = Path("outputs/paper/local")
OUT.mkdir(parents=True, exist_ok=True)
data = Data("outputs/results (1)/v3_store/features.parquet", "data/raw", "outputs/results (1)/cc27-cache")
scores = pickle.loads(Path("outputs/paper/prior_ablation.scores.pkl").read_bytes())
pct = lambda s: pd.Series(s).groupby(data.gids).rank(pct=True).to_numpy()  # noqa: E731
runs = {"ltr_ft_nliFT": scores["ltr_ft_nliFT"]}
for arm, tag in (("full", ""), ("none", "_np"), ("pop", "_pop"), ("nn", "_nn")):
    runs[f"ltr_v4{tag}"], runs[f"logreg_v4{tag}"] = scores[f"lgbm|{arm}"], scores[f"logreg|{arm}"]
    runs[f"v4_ens{tag}"] = pct(scores[f"lgbm|{arm}"]) + pct(scores[f"logreg|{arm}"])
for arm, tag in (("full", ""), ("none", "_np")):  # bộ 5 seed LightGBM khác, để xem kết luận có phụ thuộc seed
    runs[f"v4_ens{tag}@seed2"] = pct(scores[f"lgbm2|{arm}"]) + pct(scores[f"logreg|{arm}"])

pairs = [(k, d) for k in data.train_keys for d in sorted(data.judgments[k])]
y = np.asarray([LABELS.index(data.judgments[k][d]) for k, d in pairs])
fold = np.asarray([data.key_fold[k] for k, _ in pairs])
store = pickle.loads(Path("outputs/v4_offline/store_nllb13.pkl").read_bytes())["scores"]
STACK_SCORERS = ("qwen4_orig", "qwen4_en", "bgeft_en", "bgeft_orig", "bge0_en", "minilm_en")
needed = [c for c in store if c.startswith(("nli0_", "nliFT_")) or c in STACK_SCORERS]
S = {c: np.asarray([store[c].get(p, np.nan) for p in pairs], dtype="float64") for c in needed}
del store


def f1s(truth, pred):
    cm = np.bincount(truth * 3 + pred, minlength=9).reshape(3, 3)
    f = 2 * np.diag(cm) / np.maximum(1, cm.sum(0) + cm.sum(1))
    return f.mean(), float(np.dot(cm.sum(1), f) / cm.sum())


def stack(ranks):
    cols = []
    for prefix in ("nli0_full_", "nli0_win_", "nliFT_full_", "nliFT_win_"):
        s, r, n = (S[prefix + t] for t in "SRN")
        cols += [s, r, n, np.log(s + 1e-6) - np.log(r + 1e-6), 1 - n]
    cols += [S[c] for c in STACK_SCORERS if c in S]
    cols.append(np.log1p([ranks.get(p, 1000) for p in pairs]))
    cols.append(np.asarray([k[0] == "ar" for k, _ in pairs], dtype="float64"))
    M = np.stack(cols, 1)
    out = np.zeros(len(pairs), int)
    for f in range(N_FOLDS):
        fit = fold != f
        missing = np.isnan(M)
        fill = np.nan_to_num(np.nanmedian(M[fit], axis=0))
        Z = np.where(missing, fill, M)
        mu, sd = Z[fit].mean(0), Z[fit].std(0)
        sd[sd == 0] = 1
        Z = np.hstack([(Z - mu) / sd, missing[:, missing[fit].any(0)].astype("float64")])
        model = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced", random_state=SEED).fit(Z[fit], y[fit])
        out[~fit] = model.predict(Z[~fit])
    return out


GRID = [(w, b) for w in (0., .25, .5) for b in (-.5, 0., .5)]


def calibrated(v):
    """(chọn tham số trên toàn bộ train như notebook, chọn lồng theo fold)."""
    preds = {}
    for w, b in GRID:
        p = (1 - w) * np.stack([S[f"{v}_full_{t}"] for t in "SRN"], 1) + w * np.stack([S[f"{v}_win_{t}"] for t in "SRN"], 1)
        preds[w, b] = (np.log(np.maximum(p, 1e-8)) + [0, 0, b]).argmax(1)
    best = max(GRID, key=lambda g: sum(f1s(y, preds[g])))
    nested = np.zeros(len(pairs), int)
    for f in range(N_FOLDS):
        fit = fold != f
        nested[~fit] = preds[max(GRID, key=lambda g: sum(f1s(y[fit], preds[g][fit])))][~fit]
    print(f"{v}: window, bias = {best}")
    return preds[best], nested


labels = {v: calibrated(v) for v in ("nli0", "nliFT")}
top_rows, gold_rows = [], []


def export(name, ranking, pred):
    position = {(k, d): r for k, order in ranking.items() for r, d in enumerate(order, 1)}
    by_pair = {p: LABELS[c] for p, c in zip(pairs, pred)}
    for k, order in ranking.items():
        top_rows.extend((name, *k, data.key_fold[k], r, d, data.judgments[k].get(d), by_pair.get((k, d))) for r, d in enumerate(order[:10], 1))
    gold_rows.extend((name, *k, data.key_fold[k], position.get((k, d)), d, data.judgments[k][d], by_pair[k, d]) for k, d in pairs)


for name, row_scores in runs.items():
    ranking = to_rankings(data, row_scores, ~data.is_test)
    export(name, ranking, stack({(k, d): r for k, order in ranking.items() for r, d in enumerate(order, 1)}))
    if name == "v4_ens":
        for verifier, (fitted, nested) in labels.items():
            export(f"v4_ens_{verifier}", ranking, fitted)
            export(f"v4_ens_{verifier}_nested", ranking, nested)
columns = ["experiment", "lang", "claim_id", "fold", "rank", "abstract_id", "gold", "label"]
for stem, rows in (("oof_top10", top_rows), ("oof_gold", gold_rows)):
    pd.DataFrame(rows, columns=columns).astype({"rank": "Int32"}).to_parquet(OUT / f"{stem}-local-poolA.parquet", index=False)
print("Đã ghi", OUT, len(top_rows), len(gold_rows))
