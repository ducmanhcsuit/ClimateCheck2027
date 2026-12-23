"""Chạy các thí nghiệm Task 1 offline. python run_t1.py <features.parquet> <data/raw> <cc27-cache> <out.json>"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiments import Data, FoldFeatures, bootstrap, evaluate, run  # noqa: E402

features_path, data_dir, cache_dir, out_path = sys.argv[1:5]
only = set(sys.argv[5:])
data = Data(features_path, data_dir, cache_dir)
C = list(data.F.columns)
G = {
    "retrieval": [c for c in C if c.startswith(("rank_", "score_", "pool_")) or c == "n_top50"],
    "meta": ["abs_len", "title_len", "meta_cites", "lang_ar"],
    "bge0": [c for c in C if c.startswith("bge0_")],
    "minilm": [c for c in C if c.startswith("minilm_")],
    "qwen": [c for c in C if c.startswith("qwen4_")],
    "nli": [c for c in C if c.startswith("nli0_")],
    "bgeft": [c for c in C if c.startswith("bgeft_")],
    "nliFT": [c for c in C if c.startswith("nliFT_")],
}


def cols(*groups):
    return [c for g in groups for c in G[g]]


ALL = ("retrieval", "meta", "bge0", "minilm", "qwen", "nli")
FT = ALL + ("bgeft", "nliFT")
results = {}
ff = None


def want(name):
    return not only or name in only


def fold_feats():
    global ff
    if ff is None:
        ff = FoldFeatures(data)
    return ff


# Tái lập v3 (kiểm tra harness khớp manifest: ltr_all 0.3611/0.3880, ltr_ft_nliFT 0.3658/0.3952, logreg_all 0.3629/0.3872)
for name, kw in [
    ("ltr_all", dict(cols=cols(*ALL))),
    ("logreg_all", dict(cols=cols(*ALL), ranker="logreg")),
    ("ltr_ft_nliFT", dict(cols=cols(*FT))),
    ("logreg_ft_nliFT", dict(cols=cols(*FT), ranker="logreg")),
    ("ltr_ft_nliFT_SR", dict(cols=cols(*FT), label="SR")),
    ("ltr_ft_nliFT_s5", dict(cols=cols(*FT), seeds=(27, 28, 29, 30, 31))),
    ("ltr_ft_nliFT_prior", dict(cols=cols(*FT), fold_feats="nested")),
    ("ltr_ft_nliFT_prior_leaky", dict(cols=cols(*FT), fold_feats="leaky")),
    ("logreg_ft_nliFT_prior", dict(cols=cols(*FT), ranker="logreg", fold_feats="nested")),
    ("ltr_ft_nliFT_prior_s5", dict(cols=cols(*FT), fold_feats="nested", seeds=(27, 28, 29, 30, 31))),
]:
    if not want(name):
        continue
    mode = kw.pop("fold_feats", None)
    if mode:
        kw["fold_feats"] = fold_feats()
        kw["nested"] = mode == "nested"
    evaluate(data, run(data, **kw), name, results)


def rank_avg(names):
    import pandas as pd
    total = 0
    for n in names:
        total = total + pd.Series(results[n]["scores"]).groupby(data.gids).rank(pct=True).to_numpy()
    return total / len(names)


for name, members in [
    ("ens_ltr_logreg_ft", ["ltr_ft_nliFT", "logreg_ft_nliFT"]),
    ("ens_ltr_logreg_SR_ft", ["ltr_ft_nliFT", "logreg_ft_nliFT", "ltr_ft_nliFT_SR"]),
    ("ens_prior", ["ltr_ft_nliFT_prior", "logreg_ft_nliFT_prior"]),
    ("ens_prior_s5", ["ltr_ft_nliFT_prior_s5", "logreg_ft_nliFT_prior"]),
]:
    if all(m in results for m in members) and want(name):
        evaluate(data, rank_avg(members), name, results)

ref = "ltr_ft_nliFT"
summary = {}
for name, r in results.items():
    summary[name] = {"A": r["A"], "B": r["B"]}
    if ref in results and name != ref:
        summary[name]["vs_" + ref] = bootstrap(results, name, ref)
        print(f"{name:<28} vs {ref}: " + " ".join(f"{l} {v[0]:+.4f}[{v[1]:+.4f},{v[2]:+.4f}]" for l, v in summary[name]["vs_" + ref].items()))
Path(out_path).write_text(json.dumps(summary, indent=1), encoding="utf-8")
with open(Path(out_path).with_suffix(".scores.pkl"), "wb") as f:
    pickle.dump({n: r["scores"] for n, r in results.items()}, f)
