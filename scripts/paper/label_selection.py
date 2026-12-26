"""Mỗi scorer dự báo "abstract đã được gán nhãn" hay "abstract là S/R"? Pool A (280 ứng viên), train, zero-shot và OOF có sẵn.
    py -3.14 scripts/paper/label_selection.py [common]     common: chỉ tính trên ứng viên mà Qwen3-Reranker-4B đã chấm

Hai AUC trong từng claim: (1) có nhãn so với chưa nhãn; (2) S/R so với NEI, chỉ trong các abstract có nhãn.
CI 95%, bootstrap theo claim_id. AUC (2) bị giới hạn khoảng giá trị vì nhãn đã qua bước chọn, nên hai cột không so trực tiếp về độ lớn;
chỉ so các scorer với nhau trong cùng một cột."""
import json
import sys

import numpy as np
import polars as pl
from scipy.stats import rankdata

sys.stdout.reconfigure(encoding="utf-8")
C = "outputs/ceiling/retrans/cache/"
X, cols = np.load(C + "X.npy", mmap_mode="r"), json.load(open(C + "cols.json"))
meta, keys = np.load(C + "meta.npz"), pl.read_parquet(C + "keys.parquet").sort("gid")
SCORERS = {"BM25 (bản dịch)": "score_bm25_nllb13", "Dense (bản dịch)": "score_dense_nllb13", "Dense (claim gốc)": "score_dense_orig",
           "MiniLM MS MARCO": "minilm_en", "BGE (claim gốc)": "bge0_orig", "BGE (bản dịch)": "bge0_en", "Qwen3-Reranker-4B": "qwen4_orig",
           "NLI zero-shot": "nli0_evid", "BGE tinh chỉnh (OOF)": "bgeft_en", "NLI tinh chỉnh (OOF)": "nliFT_evid"}
REF = "MiniLM MS MARCO"
gid, y, judged = np.searchsorted(keys["gid"], meta["gid"]), meta["y"], meta["judged"]  # gid gốc có khoảng trống của tập test
assert (keys["gid"].to_numpy()[gid] == meta["gid"]).all()
if "common" in sys.argv:
    KEEP = ~np.isnan(np.asarray(X[:, cols.index("qwen4_orig")]))
    X, gid, y, judged = np.asarray(X[KEEP]), gid[KEEP], y[KEEP], judged[KEEP]
    SCORERS = {n: c for n, c in SCORERS.items() if not np.isnan(X[:, cols.index(c)]).any()}
assert (np.diff(gid) >= 0).all()
cut = np.flatnonzero(np.r_[True, np.diff(gid) > 0, True])
claims = keys["claim_id"].to_list()
lang = keys["lang"].to_list()
ids = {c: i for i, c in enumerate(sorted(set(claims)))}
W = np.random.default_rng(27).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 5000)


def auc(score, pos):
    n = pos.sum()
    return (rankdata(score)[pos].sum() - n * (n + 1) / 2) / (n * (len(pos) - n)) if 0 < n < len(pos) else np.nan


def per_claim(column, mode):
    """Trung bình AR/DE theo claim_id; NaN nếu cả hai ngôn ngữ đều không tính được. Ô trống lấy giá trị nhỏ nhất trong claim."""
    s, out = np.asarray(X[:, cols.index(column)], dtype="float64"), np.full((len(ids), 2), np.nan)
    for a, b in zip(cut[:-1], cut[1:]):
        g = gid[a]
        v, j, r = s[a:b], judged[a:b], y[a:b] == 2
        v = np.where(np.isnan(v), np.nanmin(v) - 1 if np.isfinite(v).any() else 0, v)
        out[ids[claims[g]], int(lang[g] == "de")] = auc(v, j) if mode == "judged" else auc(v[j], r[j])
    n = (~np.isnan(out)).sum(1)
    return np.where(n > 0, np.nansum(out, 1) / np.maximum(n, 1), np.nan)


def ci(x):
    ok = ~np.isnan(x)
    b = (W[:, ok] @ x[ok]) / W[:, ok].sum(1)
    return f"{x[ok].mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]", int(ok.sum())


if __name__ == "__main__":
    miss = {n: float(np.isnan(np.asarray(X[:, cols.index(c)])).mean()) for n, c in SCORERS.items()}
    res = {m: {n: per_claim(c, m) for n, c in SCORERS.items()} for m in ("judged", "SR")}
    print("| Scorer | Ô trống | AUC có nhãn / chưa nhãn | hiệu so với MiniLM | AUC S/R / NEI | hiệu so với MiniLM |\n|---|---:|---:|---:|---:|---:|")
    for n in SCORERS:
        a, b = res["judged"], res["SR"]
        print(f"| {n} | {miss[n]:.0%} | {ci(a[n])[0]} | {ci(a[n] - a[REF])[0]} | {ci(b[n])[0]} | {ci(b[n] - b[REF])[0]} |")
    print("số claim:", ci(res["judged"][REF])[1], "và", ci(res["SR"][REF])[1])
