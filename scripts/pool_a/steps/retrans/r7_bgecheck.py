"""Sai số do chỉ chấm lại một phần cặp bằng BGE: 15 claim chấm đủ 280 cặp."""
from rlib import *
from common import CACHE, POOL_K
from scipy.stats import spearmanr
cols = json.load(open(CACHE / "cols.json")); X = np.load(CACHE / "X.npy", mmap_mode="r"); old = np.asarray(X[:, cols.index("bge0_en")]); casc = ~np.isnan(np.asarray(X[:, cols.index("bgeft_en")]))
b = np.load(CACHE / "s_claude_bge.npz"); ml = np.load(CACHE / "s_claude_minilm.npz")
new = np.full(len(X), np.nan); new[b["rows"]] = b["bge0_en"]; s = np.full(len(X), np.nan); s[ml["rows"]] = ml["minilm"]
R = []
for g in np.load(CACHE / "bge_full_claims.npy"):
    i = np.arange(g * POOL_K, (g + 1) * POOL_K); assert np.isfinite(new[i]).all()
    keep = casc[i] | ((-s[i]).argsort().argsort() < 60); t = new[i]; a = np.where(keep, t, old[i]); rt = (-t).argsort().argsort(); ra = (-a).argsort().argsort()
    R.append([keep.sum(), spearmanr(t, a)[0], len(set(np.flatnonzero(rt < 10)) & set(np.flatnonzero(ra < 10))) / 10, len(set(np.flatnonzero(rt < 50)) & set(np.flatnonzero(ra < 50))) / 50, np.abs(rt - ra)[rt < 50].mean(), spearmanr(t, old[i])[0], len(set(np.flatnonzero(rt < 50)) & set(np.flatnonzero((-old[i]).argsort().argsort() < 50))) / 50])
R = np.array(R); print("cặp chấm | spearman | trùng top10 | trùng top50 | lệch hạng TB (top50) || nếu giữ hết điểm cũ: spearman | trùng top50"); print("TB  ", R.mean(0).round(3)); print("kém nhất", R.min(0).round(3))
