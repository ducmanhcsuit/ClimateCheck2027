"""Hạ tầng chung cho các thử nghiệm rerank trên pool A (feature v3 phiên 3, 280 ứng viên mỗi claim).

Chỉ giữ dòng train (OOF không cần dòng test), float32, để tiến trình dưới 1 GB.
Ranker, fold, prior và metric giữ đúng như notebooks/archive/v4_src/offline/experiments.py (mốc "v4:ens").
"""
import atexit
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "outputs/ceiling"
OUT = S / "retrans"
CACHE = OUT / "cache"
R3 = ROOT / "outputs/results (1)"
LABELS = ("Supports", "Refutes", "Not Enough Information")
N_FOLDS, POOL_K, THREADS = 5, 280, 4
LGBM_PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], learning_rate=0.05,
                   num_leaves=15, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                   bagging_freq=1, lambda_l2=1.0, lambdarank_truncation_level=20, verbose=-1)


# ---------------- Khóa tài nguyên dùng chung với các agent khác ----------------
class HeavyLock:
    """mkdir S/heavy.lock; đã có thì chờ, kiểm lại mỗi ~15 giây. Chỉ gỡ khóa do chính tiến trình này tạo."""
    path = S / "heavy.lock"

    def __init__(self, what="", max_wait=3600):
        self.what, self.max_wait, self.held = what, max_wait, False

    def __enter__(self):
        t0, said = time.time(), False
        while True:
            try:
                os.mkdir(self.path)
                self.held = True
                atexit.register(self.release)
                if said:
                    print(f"[khóa] có khóa sau {time.time() - t0:.0f} s", flush=True)
                return self
            except FileExistsError:
                if not said:
                    print(f"[khóa] đang chờ ({self.what})", flush=True)
                    said = True
                if time.time() - t0 > self.max_wait:
                    raise TimeoutError("chờ heavy.lock quá lâu")
                time.sleep(15)

    def release(self):
        if self.held:
            self.held = False
            try:
                os.rmdir(self.path)
            except OSError as e:
                print("[khóa] không gỡ được:", e, flush=True)

    def __exit__(self, *exc):
        self.release()
        return False


# ---------------- Dữ liệu ----------------
def build_cache():
    import polars as pl
    CACHE.mkdir(parents=True, exist_ok=True)
    src = R3 / "v3_store/features.parquet"
    schema = pl.scan_parquet(src).collect_schema()
    feats = [c for c, t in schema.items() if t == pl.Float32]
    n = pl.scan_parquet(src).filter(~pl.col("is_test")).select(pl.len()).collect().item()
    X = np.lib.format.open_memmap(CACHE / "X.npy", mode="w+", dtype="float32", shape=(n, len(feats)))
    for i in range(0, len(feats), 8):
        part = feats[i:i + 8]
        X[:, i:i + len(part)] = pl.scan_parquet(src).filter(~pl.col("is_test")).select(part).collect().to_numpy()
    X.flush()
    m = pl.scan_parquet(src).filter(~pl.col("is_test")).select("gid", "idx", "abstract_id", "fold", "y_A", "judged", "lang", "claim_id").collect()
    np.savez(CACHE / "meta.npz", gid=m["gid"].to_numpy(), idx=m["idx"].to_numpy(), abstract_id=m["abstract_id"].to_numpy(),
             fold=m["fold"].to_numpy(), y=m["y_A"].to_numpy(), judged=m["judged"].to_numpy())
    keys = m.group_by("gid", maintain_order=True).agg(pl.first("lang"), pl.first("claim_id"), pl.first("fold"), pl.len())
    assert (keys["len"] == POOL_K).all()
    keys.write_parquet(CACHE / "keys.parquet")
    json.dump(feats, open(CACHE / "cols.json", "w"))
    print("cache", X.shape, len(keys))


class Data:
    def __init__(self):
        import polars as pl
        if not (CACHE / "cols.json").exists():
            build_cache()
        self.cols = json.load(open(CACHE / "cols.json"))
        self.at = {c: i for i, c in enumerate(self.cols)}
        self.X = np.load(CACHE / "X.npy", mmap_mode="r")
        z = np.load(CACHE / "meta.npz")
        self.idx, self.docs, self.fold, self.y = z["idx"], z["abstract_id"], z["fold"].astype("int64"), z["y"].astype("int8")
        k = pl.read_parquet(CACHE / "keys.parquet")
        self.keys = list(zip(k["lang"], k["claim_id"]))
        self.G = len(self.keys)
        self.g = np.repeat(np.arange(self.G), POOL_K)             # chỉ số claim 0..G-1 theo dòng
        self.key_fold = k["fold"].to_numpy().astype("int64")
        self.is_ar = np.asarray([x[0] == "ar" for x in self.keys])
        # judgments đầy đủ (kể cả cặp ngoài pool), nhãn chuẩn hóa như load_cache.clean
        self.jud = defaultdict(dict)
        for lang in ("ar", "de"):
            d = pl.read_parquet(ROOT / f"data/raw/claims/{lang}/train.parquet")
            for c, a, l in zip(d["claim_id"], d["abstract_id"], d["annotation"]):
                self.jud[lang, c][int(a)] = " ".join(str(l).split())
        self.R = np.asarray([sum(l in LABELS[:2] for l in self.jud[k].values()) for k in self.keys])
        self.N = np.asarray([len(self.jud[k]) for k in self.keys]) - self.R
        # kiểm tra nhãn trong bảng feature khớp judgments
        want = np.asarray([{LABELS[0]: 2, LABELS[1]: 2, LABELS[2]: 1}.get(self.jud[self.keys[a]].get(int(b)), 0)
                           for a, b in zip(self.g[::97], self.docs[::97])])
        assert (want == self.y[::97]).all()

    def col(self, names):
        return np.asarray(self.X[:, [self.at[c] for c in names]])

    def ft_cols(self):
        """Đúng danh sách FT của scripts/dense_trial/eval_t1.py."""
        C = self.cols
        pre = lambda p: [c for c in C if c.startswith(p)]  # noqa: E731
        return ([c for c in C if c.startswith(("rank_", "score_", "pool_"))] + ["n_top50", "abs_len", "title_len", "meta_cites", "lang_ar"]
                + pre("bge0_") + pre("minilm_") + pre("qwen4_") + pre("nli0_") + pre("bgeft_") + pre("nliFT_"))


# ---------------- Metric Task 1 ----------------
def order_of(d, scores):
    """(G, 280) chỉ số dòng, sắp như experiments.to_rankings: điểm giảm dần, rồi abstract_id tăng dần."""
    return np.lexsort((d.docs, -scores, d.g)).reshape(d.G, POOL_K)


def t1(d, scores, order=None):
    """Bảng (G, 5): r@2, r@5, r@10, bpref, mean; NaN khi claim không có S/R. Khớp experiments.t1 (scheme A)."""
    top = (order_of(d, scores) if order is None else order)[:, :10]
    y = d.y[top]
    rel, non = (y == 2), (y == 1)
    out = np.full((d.G, 5), np.nan)
    ok = d.R > 0
    for j, c in enumerate((2, 5, 10)):
        out[:, j] = rel[:, :c].sum(1) / np.maximum(np.minimum(d.R, c), 1)
    m = np.minimum(d.R, d.N)[:, None]
    seen = np.cumsum(non, 1) - non                               # số non-relevant đứng trên
    gain = np.where(m == 0, 1.0, 1 - np.minimum(seen, m) / np.maximum(m, 1))
    out[:, 3] = (rel * gain).sum(1) / np.maximum(d.R, 1)
    out[:, 4] = out[:, :4].mean(1)
    out[~ok] = np.nan
    return out


def summary(d, per):
    return {l: np.nanmean(per[m], 0) for l, m in (("ar", d.is_ar), ("de", ~d.is_ar))}


def show(d, name, per):
    s = summary(d, per)
    print(f"{name:<34} AR {s['ar'][4]:.4f} DE {s['de'][4]:.4f} TB {(s['ar'][4] + s['de'][4]) / 2:.4f}"
          f" | R@2 {s['ar'][0]:.3f}/{s['de'][0]:.3f} R@5 {s['ar'][1]:.3f}/{s['de'][1]:.3f} R@10 {s['ar'][2]:.3f}/{s['de'][2]:.3f}"
          f" bpref {s['ar'][3]:.3f}/{s['de'][3]:.3f}", flush=True)
    return {"ar": float(s["ar"][4]), "de": float(s["de"][4]), "tb": float((s["ar"][4] + s["de"][4]) / 2),
            "r10_ar": float(s["ar"][2]), "r10_de": float(s["de"][2])}


class Boot:
    """Bootstrap ghép cặp theo claim_id: AR và DE của cùng claim luôn được lấy mẫu cùng nhau."""

    def __init__(self, d, n=10000, seed=27):
        ids = sorted({k[1] for k in d.keys})
        at = {c: i for i, c in enumerate(ids)}
        self.pos = np.full((len(ids), 2), -1)
        for i, k in enumerate(d.keys):
            self.pos[at[k[1]], 0 if k[0] == "ar" else 1] = i
        assert (self.pos >= 0).all()
        self.keep = d.R[self.pos[:, 0]] > 0
        assert (self.keep == (d.R[self.pos[:, 1]] > 0)).all()
        self.pos = self.pos[self.keep]
        self.W = np.random.default_rng(seed).multinomial(len(self.pos), np.full(len(self.pos), 1 / len(self.pos)), n).astype("float32")
        self.W /= self.W.sum(1, keepdims=True)

    def delta(self, a, b, col=4, level=90):
        diff = (a[:, col] - b[:, col])[self.pos]
        diff = np.column_stack([diff, diff.mean(1)])
        s = self.W @ diff
        q = (100 - level) / 2
        lo, hi = np.percentile(s, [q, 100 - q], axis=0)
        t = diff.mean(0) / (diff.std(0, ddof=1) / np.sqrt(len(diff)) + 1e-12)
        return {n: dict(delta=float(diff[:, i].mean()), lo=float(lo[i]), hi=float(hi[i]), t=float(t[i])) for i, n in enumerate(("AR", "DE", "TB"))}


def fmt(x):
    return "  ".join(f"{n} {v['delta']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for n, v in x.items()) + f"  t={x['TB']['t']:.2f}"


# ---------------- Prior theo fold (bản vector hóa của experiments.FoldFeatures) ----------------
class Prior:
    NAMES = ("nn_j_max", "nn_sr_max", "nn_sr_sum", "prior_j", "prior_nei", "prior_sr")   # thứ tự sorted() như harness gốc

    def __init__(self, d, knn=20, jud=None, sim=None):
        """jud: thay nhãn nguồn (dùng cho kiểm tra xáo nhãn); sim: {key: vector theo self.ids} thay TF-IDF."""
        import polars as pl
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.d, self.knn = d, knn
        jud = jud or d.jud
        self.ids = sorted({k[1] for k in d.keys})
        self.id_at = {q: i for i, q in enumerate(self.ids)}
        kf = {k[1]: f for k, f in zip(d.keys, d.key_fold)}
        self.id_fold = np.asarray([kf[q] for q in self.ids])
        self.fold_size = np.bincount(self.id_fold, minlength=N_FOLDS)
        self.j_of = [jud.get(("de", q)) or jud.get(("ar", q)) for q in self.ids]
        self.sr = defaultdict(lambda: np.zeros(N_FOLDS))
        self.jd = defaultdict(lambda: np.zeros(N_FOLDS))
        for q, labels in zip(self.ids, self.j_of):
            f = self.id_fold[self.id_at[q]]
            for a, l in labels.items():
                self.jd[a][f] += 1
                if l in LABELS[:2]:
                    self.sr[a][f] += 1
        if sim is None:
            tr = next(iter((R3 / "cc27-cache").glob("translations-*.json")))
            english = {(l, q): t for l, q, t in json.loads(tr.read_text(encoding="utf-8"))}
            # giống harness: fit trên mọi claim (train + test) theo thứ tự gid của bảng feature
            allkeys = pl.scan_parquet(R3 / "v3_store/features.parquet").select("gid", "lang", "claim_id").unique(["gid"]).collect().sort("gid")
            texts = [english[l, q] for l, q in zip(allkeys["lang"], allkeys["claim_id"])]
            pos = {k: i for i, k in enumerate(zip(allkeys["lang"], allkeys["claim_id"]))}
            M = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), stop_words="english").fit_transform(texts)
            self.sim = np.zeros((d.G, len(self.ids)), "float64")
            for lang in ("ar", "de"):
                rows = [i for i, k in enumerate(d.keys) if k[0] == lang]
                self.sim[rows] = (M[[pos[d.keys[i]] for i in rows]] @ M[[pos[lang, q] for q in self.ids]].T).toarray()
        else:
            self.sim = sim
        self.row_of = [{int(a): i * POOL_K + j for j, a in enumerate(d.docs[i * POOL_K:(i + 1) * POOL_K])} for i in range(d.G)]
        self.self_id = np.asarray([self.id_at[k[1]] for k in d.keys])

    def neighbours(self, i, outer):
        """Láng giềng được phép của claim i khi model ngoài fold `outer`: loại fold của chính claim và fold outer."""
        g = self.d.key_fold[i]
        ex = {int(g)} | (set() if outer is None else {int(x) for x in np.atleast_1d(outer)})
        allowed = ~np.isin(self.id_fold, list(ex))
        allowed[self.self_id[i]] = False
        sims = np.where(allowed, self.sim[i], -1.0)
        top = np.argsort(-sims)[:self.knn]
        return [(int(t), float(sims[t])) for t in top if sims[t] > 0], ex

    def columns(self, outer):
        d = self.d
        out = {c: np.zeros(len(d.docs), "float32") for c in self.NAMES}
        folds = np.arange(N_FOLDS)
        for i in range(d.G):
            rows = self.row_of[i]
            neigh, ex = self.neighbours(i, outer)
            mask = ~np.isin(folds, list(ex))
            n_src = self.fold_size[mask].sum()
            for a, r in rows.items():
                if a in self.jd:
                    s = self.sr[a][mask].sum() if a in self.sr else 0.0
                    j = self.jd[a][mask].sum()
                    out["prior_sr"][r], out["prior_j"][r] = s / n_src * 100, j / n_src * 100
                    out["prior_nei"][r] = out["prior_j"][r] - out["prior_sr"][r]
            srs, js = defaultdict(list), defaultdict(list)
            for t, s in neigh:
                for a, l in self.j_of[t].items():
                    if a in rows:
                        js[a].append(s)
                        if l in LABELS[:2]:
                            srs[a].append(s)
            for a, v in srs.items():
                out["nn_sr_max"][rows[a]], out["nn_sr_sum"][rows[a]] = max(v), sum(v)
            for a, v in js.items():
                out["nn_j_max"][rows[a]] = max(v)
        return np.stack([out[c] for c in self.NAMES], 1)


# ---------------- Ranker ----------------
def pct(d, s):
    """Hạng phần trăm trong claim, trung bình khi bằng điểm (như pandas rank(pct=True))."""
    from scipy.stats import rankdata
    return (rankdata(s.reshape(d.G, POOL_K), axis=1) / POOL_K).ravel()


def fit_lgbm(d, X, y, fit, inner, seed, params=None, num_round=1000):
    import lightgbm as lgb
    p = dict(params or LGBM_PARAMS, seed=seed, deterministic=True, num_threads=THREADS)
    size = lambda m: np.full(int(m.sum()) // POOL_K, POOL_K)  # noqa: E731
    dtr = lgb.Dataset(X[fit], y[fit], group=size(fit))
    dva = lgb.Dataset(X[inner], y[inner], group=size(inner), reference=dtr)
    m = lgb.train(p, dtr, num_round, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
    return m


def fit_logreg(X, y, fit, seed=27, C=1.0):
    from sklearn.linear_model import LogisticRegression
    miss = np.isnan(X)
    fill = np.nan_to_num(np.nanmedian(np.where(miss[fit], np.nan, X[fit]), axis=0)).astype("float32")
    Z = np.where(miss, fill, X).astype("float32")
    mu, sd = Z[fit].mean(0), Z[fit].std(0)
    sd[sd == 0] = 1
    Z = (Z - mu) / sd
    any_miss = miss.any(0)
    if any_miss.any():
        Z = np.hstack([Z, miss[:, any_miss].astype("float32")])
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=seed).fit(Z[fit], (y == 2).astype(int)[fit])
    return m, Z
