"""Đo OOF Task 1 / Task 2 của các thay đổi tầng CPU cho v4 trên dữ liệu thật (bảng feature của một run v3).

Đầu vào: v3_store/features.parquet (một dòng mỗi cặp claim x abstract trong pool), claims train, cache dịch.
Không đọc nhãn test (không có); không dùng Codabench. Ranker và fold giống 10_experiments của v3.

    python experiments.py <features.parquet> <data/raw> <cc27-cache> [tên thí nghiệm ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
from load_cache import LABELS, N_FOLDS, SEED, load_claims, load_translations  # noqa: E402

LGBM_PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], learning_rate=0.05,
                   num_leaves=15, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                   bagging_freq=1, lambda_l2=1.0, lambdarank_truncation_level=20, verbose=-1)
TOP_K = 10


class Data:
    def __init__(self, features_path, data_dir, cache_dir):
        F = pd.read_parquet(features_path)
        self.F = F
        self.claims, self.judgments, self.split = load_claims(data_dir)
        self.keys = list(dict.fromkeys(zip(F["lang"], F["claim_id"])))  # theo gid tăng dần
        assert (F["gid"].diff().fillna(0) >= 0).all()
        self.gids = F["gid"].to_numpy()
        self.docs = F["abstract_id"].to_numpy()
        self.is_test = F["is_test"].to_numpy()
        self.fold = F["fold"].to_numpy()
        self.train_keys = [k for k in self.keys if self.split[k] == "train"]
        self.test_keys = [k for k in self.keys if self.split[k] == "test"]
        self.key_fold = {k: int(f) for k, f in zip(self.keys, F.groupby("gid")["fold"].first())}
        self.row_key = [self.keys[g] for g in self.gids]
        y = F["y_A"].to_numpy()
        self.labels = {"A": y, "SR": (y == 2).astype("int8"), "B": (y > 0).astype("int8")}
        tr = load_translations(cache_dir)
        self.english = next(iter(tr.values()))

    def gold(self, k, scheme="A"):
        wanted = LABELS if scheme == "B" else LABELS[:2]
        return {d for d, l in self.judgments.get(k, {}).items() if l in wanted}


def t1(data, ranks, keys, scheme="A"):
    per = {}
    for k in keys:
        rel = data.gold(k, scheme)
        if not rel:
            continue
        top = ranks[k][:TOP_K]
        non = set(data.judgments[k]) - rel
        R, N = len(rel), len(non)
        m = {f"r@{c}": len(set(top[:c]) & rel) / min(R, c) for c in (2, 5, 10)}
        seen, total = 0, 0.
        for d in top:
            if d in rel:
                total += 1. if min(R, N) == 0 else 1 - min(seen, min(R, N)) / min(R, N)
            elif d in non:
                seen += 1
        m["bpref"] = total / R
        m["mean"] = (m["r@2"] + m["r@5"] + m["r@10"] + m["bpref"]) / 4
        per[k] = m
    out = {}
    for lang in ("ar", "de"):
        rows = [m for k, m in per.items() if k[0] == lang]
        out[lang] = {n: float(np.mean([m[n] for m in rows])) for n in ("r@2", "r@5", "r@10", "bpref", "mean")}
    return out, per


def to_rankings(data, scores, mask):
    sel = np.flatnonzero(mask)
    order = np.lexsort((data.docs[sel], -scores[sel], data.gids[sel]))
    out = {}
    for j in sel[order]:
        out.setdefault(data.keys[data.gids[j]], []).append(int(data.docs[j]))
    return out


def group_sizes(gids, mask):
    _, counts = np.unique(gids[mask], return_counts=True)
    return counts


# ---------------- Feature phụ thuộc fold (prior từ annotation train, láng giềng claim) ----------------
class FoldFeatures:
    """Feature tính từ nhãn train phải lồng theo fold: với model ngoài fold f, dòng của claim thuộc fold g
    chỉ thấy nhãn của các fold khác {f, g}; dòng test và dòng fold f thấy mọi fold khác f.
    Đếm theo claim_id (AR và DE cùng claim_id có cùng nhãn), chuẩn hóa theo số claim nguồn."""

    def __init__(self, data, knn=20, vectors=None):
        """vectors: None = TF-IDF trên bản dịch; hoặc {claim key: vector đã chuẩn hóa} (ví dụ e5)."""
        self.data = data
        ids = sorted({k[1] for k in data.train_keys})
        self.id_fold = {q: data.key_fold[("ar", q)] if ("ar", q) in data.key_fold else data.key_fold[("de", q)] for q in ids}
        self.fold_size = np.bincount([self.id_fold[q] for q in ids], minlength=N_FOLDS)
        jud = {q: data.judgments.get(("de", q)) or data.judgments.get(("ar", q)) for q in ids}
        self.sr = defaultdict(lambda: np.zeros(N_FOLDS))
        self.jd = defaultdict(lambda: np.zeros(N_FOLDS))
        self.doc_sr_claims = defaultdict(list)
        self.doc_j_claims = defaultdict(list)
        for q, labels in jud.items():
            f = self.id_fold[q]
            for d, l in labels.items():
                self.jd[d][f] += 1
                self.doc_j_claims[d].append(q)
                if l in LABELS[:2]:
                    self.sr[d][f] += 1
                    self.doc_sr_claims[d].append(q)
        # Độ tương đồng claim (TF-IDF trên bản dịch tiếng Anh của view chính), cùng ngôn ngữ nguồn.
        if vectors is None:
            texts = [data.english[k] for k in data.keys]
            vec = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), stop_words="english").fit(texts)
            M = vec.transform(texts)
        else:
            from scipy.sparse import csr_matrix
            M = csr_matrix(np.stack([vectors[k] for k in data.keys]))
        self.key_index = {k: i for i, k in enumerate(data.keys)}
        train_rows = {}
        for k in data.train_keys:
            train_rows.setdefault(k[1], []).append(self.key_index[k])
        self.ids = ids
        # sim[k][q] = cosine giữa claim k và claim train q cùng ngôn ngữ với k
        self.sim = {}
        for lang in ("ar", "de"):
            ks = [k for k in data.keys if k[0] == lang]
            src = [("%s" % lang, q) for q in ids]
            S = (M[[self.key_index[k] for k in ks]] @ M[[self.key_index[s] for s in src]].T).toarray()
            for i, k in enumerate(ks):
                self.sim[k] = S[i]
        self.knn = knn

    def columns(self, outer):
        """Mảng feature cho mọi dòng khi model ngoài fold `outer` (None = không lồng: chỉ loại fold của chính dòng)."""
        d = self.data
        n = len(d.docs)
        out = {c: np.zeros(n, dtype="float32") for c in ("prior_sr", "prior_j", "prior_nei", "nn_sr_max", "nn_sr_sum", "nn_j_max")}
        id_folds = np.asarray([self.id_fold[q] for q in self.ids])
        cache = {}
        for j in range(n):
            key = d.row_key[j]
            g = d.key_fold[key]
            excl = {g} if g >= 0 else set()
            if outer is not None:
                excl.add(outer)
            ex = tuple(sorted(excl))
            if (key, ex) not in cache:
                allowed = ~np.isin(id_folds, list(ex))
                if key[1] in self.id_fold:
                    allowed = allowed & (np.asarray(self.ids) != key[1])
                sims = np.where(allowed, self.sim[key], -1.0)
                top = np.argsort(-sims)[:self.knn]
                cache[key, ex] = ({self.ids[t]: sims[t] for t in top if sims[t] > 0}, set(np.asarray(self.ids)[allowed]))
            neigh, allowed_ids = cache[key, ex]
            doc = d.docs[j]
            mask = np.ones(N_FOLDS, bool)
            mask[list(ex)] = False
            n_src = self.fold_size[mask].sum()
            jd = self.jd.get(doc)
            if jd is not None:
                sr = self.sr[doc] if doc in self.sr else np.zeros(N_FOLDS)
                out["prior_sr"][j] = sr[mask].sum() / n_src * 100
                out["prior_j"][j] = jd[mask].sum() / n_src * 100
                out["prior_nei"][j] = out["prior_j"][j] - out["prior_sr"][j]
                srs = [neigh[q] for q in self.doc_sr_claims.get(doc, ()) if q in neigh]
                js = [neigh[q] for q in self.doc_j_claims.get(doc, ()) if q in neigh]
                out["nn_sr_max"][j] = max(srs, default=0)
                out["nn_sr_sum"][j] = sum(srs)
                out["nn_j_max"][j] = max(js, default=0)
        return out


# ---------------- Ranker ----------------
def fit_lgbm(X, y, gids, train_mask, valid_mask, params, seed):
    p = dict(params, seed=seed, deterministic=True, num_threads=8)
    if y.max() <= 1:
        p["label_gain"] = [0, 1]
    dtr = lgb.Dataset(X[train_mask], y[train_mask], group=group_sizes(gids, train_mask), free_raw_data=False)
    dva = lgb.Dataset(X[valid_mask], y[valid_mask], group=group_sizes(gids, valid_mask), reference=dtr)
    return lgb.train(p, dtr, 1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])


def logreg_matrix(X, train_mask):
    missing = np.isnan(X)
    fill = np.nan_to_num(np.nanmedian(np.where(missing[train_mask], np.nan, X[train_mask]), axis=0))
    Z = np.where(missing, fill, X)
    mu, sd = Z[train_mask].mean(0), Z[train_mask].std(0)
    sd[sd == 0] = 1
    return np.hstack([(Z - mu) / sd, missing[:, missing.any(0)].astype("float32")])


def run(data, cols, ranker="lgbm", label="A", fold_feats=None, nested=True, seeds=(SEED,), params=None):
    """Trả về điểm theo dòng: OOF cho train, trung bình các fold cho test."""
    params = params or LGBM_PARAMS
    F = data.F
    base = F[cols].to_numpy(dtype="float32") if cols else np.zeros((len(F), 0), "float32")
    y = data.labels[label]
    scores = np.zeros(len(F))
    for f in range(N_FOLDS):
        X = base
        if fold_feats is not None:
            extra = fold_feats.columns(f if nested else None)
            X = np.hstack([base, np.stack([extra[c] for c in sorted(extra)], 1)])
        held = data.fold == f
        inner = data.fold == (f + 1) % N_FOLDS
        for seed in seeds:
            if ranker == "lgbm":
                fit = (~data.is_test) & ~held & ~inner
                m = fit_lgbm(X, y, data.gids, fit, inner, params, seed)
                pred = m.predict(X, num_iteration=m.best_iteration)
            else:
                fit = (~data.is_test) & ~held
                Z = logreg_matrix(X, fit)
                m = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=seed)
                m.fit(Z[fit], (y == y.max()).astype(int)[fit])
                pred = m.decision_function(Z)
            # chuẩn hóa trong claim để trộn seed/fold không bị lệch thang
            s = pd.Series(pred).groupby(data.gids).rank(pct=True).to_numpy() if len(seeds) > 1 else pred
            scores[held] += s[held] / len(seeds)
            scores[data.is_test] += s[data.is_test] / (len(seeds) * N_FOLDS)
    return scores


def evaluate(data, scores, name, results):
    tr = to_rankings(data, scores, ~data.is_test)
    rep, per = t1(data, tr, data.train_keys)
    rep_b, _ = t1(data, tr, data.train_keys, "B")
    results[name] = {"A": rep, "B": rep_b, "per": per, "scores": scores}
    print(f"{name:<28} AR {rep['ar']['mean']:.4f} DE {rep['de']['mean']:.4f} TB {(rep['ar']['mean'] + rep['de']['mean']) / 2:.4f}"
          f" | R@10 {rep['ar']['r@10']:.3f}/{rep['de']['r@10']:.3f} bpref {rep['ar']['bpref']:.3f}/{rep['de']['bpref']:.3f}"
          f" | B {rep_b['ar']['mean']:.4f}/{rep_b['de']['mean']:.4f}", flush=True)
    return rep


def bootstrap(results, a, b, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    out = {}
    for lang in ("ar", "de"):
        ks = sorted(k for k in results[a]["per"] if k[0] == lang)
        diff = np.asarray([results[a]["per"][k]["mean"] - results[b]["per"][k]["mean"] for k in ks])
        s = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
        out[lang] = (float(diff.mean()), *np.percentile(s, [5, 95]).round(4).tolist())
    return out
