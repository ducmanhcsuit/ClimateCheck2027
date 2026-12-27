"""Dựng lại feature của dòng AR bằng một bản dịch, pool cố định. python r4_feats.py <view> <rẻ|đủ> ; view nllb: đối chiếu với bảng gốc."""
from rlib import *
from common import Data, Prior, CACHE, POOL_K, N_FOLDS, R3
from scipy.stats import rankdata
view, mode = sys.argv[1:3]; d = Data(); sh = load_shared(load_settings(), text=False); ft = d.ft_cols(); at = {c: i for i, c in enumerate(ft)}
gs = np.flatnonzero(d.is_ar); rows = (gs[:, None] * POOL_K + np.arange(POOL_K)).ravel(); F = d.col(ft)[rows].copy(); F0 = F.copy(); did = d.docs[rows].reshape(-1, POOL_K); keys = [d.keys[i] for i in gs]
def stored(n):
    g = pl.read_parquet(ROOT / f"outputs/v5_local/{'01' if 'bm25' in n else '02'}/branches/{n}.parquet", columns=["lang", "claim_id", "abstract_id", "score", "rank"]).with_columns(pl.col("lang").cast(pl.String)).filter(pl.col("lang") == "ar").sort("claim_id", "rank").group_by("claim_id", maintain_order=True).agg("abstract_id", "score")
    return {("ar", c): (a, s) for c, a, s in g.rows()}
new = {}
if view != "nllb":
    for w in ("bm25", "dense"): new |= pickle.load(open(H / f"cache/br_{w}{'_q' if view == 'qwen06' else ''}.pkl", "rb"))
B = {n: {k: ([int(sh.doc_ids[i]) for i in x[0]], list(x[1])) for k, x in new[view, n].items()} if (view, n) in new else stored(n) for n in ("bm25", "bm25_rare", "e5_en", "e5_orig")}
nm = {"bm25": "bm25_nllb13", "bm25_rare": "bm25rare_nllb13", "e5_en": "dense_nllb13", "e5_orig": "dense_orig"}; top50 = np.zeros(did.shape); rrf = np.zeros(did.shape)
for n in B:
    r = np.full(did.shape, np.nan); s = r.copy()
    for i, k in enumerate(keys):
        a, sc = B[n].get(k, ([], [])); pos = {x: j for j, x in enumerate(a)}
        for j, x in enumerate(did[i]):
            if x in pos: r[i, j], s[i, j] = pos[x] + 1, sc[pos[x]]
    has = np.array([bool(B["bm25_rare"].get(k, ([],))[0]) for k in keys])[:, None]; w = {"bm25": np.where(has, .30, .40), "bm25_rare": .10, "e5_en": .27, "e5_orig": .33}[n]
    rrf += np.nan_to_num(w / (40 + r)); top50 += np.nan_to_num(r, nan=1e9) <= 50
    if n != "e5_orig": F[:, at["rank_" + nm[n]]], F[:, at["score_" + nm[n]]] = np.log1p(r).ravel(), s.ravel()
F[:, at["n_top50"]] = top50.ravel(); F[:, at["pool_rrf"]] = rrf.ravel(); o = np.array([np.lexsort((did[i], -rrf[i])).argsort() + 1 for i in range(len(gs))]); F[:, at["pool_rank"]] = np.log1p(o).ravel()
def norm(c, v):
    M = v.reshape(-1, POOL_K).astype("float64"); ok = ~np.isnan(M); sd = np.nanstd(M, 1, ddof=1, keepdims=True); sd = np.where((sd == 0) | np.isnan(sd), 1, sd)
    F[:, at[c]] = v; F[:, at[c + "__z"]] = ((M - np.nanmean(M, 1, keepdims=True)) / sd).ravel(); F[:, at[c + "__gap"]] = (np.nanmax(M, 1, keepdims=True) - M).ravel()
    F[:, at[c + "__rk"]] = (rankdata(-M, axis=1, nan_policy="omit") / ok.sum(1, keepdims=True)).ravel()
def put(f):
    z = np.load(CACHE / f"s_{view}_{f}.npz"); idx = np.searchsorted(rows, z["rows"]); return {c: (idx, z[c]) for c in z.files if c != "rows"}
def over(c, iv):
    v = F0[:, at[c]].copy(); v[iv[0]] = iv[1]; return v
if view == "nllb":
    for c in ("minilm_en", "bge0_en", "bgeft_en"): norm(c, F0[:, at[c]])
else:
    m = put("minilm"); norm("minilm_en", over("minilm_en", m["minilm"]))
    if mode == "đủ":
        b = put("bge"); norm("bge0_en", over("bge0_en", b["bge0_en"])); v = over("bgeft_en", b["bgeft_en"]); v[np.isnan(F0[:, at["bgeft_en"]])] = np.nan; norm("bgeft_en", v)
        n = put("nli")
        for c, iv in n.items(): F[:, at[c]] = over(c, iv)
        for a in ("nli0", "nliFT"): norm(a + "_evid", 1 - F[:, at[a + "_full_N"]])
if view == "nllb":
    print("lệch lớn nhất so với bảng gốc:"); [print(" ", c, float(np.nanmax(np.abs(F[:, i] - F0[:, i]))).__round__(5), "NaN lệch", int((np.isnan(F[:, i]) != np.isnan(F0[:, i])).sum())) for c, i in at.items() if not np.array_equal(F[:, i], F0[:, i], equal_nan=True)]; print("số cột khớp tuyệt đối", sum(np.array_equal(F[:, i], F0[:, i], equal_nan=True) for i in at.values()), "/", len(ft))
# prior kNN với bản dịch mới
from sklearn.feature_extraction.text import TfidfVectorizer
en = {(l, q): t for l, q, t in json.loads(next(iter((R3 / "cc27-cache").glob("translations-*.json"))).read_text(encoding="utf-8"))}
if view != "nllb": en |= {k: t for k, t in zip(keys, [dict((c, t) for _, c, t in json.load(open(H / {"claude": "ar_claude.json", "qwen06": "cache/qwen06_ar.json"}[view], encoding="utf-8")))[k[1]] for k in keys])} if False else {("ar", c): t for _, c, t in json.load(open(H / {"claude": "ar_claude.json", "qwen06": "cache/qwen06_ar.json"}[view], encoding="utf-8"))}
ak = pl.scan_parquet(R3 / "v3_store/features.parquet").select("gid", "lang", "claim_id").unique(["gid"]).collect().sort("gid").select("lang", "claim_id").rows(); ps = {k: i for i, k in enumerate(ak)}
M = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), stop_words="english").fit_transform([en[k] for k in ak]); ids = sorted({k[1] for k in d.keys}); sim = np.zeros((d.G, len(ids)))
for l in ("ar", "de"):
    r = [i for i, k in enumerate(d.keys) if k[0] == l]; sim[r] = (M[[ps[d.keys[i]] for i in r]] @ M[[ps[l, q] for q in ids]].T).toarray()
P = Prior(d, sim=sim)
for f in range(N_FOLDS):
    p = P.columns(f)
    if view == "nllb": print("prior", f, "lệch", float(np.abs(p - np.load(CACHE / f"prior_f{f}.npy")).max()))
    else: np.save(CACHE / f"prior_{view}_f{f}.npy", p)
if view != "nllb": np.save(CACHE / f"F_{view}_{'full' if mode == 'đủ' else 'cheap'}.npy", F); print("ghi", F.shape, "cột đổi", sum(not np.array_equal(F[:, i], F0[:, i], equal_nan=True) for i in at.values()))
