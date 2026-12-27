from rlib import *
cfg, sh = setup(); ar = [k for k in sh.train if k[0] == "ar" and sh.gold(k)]; de = [("de", k[1]) for k in ar]; new = {}
for w in ("bm25", "dense"): new |= pickle.load(open(H / f"cache/br_{w}.pkl", "rb"))
rng = np.random.default_rng(27); W = rng.multinomial(len(ar), np.full(len(ar), 1 / len(ar)), 10000) / len(ar)
ci = lambda x: "%+.4f [%+.4f, %+.4f]" % (x.mean(), *np.percentile(W @ x, [5, 95]))
q = np.load(ROOT / "outputs/dense_trial/jina5s/queries.npz"); vec = dict(zip(zip(q["lang"].tolist(), q["claim_id"].tolist()), q["en"].astype("float32")))
cos = np.array([vec[a] @ vec[b] / np.linalg.norm(vec[a]) / np.linalg.norm(vec[b]) for a, b in zip(ar, de)]); band = np.digitize(cos, np.quantile(cos, [.25, .5, .75]))
np.savez(H / "cache/quart.npz", ids=[k[1] for k in ar], cos=cos, band=band)
allk = [k for k in sh.train if k[0] == "ar"]; qn = np.load(H / "cache/q_jina_claude.npy").astype("float32"); at = {k: i for i, k in enumerate(allk)}
cn = np.array([qn[at[a]] @ vec[b] / np.linalg.norm(qn[at[a]]) / np.linalg.norm(vec[b]) for a, b in zip(ar, de)])
print("cosine với bản dịch DE theo tứ phân vị: NLLB", [round(float(cos[band == b].mean()), 3) for b in range(4)], "mới", [round(float(cn[band == b].mean()), 3) for b in range(4)])
miss = {(l, c, a) for l, c, a in pl.read_parquet(ROOT / "outputs/ceiling/bundle/gold_master.parquet").filter((pl.col("lang") == "ar") & (pl.col("label") != "Not Enough Information") & pl.col("final_E4").is_null()).select("lang", "claim_id", "abstract_id").rows()}
rec = lambda br, ks, c: np.array([len(set(br[k][0][:c]) & sh.gold(k)) / len(sh.gold(k)) for k in ks]); U = {"cũ": set(), "mới": set()}
for n in ("bm25", "bm25_rare", "e5_en", "jina_en"):
    p = ROOT / f"outputs/v5_local/{'01' if 'bm25' in n else '02'}/branches/{n}.parquet"
    g = pl.read_parquet(p, columns=["lang", "claim_id", "abstract_id", "rank"]).filter(pl.col("claim_id").is_in([k[1] for k in ar])).with_columns(pl.col("lang").cast(pl.String)).sort("lang", "claim_id", "rank").group_by("lang", "claim_id", maintain_order=True).agg("abstract_id")
    old = {k: ([], []) for k in ar + de} | {(l, c): ([sh.row_of[x] for x in a], []) for l, c, a in g.rows()}; cl = new["claude", n]
    for c in (50, 100, 280, 600):
        o, m = rec(old, ar, c), rec(cl, ar, c); print(f"{n:9} @{c:<3} NLLB {o.mean():.4f} mới {m.mean():.4f} DE {rec(old, de, c).mean():.4f} Δ {ci(m - o)}" + (" | Δ theo ¼: " + " ".join(f"{(m - o)[band == b].mean():+.3f}" for b in range(4)) if c in (100, 600) else ""))
    for t, br in (("cũ", old), ("mới", cl)):
        U[t] |= {x for x in miss if sh.row_of[x[2]] in set(br[x[0], x[1]][0])}
print("cặp S/R AR ngoài pool E4:", len(miss), "| 4 nhánh top 600 tìm được: cũ", len(U["cũ"]), "mới", len(U["mới"]), "hợp", len(U["cũ"] | U["mới"]))
