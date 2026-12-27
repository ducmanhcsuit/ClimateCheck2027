from rlib import *
from climatecheck.common.contract import branch_meta
from climatecheck.common.metrics import claim_recall, mean_by_lang, paired_delta, show_delta
from climatecheck.fusion.pooling import V44, base_pool, extend, fuse_learned
t0 = time.time(); cfg, sh = setup(); br = {}
for n in V44:
    g = pl.read_parquet(ROOT / f"outputs/v5_local/{'01' if 'bm25' in n else '02'}/branches/{n}.parquet", columns=["lang", "claim_id", "abstract_id", "score", "rank"]).with_columns(pl.col("lang").cast(pl.String)).sort("lang", "claim_id", "rank").group_by("lang", "claim_id", maintain_order=True).agg("abstract_id", "score")
    br[n] = {k: ([], []) for k in sh.keys} | {(l, c): ([sh.row_of[x] for x in a], s) for l, c, a, s in g.rows()}; del g
new = {}
for w in ("bm25", "dense"): new |= pickle.load(open(H / f"cache/br_{w}.pkl", "rb"))
R = {}
for v in ("nllb", "claude"):
    b = br if v == "nllb" else {n: (br[n] | {k: (list(map(int, x[0])), list(map(float, x[1]))) for k, x in new["claude", n].items()} if ("claude", n) in new else br[n]) for n in V44}
    base = base_pool(sh, b); fu = fuse_learned(cfg, sh, b, list(V44)); ex = extend(sh, b, list(V44), base, fu, lambda k: 120); P = {k: base[k] + ex[k] for k in sh.keys}
    R[v] = (claim_recall(sh, base), claim_recall(sh, P)); pickle.dump({k: base[k] for k in sh.train if k[0] == "ar"}, open(H / f"cache/base_{v}.pkl", "wb"))
    print(v, "base", mean_by_lang(R[v][0]), "V44", mean_by_lang(R[v][1]), round(time.time() - t0), "s", flush=True)
for i, n in enumerate(("base 280", "V44 400")): print(n, show_delta(paired_delta(R["claude"][i], R["nllb"][i])))
