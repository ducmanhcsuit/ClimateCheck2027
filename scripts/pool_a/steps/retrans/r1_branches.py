from rlib import *
from types import SimpleNamespace
what = sys.argv[1]; t0 = time.time(); cfg, sh = setup(); ar, V = views(sh); out = {}
def check(name, keys, new):
    d = pl.scan_parquet(ROOT / f"outputs/v5_local/{'01' if 'bm25' in name else '02'}/branches/{name}.parquet").filter((pl.col("lang").cast(pl.String) == "ar") & pl.col("claim_id").is_in([k[1] for k in keys])).select("claim_id", "abstract_id", "rank").collect().sort("claim_id", "rank")
    old = {("ar", c): a for c, a in d.group_by("claim_id", maintain_order=True).agg("abstract_id").rows()}
    print("  khớp nhánh đã lưu", name, np.mean([len(set(sh.doc_ids[np.asarray(new[k][0], int)].tolist()[:100]) & set(old.get(k, [])[:100])) / max(1, len(old.get(k, [])[:100])) for k in keys if old.get(k)]).round(4), flush=True)
if what == "bm25":
    from climatecheck.retrieval.lexical import Fts5Index
    ix = Fts5Index(cfg, sh); s = ar[::39]; f = ix.query_many([V["nllb"][k] for k in s], 600, rare=True)
    for p, n in enumerate(("bm25", "bm25_rare")): check(n, s, {k: v[p] for k, v in zip(s, f)})
    for v in ("claude", "qwen06"):
        f = ix.query_many([V[v][k] for k in ar], 600, rare=True)
        for p, n in enumerate(("bm25", "bm25_rare")): out[v, n] = {k: x[p] for k, x in zip(ar, f)}
        print(v, round(time.time() - t0), "s", flush=True)
else:
    from climatecheck.common.encoders import encode_queries, find_vectors, search
    for enc in ("e5", "jina"):
        fo = find_vectors(cfg, sh, enc); assert fo, enc
        for v in ("nllb", "claude", "qwen06"):
            q = encode_queries(cfg, enc, [V[v][k] for k in ar]); r, sc = search(cfg, fo, q, 600); b = {k: (r[i].tolist(), sc[i].tolist()) for i, k in enumerate(ar)}
            np.save(H / f"cache/q_{enc}_{v}.npy", q)
            if v == "nllb": check(enc + "_en", ar, b)
            else: out[v, enc + "_en"] = b
        print(enc, round(time.time() - t0), "s", flush=True)
pickle.dump(out, open(H / f"cache/br_{what}.pkl", "wb"))
