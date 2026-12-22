"""Dựng phần NN_POOL_CLAIMS=20 của phiên B (PRIOR.pool_docs trong notebooks/archive/v4_src/06_pool.py) cho claim train, ghi ext_nn.pkl và in recall từng pool.
    python -I make_nn.py <branches.pkl> <thư mục vector>"""
import site, sys
site.addsitedir(site.getusersitepackages()); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "notebooks/archive/v4_src/offline"))
import json, pickle
import numpy as np
from experiments import Data, FoldFeatures
D = pickle.load(open(sys.argv[1], "rb")); V = Path(sys.argv[2]); ids = D["doc_ids"]; row = {d: i for i, d in enumerate(ids)}
R3 = ROOT / "outputs/results (1)"; base = Data(R3 / "v3_store/features.parquet", ROOT / "data/raw", R3 / "cc27-cache"); ff = FoldFeatures(base, 20)
ext = pickle.load(open(V / "ext.pkl", "rb")); pool = base.F.groupby(["lang", "claim_id"])["abstract_id"].agg(set).to_dict()
qs = np.asarray(ff.ids); qf = np.array([ff.id_fold[q] for q in ff.ids]); nn = {}
for k in ext:
    s = np.where((qf != base.key_fold[k]) & (qs != k[1]), ff.sim[k], -1.0); best = {}
    for t in np.argsort(-s, kind="stable")[:20]:
        if s[t] > 0:
            q = ff.ids[t]
            for d in {**base.judgments.get(("ar", q), {}), **base.judgments.get(("de", q), {})}: best[d] = max(best.get(d, -1.), float(s[t]))
    nn[k] = [row[d] for d in sorted(best, key=lambda d: (-best[d], d)) if d not in pool[k]]
pickle.dump(nn, open(V / "ext_nn.pkl", "wb"))
gold = {k: {d for d, l in base.judgments[k].items() if l in ("Supports", "Refutes")} for k in ext}; out = {}
for n, f in {"gốc": lambda k: [], "rrf120": lambda k: ext[k]["rrf"][:120], "rrf120+nn (phiên B)": lambda k: ext[k]["rrf"][:120] + nn[k], "jina120": lambda k: ext[k]["new"][:120],
             "jina120+nn": lambda k: ext[k]["new"][:120] + nn[k], "jina188": lambda k: ext[k]["new"][:188], "jina188+nn": lambda k: ext[k]["new"][:188] + nn[k]}.items():
    P = {k: pool[k] | {ids[d] for d in f(k)} for k in ext}
    out[n] = {"size": float(np.mean([len(p) for p in P.values()])), **{l: float(np.mean([len(P[k] & gold[k]) / len(gold[k]) for k in ext if k[0] == l and gold[k]])) for l in ("ar", "de")}}
    print(f"{n:22s} cỡ {out[n]['size']:.1f}  recall {out[n]['ar']:.4f} / {out[n]['de']:.4f}", flush=True)
json.dump(out, open(V.parent / "pool_nn.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
