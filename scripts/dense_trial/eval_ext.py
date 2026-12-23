"""T1 OOF của cùng một ranker trên ba pool: gốc 280; 280 + m ứng viên RRF cũ (đối chứng); 280 + m ứng viên logreg có jina.
Feature giống nhau ở mọi pool và tính lại trong pool đó: cross-encoder zero-shot đã chấm local, độ dài, ngôn ngữ, prior (lồng fold).
Không có Qwen / BGE-ft / NLI vì chưa chấm cho cặp mới, nên số tuyệt đối thấp hơn v4_ens; chỉ đọc chênh lệch.
    python -I eval_ext.py <branches.pkl> <thư mục vector> <m> <cột CE ...>"""
import site, sys
site.addsitedir(site.getusersitepackages()); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "notebooks/archive/v4_src/offline"), str(Path(__file__).parent)]
import copy, json, pickle
import numpy as np, pandas as pd
from experiments import Data, FoldFeatures, bootstrap, evaluate, run

D = pickle.load(open(sys.argv[1], "rb")); V = Path(sys.argv[2]); m = int(sys.argv[3]); CE = sys.argv[4:]
R3 = ROOT / "outputs/results (1)"; base = Data(R3 / "v3_store/features.parquet", ROOT / "data/raw", R3 / "cc27-cache")
ids = np.array(D["doc_ids"]); title = np.array([len(t) for t in D["titles"]])
F0 = base.F[~base.is_test][["lang", "claim_id", "abstract_id", "gid", "fold", "is_test", "y_A", "abs_len", "title_len", "lang_ar"] + CE].reset_index(drop=True)
ext = pickle.load(open(V / "ext.pkl", "rb")); nn = pickle.load(open(V / "ext_nn.pkl", "rb"))
ARMS = {"rrf": lambda k: ext[k]["rrf"][:m], "new": lambda k: ext[k]["new"][:m], "B": lambda k: ext[k]["rrf"][:m] + nn[k], "new+nn": lambda k: ext[k]["new"][:m] + nn[k]}  # B = pool phiên B khi m = 120
S = {c: pickle.load(open(V / f"ext_{c}.pkl", "rb")) for c in CE}
gid = {k: g for k, g in F0.groupby(["lang", "claim_id"])["gid"].first().items()}; fold = dict(zip(zip(F0["lang"], F0["claim_id"]), F0["fold"]))
inpool = F0.groupby(['lang', 'claim_id'])['abstract_id'].agg(set).to_dict()  # pool thật trên Kaggle; pool dựng lại lệch vài tài liệu (fp32 so với fp16)
val = {"Supports": 2, "Refutes": 2, "Not Enough Information": 1}
# độ dài abstract: lấy từ corpus, cùng định nghĩa log1p(len("title. abstract"))
from data import load_documents
abs_len = np.array([len(x) for x in load_documents()])


def arm(which):
    F = F0
    if which:
        rows = [(k[0], k[1], int(ids[d]), gid[k], fold[k], False, val.get(base.judgments[k].get(int(ids[d])), 0), np.log1p(abs_len[d]),
                 np.log1p(title[d]), float(k[0] == "ar"), *(S[c][k, d] for c in CE)) for k in ext for d in dict.fromkeys(ARMS[which](k)) if int(ids[d]) not in inpool[k]]
        print(which, 'thêm TB', round(len(rows) / len(ext), 1), 'ứng viên/claim', flush=True)
        F = pd.concat([F0, pd.DataFrame(rows, columns=F0.columns)]).sort_values("gid", kind="stable").reset_index(drop=True)
        assert not F.duplicated(["gid", "abstract_id"]).any()
    for c in CE:
        g = F.groupby("gid")[c]; F = F.assign(**{f"{c}__z": (F[c] - g.transform("mean")) / g.transform("std"), f"{c}__rk": g.rank(pct=True, ascending=False),
                                                 f"{c}__rkabs": np.log1p(g.rank(ascending=False)), f"{c}__gap": g.transform("max") - F[c]})
    d = copy.copy(base); d.F = F; d.gids, d.docs, d.fold = F["gid"].to_numpy(), F["abstract_id"].to_numpy(), F["fold"].to_numpy()
    d.is_test = np.zeros(len(F), bool); d.row_key = list(zip(F["lang"], F["claim_id"])); d.keys = {g: k for k, g in gid.items()}
    y = F["y_A"].to_numpy(); d.labels = {"A": y, "SR": (y == 2).astype("int8"), "B": (y > 0).astype("int8")}
    return d


ff0 = FoldFeatures(base, 20); res, out = {}, {}
for name in (None, *ARMS):
    d = arm(name); ff = copy.copy(ff0); ff.data = d; cols = ["abs_len", "title_len", "lang_ar"] + [c for c in d.F if c.split("__")[0] in CE]
    tag = name or "gốc"; pct = lambda s: pd.Series(s).groupby(d.gids).rank(pct=True).to_numpy()
    a = run(d, cols, fold_feats=ff, seeds=(27, 28, 29, 30, 31)); b = run(d, cols, ranker="logreg", fold_feats=ff)
    for n, s in (("ltr", a), ("logreg", b), ("ens", pct(a) + pct(b))): evaluate(d, s, f"{tag}:{n}", res)
for n in ("ltr", "logreg", "ens"):
    for x, y in (("rrf", "gốc"), ("new", "gốc"), ("new", "rrf"), ("B", "gốc"), ("new", "B"), ("new+nn", "B"), ("new+nn", "new")):
        out[f"{x}-{y}:{n}"] = bootstrap(res, f"{x}:{n}", f"{y}:{n}"); print(f"Δ {x} − {y} ({n})", {l: [round(v, 4) for v in t] for l, t in out[f"{x}-{y}:{n}"].items()}, flush=True)


def both(x, y, n=2000):  # trung bình hai ngôn ngữ: lấy mẫu lại theo claim_id vì AR và DE là cùng claim
    P, Q = res[x]["per"], res[y]["per"]; qs = sorted({k[1] for k in P}); langs = [[l for l in ("ar", "de") if (l, q) in P] for q in qs]
    d = np.array([np.mean([P[l, q]["mean"] - Q[l, q]["mean"] for l in ls]) for q, ls in zip(qs, langs)])
    s = d[np.random.default_rng(27).integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), *np.percentile(s, [5, 95]).tolist()]


for c in list(out):
    n = c.split(":")[1]; x, y = c.split(":")[0].split("-"); out[c]["tb"] = both(f"{x}:{n}", f"{y}:{n}"); print("TB", c, [round(v, 4) for v in out[c]["tb"]], flush=True)
pickle.dump({n: {k: v["mean"] for k, v in r["per"].items()} for n, r in res.items()}, open(V.parent / f"per_claim_{m}_{'-'.join(CE)}.pkl", "wb"))
json.dump({"m": m, "ce": CE, "t1": {n: r["A"] for n, r in res.items()}, "delta": out}, open(V.parent / f"eval_ext_{m}_{'-'.join(CE)}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
