"""T1 OOF khi thêm cosine của model dense mới làm feature, trên đúng pool 280 của v3 phiên 3 (harness v4_src/offline).
    python -I eval_t1.py <thư mục vector model> ..."""
import site, sys
site.addsitedir(site.getusersitepackages()); sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "notebooks/archive/v4_src/offline"))
import json
import numpy as np, pandas as pd
from experiments import Data, FoldFeatures, bootstrap, evaluate, run

R3 = ROOT / "outputs/results (1)"
d = Data(R3 / "v3_store/features.parquet", ROOT / "data/raw", R3 / "cc27-cache")
C = list(d.F.columns); G = lambda p: [c for c in C if c.startswith(p)]
FT = ([c for c in C if c.startswith(("rank_", "score_", "pool_"))] + ["n_top50", "abs_len", "title_len", "meta_cites", "lang_ar"]
      + G("bge0_") + G("minilm_") + G("qwen4_") + G("nli0_") + G("bgeft_") + G("nliFT_"))
ff, S5, res, sc = FoldFeatures(d, 20), (27, 28, 29, 30, 31), {}, {}
pct = lambda s: pd.Series(s).groupby(d.gids).rank(pct=True).to_numpy()


def trio(tag, cols):
    a = run(d, cols, fold_feats=ff, seeds=S5); b = run(d, cols, ranker="logreg", fold_feats=ff)
    for n, s in (("ltr", a), ("logreg", b), ("ens", pct(a) + pct(b))):
        sc[f"{tag}:{n}"] = s; evaluate(d, s, f"{tag}:{n}", res)


trio("v4", FT)
out = {}
for folder in map(Path, sys.argv[1:]):
    m, z = folder.name, np.load(folder / "pair_cos.npz", allow_pickle=False)
    new = []
    for kind in ("en", "orig"):
        c = f"{m}_{kind}"; s = pd.Series(z[kind].astype("float32")); g = s.groupby(d.gids)
        d.F[c], d.F[c + "__z"] = s.to_numpy(), ((s - g.transform("mean")) / (g.transform("std") + 1e-6)).to_numpy("float32")
        d.F[c + "__rk"], d.F[c + "__gap"] = np.log1p(g.rank(ascending=False, method="first")).to_numpy("float32"), (s - g.transform("max")).to_numpy("float32")
        new += [c, c + "__z", c + "__rk", c + "__gap"]
    trio(m, FT + new)
    for n in ("ltr", "logreg", "ens"):
        out[f"{m}:{n}"] = bootstrap(res, f"{m}:{n}", f"v4:{n}"); print("Δ", m, n, out[f"{m}:{n}"], flush=True)
json.dump({"t1": {n: r["A"] for n, r in res.items()}, "delta": out}, open(ROOT / "outputs/dense_trial/eval_t1.json", "w"), indent=1)
