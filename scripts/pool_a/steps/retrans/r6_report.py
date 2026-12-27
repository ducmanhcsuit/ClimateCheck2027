import sys; sys.stdout.reconfigure(encoding="utf-8")
from common import *
import csv
d = Data(); B = Boot(d); b = np.load(CACHE / "base_s1.npz"); q = np.load(CACHE / "quart.npz"); band = dict(zip(q["ids"].tolist(), q["band"].tolist()))
seen = {r["claim_id"] for r in csv.DictReader(open(ROOT / "docs/paper/data/translation_reading.csv", encoding="utf-8"))} | {"cc27_" + x for x in "0407 0434 0011 0687 0090 0849 0616 0922 0629 0947 0208".split()}
ens = lambda a, r: pct(d, a) + pct(d, r)  # noqa: E731
T = {"mốc": {k: t1(d, s) for k, s in (("ltr", b["ltr"]), ("lr", b["lr"]), ("ens", ens(b["ltr"], b["lr"])))}}; show(d, "mốc ens", T["mốc"]["ens"])
for n in sys.argv[1:]:
    z = [np.load(CACHE / f"t1_{n}_f{f}.npz") for f in range(5)]; a, r = sum(x["ltr"] for x in z), sum(x["lr"] for x in z); T[n] = {"ltr": t1(d, a), "lr": t1(d, r), "ens": t1(d, ens(a, r))}
    show(d, n + " ens", T[n]["ens"])
    for k in ("ens", "ltr", "lr"): print("   Δ T1", k, fmt(B.delta(T[n][k], T["mốc"][k])))
    print("   Δ R@10 ens", fmt(B.delta(T[n]["ens"], T["mốc"]["ens"], col=2)))
    D = {k[1]: T[n]["ens"][i, 4] - T["mốc"]["ens"][i, 4] for i, k in enumerate(d.keys) if k[0] == "ar" and d.R[i] > 0}
    print("   Δ AR theo ¼ cosine:", " ".join("%+.4f" % np.mean([v for c, v in D.items() if band[c] == g]) for g in range(4)))
    x = np.array([v for c, v in D.items() if c not in seen]); w = np.random.default_rng(27).integers(0, len(x), (10000, len(x))); print(f"   Δ AR bỏ {len(D) - len(x)} claim đã đọc: {x.mean():+.4f}", np.percentile(x[w].mean(1), [5, 95]).round(4), "tăng/giảm/hòa", sum(v > 1e-9 for v in D.values()), sum(v < -1e-9 for v in D.values()), sum(abs(v) <= 1e-9 for v in D.values()))
for a, c in (("claude_cheap", "qwen06_cheap"),):
    if a in T and c in T: print("mới − đối chứng (rẻ):", fmt(B.delta(T[a]["ens"], T[c]["ens"])))
