import sys; sys.stdout.reconfigure(encoding="utf-8")
from common import *
d = Data(); B = Boot(d); L = lambda p: tuple(sum(np.load(str(p) % f)[k] for f in range(5)) for k in ("ltr", "lr"))
ten = lambda a, b: ((a[0] + b[0]) / 2, a[1]); S = {"mt2 (mốc)": ten(L(CACHE / "t1_claude_addcheap_f%d.npz"), L(CACHE / "t1_s2_addcheap_f%d.npz"))}
if (OUTC / "t1_cfull_32_f4.npz").exists(): S["mốc đủ (AR đủ)"] = ten(L(CACHE / "t1_claude_add_f%d.npz"), L(CACHE / "t1_s2_add_f%d.npz"))
for n in ("main", "sep", "cfull"):
    if all((OUTC / f"t1_{n}_{s}_f{f}.npz").exists() for s in (27, 32) for f in range(5)): S[n] = ten(L(OUTC / f"t1_{n}_27_f%d.npz"), L(OUTC / f"t1_{n}_32_f%d.npz"))
T = {n: t1(d, pct(d, a) + pct(d, r)) for n, (a, r) in S.items()}
for n in T: show(d, n, T[n])
for a, b in (("main", "mt2 (mốc)"), ("sep", "mt2 (mốc)"), ("cfull", "mốc đủ (AR đủ)"), ("cfull", "mt2 (mốc)")):
    if a in T and b in T: print(f"Δ {a} − {b}: CI90", fmt(B.delta(T[a], T[b])), "\n      CI95", fmt(B.delta(T[a], T[b], level=95)))
if "main" in T:
    for nm, S1, p in (("27-31", 27, "t1_claude_addcheap_f%d.npz"), ("32-36", 32, "t1_s2_addcheap_f%d.npz")):
        a, r = L(OUTC / f"t1_main_{S1}_f%d.npz"); b, q = L(CACHE / p); print("  main theo bộ seed", nm, fmt(B.delta(t1(d, pct(d, a) + pct(d, r)), t1(d, pct(d, b) + pct(d, q)))))
