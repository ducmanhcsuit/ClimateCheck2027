import sys; sys.stdout.reconfigure(encoding="utf-8")
from common import *
d = Data(); B = Boot(d); L = lambda n: tuple(sum(np.load(CACHE / f"t1_{n}_f{f}.npz")[k] for f in range(5)) for k in ("ltr", "lr"))
b = np.load(CACHE / "base_s1.npz"); S1 = {"base": (b["ltr"], b["lr"]), "full": L("claude_full"), "add": L("claude_add"), "addcheap": L("claude_addcheap")}; S2 = {n: L("s2_" + n) for n in S1}
S10 = {n: ((S1[n][0] + S2[n][0]) / 2, S1[n][1]) for n in S1}
for t, S in (("seed 27-31", S1), ("seed 32-36", S2), ("10 seed", S10)):
    T = {n: t1(d, pct(d, a) + pct(d, r)) for n, (a, r) in S.items()}; show(d, t + " mốc", T["base"])
    for n in ("add", "addcheap"): show(d, "  " + n, T[n]); print("   Δ", n, fmt(B.delta(T[n], T["base"])))
    print("   Δ add − addcheap", fmt(B.delta(T["add"], T["addcheap"])))
