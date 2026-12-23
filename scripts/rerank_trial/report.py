"""T1 OOF và Δ so với mốc 10 seed. Phép so chính: ens5, nemo (CI 95%, đăng ký trước); phần còn lại để tham khảo."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "outputs/ceiling/retrans"))
from common import *  # noqa: E402,F403

sys.stdout.reconfigure(encoding="utf-8")
RES = ROOT / "outputs/rerank_trial"
d = Data(); B = Boot(d); P = lambda s: np.round(pct(d, s) * 560).astype("int64")  # noqa: E731  số nguyên: cộng không sai số
get = lambda n, k: sum(np.load(RES / f"{n}_f{f}.npz")[k] for f in range(N_FOLDS))  # noqa: E731
b = np.load(CACHE / "base_s1.npz"); ltr = b["ltr"] + sum(np.load(CACHE / f"t1_s2_base_f{f}.npz")["ltr"] for f in range(5)); lr = b["lr"]
M = {"ltr": P(ltr), "logreg": P(lr)}; base = t1(d, M["ltr"] + M["logreg"]); out = {"mốc": show(d, "mốc (10 seed)", base)}
has = lambda n: all((RES / f"{n}_f{f}.npz").exists() for f in range(N_FOLDS))  # noqa: E731


def cmp(name, s, main=False):
    per = t1(d, s); r = show(d, name, per); x = B.delta(per, base, level=95); print("    Δ CI95", fmt(x)); print("    Δ CI90", fmt(B.delta(per, base)))
    r["delta95"] = x; out[name] = r
    if main:
        r["pass"] = bool(x["TB"]["lo"] > 0 and min(x["AR"]["delta"], x["DE"]["delta"]) >= -0.003); print("    >>> QUY TẮC", name, "ĐẠT" if r["pass"] else "KHÔNG ĐẠT")


for n in ("ltr", "logreg"):
    cmp(n + " đơn", M[n])
new = [n for n in ("xgb", "cat", "net") if has(n)]
for n in new:
    M[n] = P(get(n, "s")); cmp(n + " đơn", M[n]); cmp("mốc + " + n, M["ltr"] + M["logreg"] + M[n])
if len(new) == 3:
    cmp("ens5", sum(M[n] for n in ("ltr", "logreg", "xgb", "cat", "net")), True)
    top = {n: order_of(d, M[n].astype(float))[:, :10] for n in M}
    print("trùng top 10 với mốc:", {n: round(float(np.mean([len(set(a) & set(c)) for a, c in zip(top[n], order_of(d, (M["ltr"] + M["logreg"]).astype(float))[:, :10])])), 2) for n in M})
if has("plain"):
    cmp("kiểm tra: học lại mốc", P(get("plain", "ltr")) + P(get("plain", "lr")))
if (RES / "nemo.npz").exists():
    z = np.load(RES / "nemo.npz"); q = d.col(["qwen4_orig"])[:, 0]
    for n, v in (("Nemotron đơn, top 30", z["S"]), ("Qwen-4B đơn, cùng top 30", q[z["R"]])):
        s = np.full(len(d.y), -1e6) - np.tile(np.arange(POOL_K), d.G); s[z["R"].ravel()] = v.ravel(); cmp(n, s)
if has("nemo"):
    a, l = P(get("nemo", "ltr")), P(get("nemo", "lr")); cmp("nemo", a + l, True)
    if len(new) == 3:
        cmp("nemo + 3 ranker mới", a + l + M["xgb"] + M["cat"] + M["net"])
json.dump(out, open(RES / "report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
