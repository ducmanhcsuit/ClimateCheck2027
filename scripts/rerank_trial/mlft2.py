"""mlft2: 4 cột MiniLM tính từ trung bình điểm của hai seed tinh chỉnh (27, 127). Đăng ký trước: PROGRESS.md, 2026-12-26.
    py -3.14 scripts/rerank_trial/mlft2.py fit <fold> <27|32> | report"""
import minilm_ft as M
from minilm_ft import *  # noqa: F403

BASE = ROOT / "outputs/rerank_trial"
RUNS, OUT2, single = (BASE / "minilm_ft", BASE / "minilm_ft_s127"), BASE / "mlft2", M.column


def column(d):
    out = []
    for M.OUTM in RUNS:
        out.append(single(d))
    M.OUTM = OUT2
    return np.mean(out, 0)


def report():
    d = Data()
    B = Boot(d)

    def get(folder):
        a, b = ([np.load(folder / f"t1_{s}_f{f}.npz") for f in range(N_FOLDS)] for s in (27, 32))
        return t1(d, pct(d, sum(z["ltr"] for z in a) + sum(z["ltr"] for z in b)) + pct(d, sum(z["lr"] for z in a)))
    s27, s127, both = map(get, (*RUNS, OUT2))
    base = (s27 + s127) / 2
    for n, x in {"mlft s27": s27, "mlft s127": s127, "TB hai bản một seed (mốc)": base, "mlft2": both}.items():
        show(d, n, x)
    show(d, "MiniLM gộp hai seed, đứng riêng", t1(d, column(d)))
    x = B.delta(both, base, level=95)
    print("M1 mlft2 − mốc, CI 95%:", fmt(x), ">>>", "ĐẠT" if x["TB"]["lo"] > 0 and min(x["AR"]["delta"], x["DE"]["delta"]) >= -.003 else "KHÔNG ĐẠT")


if __name__ == "__main__":
    OUT2.mkdir(parents=True, exist_ok=True)
    M.column, M.OUTM = column, OUT2
    fit(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "fit" else report()
