"""ftview: MiniLM tinh chỉnh trên bản Claude so với bản NLLB, ba seed mỗi bên. Đăng ký trước: PROGRESS.md, 2026-12-26.
    py -3.14 scripts/rerank_trial/ftview.py [số seed]      cần các thư mục minilm_ft* do minilm_ft.sh tạo"""
import minilm_ft as M
from minilm_ft import *  # noqa: F403

BASE = ROOT / "outputs/rerank_trial"
SEEDS = (27, 127, 227)[:int(sys.argv[1]) if len(sys.argv) > 1 else 3]


def ensemble(d, a, b):
    get = lambda p, k: sum(np.load(str(p) % f)[k] for f in range(N_FOLDS))  # noqa: E731
    return t1(d, pct(d, get(a, "ltr") + get(b, "ltr")) + pct(d, get(a, "lr")))


d = Data()
B = Boot(d)
ref = ensemble(d, DE / "t1_main_27_f%d.npz", DE / "t1_main_32_f%d.npz")
show(d, "mt2_de", ref)
alone, full = {}, {}
for view, tail in (("Claude", ""), ("NLLB", "_nllb")):
    one, ens = [], []
    for s in SEEDS:
        M.OUTM = BASE / ("minilm_ft" + ("" if s == 27 else f"_s{s}") + tail)
        one.append(t1(d, M.column(d)))
        ens.append(ensemble(d, M.OUTM / "t1_27_f%d.npz", M.OUTM / "t1_32_f%d.npz"))
        show(d, f"{view} seed {s}, đứng riêng", one[-1])
        show(d, f"{view} seed {s}, ensemble", ens[-1])
    alone[view], full[view] = np.mean(one, 0), np.mean(ens, 0)
    show(d, f"{view} TB {len(SEEDS)} seed, đứng riêng", alone[view])
    show(d, f"{view} TB {len(SEEDS)} seed, ensemble", full[view])
for n, x in (("V1 đứng riêng", alone), ("V2 ensemble", full)):
    v = B.delta(x["Claude"], x["NLLB"], level=97.5)
    print(f"{n}, Claude − NLLB, CI 97,5%:", fmt(v), ">>>", "TRÊN 0" if v["TB"]["lo"] > 0 else "KHÔNG TRÊN 0")
for n in full:
    print(f"mô tả, {n} − mt2_de, CI 95%:", fmt(B.delta(full[n], ref, level=95)))
