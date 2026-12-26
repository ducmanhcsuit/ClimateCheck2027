"""Ablation của mt2_de trên pool A: bỏ lần lượt từng nhóm trong 19 cột của bản dịch thứ hai. Đăng ký trước: PROGRESS.md, 2026-12-25.
    py -3.14 scripts/rerank_trial/mt2_ablate.py fit <no_bm25|no_e5|no_minilm|no_pool|no_prior|none> <fold> <seed đầu>
    py -3.14 scripts/rerank_trial/mt2_ablate.py report
    Chế độ only_<bm25|e5|minilm|pool|prior>: chỉ thêm một nhóm vào nền NLLB; đọc bằng report_only."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "outputs/ceiling/retrans"))
from common import *  # noqa: E402,F403

sys.stdout.reconfigure(encoding="utf-8")
OUTA, DE = ROOT / "outputs/rerank_trial/mt2_ablate", S / "retrans_de/cache"
GROUPS = {"no_bm25": ("rank_bm25", "score_bm25"), "no_e5": ("rank_dense", "score_dense"), "no_minilm": ("minilm_",), "no_pool": ("n_top50", "pool_")}
SCORERS = {"only_bge0": ("bge0_en",), "only_bgeft": ("bgeft_en",), "only_nli": ("nli0_", "nliFT_")}   # điểm trên bản dịch thứ hai, bảng "full"


def fit(mode, f, s0):
    t0, d = time.time(), Data()
    ft, ar = d.ft_cols(), np.repeat(d.is_ar, POOL_K)
    base = d.col(ft)
    N = base.copy()
    N[ar] = np.load(CACHE / "F_claude_cheap.npy")
    changed = [i for i in range(N.shape[1]) if not np.array_equal(N[:, i], base[:, i], equal_nan=True)]
    N[~ar] = np.load(DE / "F_claude_cheap.npy")
    assert len(changed) == 13 and sum(ft[i].startswith(sum(GROUPS.values(), ())) for i in changed) == 13
    if mode in SCORERS:
        N[ar], N[~ar] = np.load(CACHE / "F_claude_full.npy"), np.load(DE / "F_claude_full.npy")
        kept = [i for i in range(N.shape[1]) if ft[i].startswith(SCORERS[mode]) and not np.array_equal(N[:, i], base[:, i], equal_nan=True)]
        print(mode, len(kept), "cột")
    elif mode == "only_minilmcov":                                # MiniLM mới chỉ ở đúng các cặp mà BGE được chấm lại
        i = ft.index("minilm_en")
        rows = np.concatenate([np.load(CACHE / "s_claude_bge.npz")["rows"], np.load(DE / "s_claude_bge.npz")["rows"]])
        new, v = N[:, i].copy(), base[:, i].astype("float64")
        v[rows] = new[rows]
        V = v.reshape(d.G, POOL_K)
        sd = V.std(1, ddof=1, keepdims=True)
        kept = [ft.index("minilm_en" + s) for s in ("", "__z", "__gap", "__rk")]
        def columns(V, sd):
            from scipy.stats import rankdata
            return np.stack([V.ravel(), ((V - V.mean(1, keepdims=True)) / sd).ravel(), (V.max(1, keepdims=True) - V).ravel(), (rankdata(-V, axis=1) / POOL_K).ravel()], 1)
        W = new.astype("float64").reshape(d.G, POOL_K)            # chuẩn hóa phải khớp cách dựng bảng gốc
        assert np.abs(columns(W, W.std(1, ddof=1, keepdims=True)) - N[:, kept]).max() < 1e-4
        N[:, kept] = columns(V, sd)
        print(mode, "tỷ lệ cặp dùng điểm mới", round(len(rows) / len(v), 3))
    elif mode.startswith("only_"):                                  # chỉ thêm một nhóm vào nền NLLB
        kept = [i for i in changed if ft[i].startswith(GROUPS.get("no_" + mode[5:], ("\0",)))]
    else:
        kept = [i for i in changed if not ft[i].startswith(GROUPS.get(mode, ("\0",)))]
    parts = [base, np.load(CACHE / f"prior_f{f}.npy"), N[:, kept]]
    if mode != "no_prior" and (mode == "only_prior" or not mode.startswith("only_")):
        Q = np.load(CACHE / f"prior_claude_f{f}.npy").copy()
        Q[~ar] = np.load(DE / f"prior_claude_f{f}.npy")[~ar]
        parts.append(Q)
    X = np.hstack(parts)
    del base, N, parts
    held, inner = d.fold == f, d.fold == (f + 1) % N_FOLDS
    ltr, lr = np.zeros(len(d.y)), np.zeros(len(d.y))
    for s in range(s0, s0 + 5):
        m = fit_lgbm(d, X, d.y, ~held & ~inner, inner, s)
        ltr[held] += pct(d, m.predict(X, num_iteration=m.best_iteration, num_threads=THREADS))[held] / 5
    if s0 == 27:
        m, Z = fit_logreg(X, d.y, ~held)
        lr[held] = m.decision_function(Z)[held]
    np.savez(OUTA / f"t1_{mode}_{s0}_f{f}.npz", ltr=ltr, lr=lr)
    print(mode, s0, f, X.shape, round(time.time() - t0), "s", flush=True)
    if mode == "none":                                            # kiểm tra: không bỏ gì thì phải ra đúng mt2_de đã lưu
        z = np.load(DE / f"t1_main_{s0}_f{f}.npz")
        print("lệch so với mt2_de đã lưu:", float(np.abs(z["ltr"] - ltr).max()), float(np.abs(z["lr"] - lr).max()) if s0 == 27 else "")


def report():
    d = Data()
    B = Boot(d)
    get = lambda p, k: sum(np.load(str(p) % f)[k] for f in range(N_FOLDS))  # noqa: E731
    ens = lambda a, b: t1(d, pct(d, get(a, "ltr") + get(b, "ltr")) + pct(d, get(a, "lr")))  # noqa: E731
    full = ens(DE / "t1_main_27_f%d.npz", DE / "t1_main_32_f%d.npz")
    show(d, "mt2_de", full)
    for m in (*GROUPS, "no_prior"):
        T = ens(OUTA / f"t1_{m}_27_f%d.npz", OUTA / f"t1_{m}_32_f%d.npz")
        show(d, m, T)
        print("   Δ mt2_de − " + m + ", CI 95%:", fmt(B.delta(full, T, level=95)), flush=True)


def report_only():
    d = Data()
    B = Boot(d)
    get = lambda p, k: sum(np.load(str(p) % f)[k] for f in range(N_FOLDS))  # noqa: E731
    ens = lambda a, b, lr: t1(d, pct(d, a + b) + pct(d, lr))  # noqa: E731
    s1 = np.load(CACHE / "base_s1.npz")
    nllb = ens(s1["ltr"], get(CACHE / "t1_s2_base_f%d.npz", "ltr"), get(CACHE / "t1_s2_base_f%d.npz", "lr"))
    full = ens(get(DE / "t1_main_27_f%d.npz", "ltr"), get(DE / "t1_main_32_f%d.npz", "ltr"), get(DE / "t1_main_27_f%d.npz", "lr"))
    show(d, "nllb", nllb)
    show(d, "mt2_de", full)
    print("   Δ mt2_de − nllb, CI 95%:", fmt(B.delta(full, nllb, level=95)))
    for m in ("bm25", "e5", "minilm", "pool", "prior", "bge0", "bgeft", "nli", "minilmcov"):
        if not (OUTA / f"t1_only_{m}_32_f4.npz").exists():
            continue
        a, b = OUTA / f"t1_only_{m}_27_f%d.npz", OUTA / f"t1_only_{m}_32_f%d.npz"
        T = ens(get(a, "ltr"), get(b, "ltr"), get(a, "lr"))
        show(d, "only_" + m, T)
        print(f"   Δ only_{m} − nllb, CI 95%:", fmt(B.delta(T, nllb, level=95)))
        print(f"   Δ mt2_de − only_{m}, CI 95%:", fmt(B.delta(full, T, level=95)), flush=True)


if __name__ == "__main__":
    OUTA.mkdir(parents=True, exist_ok=True)
    fit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])) if sys.argv[1] == "fit" else {"report": report, "report_only": report_only}[sys.argv[1]]()
