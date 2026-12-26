"""Tinh chỉnh MiniLM với positive là NEI (nei) hoặc S/R cùng số nhóm (srm), pool A. Đăng ký trước: PROGRESS.md, 2026-12-25 (judged_ft).
    py -3.14 scripts/rerank_trial/judged_ft.py nei|srm check | gpu <fold> | fit <fold> <seed đầu>
    py -3.14 scripts/rerank_trial/judged_ft.py report
    py -3.14 scripts/rerank_trial/judged_ft.py top ...      positive là abstract chưa nhãn ở top 20 cascade (đăng ký 2026-12-26)
    FT_SEED=127 ... nei ...                                 lặp lại nei với seed khác; report2 so các bản ghép
Mọi thứ khác (mô hình, bản dịch, lr, 1 epoch, seed, cách chấm OOF) dùng nguyên mã của minilm_ft.py."""
import random

import minilm_ft as M
from minilm_ft import *  # noqa: F403

OUTJ = ROOT / "outputs/rerank_trial/judged_ft"


def groups(d, order, fold, relevant):
    """Mỗi abstract có nhãn thuộc loại đang xét + 5 abstract chưa nhãn ở hạng [20, 200) của cascade."""
    rng, out = random.Random(SEED * 100 + fold), []
    for g, k in enumerate(d.keys):
        if d.key_fold[g] == fold:
            continue
        labels = d.jud[k]
        free = [a for a in d.docs[g * POOL_K + order[g, NEG_RANKS[0]:NEG_RANKS[1]]].tolist() if a not in labels]
        for p in [a for a, l in sorted(labels.items()) if (l in LABELS[:2]) == relevant][:MAX_POS]:
            out.append((g, [p] + rng.sample(free, GROUP - 1)))
    return rng.sample(out, len(out))


def top_groups(d, order, fold):
    """Như nei, cùng claim và cùng số nhóm, nhưng positive là abstract chưa nhãn ở hạng 1–20 của cascade: không dùng nhãn nào."""
    rng, out = random.Random(SEED * 100 + fold), []
    for g, k in enumerate(d.keys):
        if d.key_fold[g] == fold:
            continue
        labels, ranked = d.jud[k], d.docs[g * POOL_K + order[g]].tolist()
        n = min(MAX_POS, sum(l not in LABELS[:2] for l in labels.values()))
        head, free = ([a for a in ranked[i:j] if a not in labels] for i, j in ((0, NEG_RANKS[0]), NEG_RANKS))
        out += [(g, [p] + rng.sample(free, GROUP - 1)) for p in rng.sample(head, n)]
    return rng.sample(out, len(out))


def pick(kind):
    def f(d, order, fold):
        nei = groups(d, order, fold, False)
        s = nei if kind == "nei" else top_groups(d, order, fold) if kind == "top" else groups(d, order, fold, True)[:len(nei)]
        assert len(s) == len(nei)
        if kind == "top":
            assert all(not set(x) & set(d.jud[d.keys[g]]) for g, x in s)
            return s
        assert all((d.jud[d.keys[g]][x[0]] in LABELS[:2]) == (kind == "srm") and not set(x[1:]) & set(d.jud[d.keys[g]]) for g, x in s)
        return s
    M.groups_of, M.OUTM = f, OUTJ / (kind if SEED == 27 else f"{kind}_s{SEED}")
    M.OUTM.mkdir(parents=True, exist_ok=True)


def auc_by_claim(d, v, mode):
    """AUC trong từng claim: có nhãn / chưa nhãn, hoặc S/R / NEI."""
    from scipy.stats import rankdata
    out, y, v = np.full(d.G, np.nan), d.y.reshape(d.G, POOL_K), v.reshape(d.G, POOL_K)
    for g in range(d.G):
        use = np.ones(POOL_K, bool) if mode == "judged" else y[g] > 0
        p = (y[g] > 0 if mode == "judged" else y[g] == 2)[use]
        n = p.sum()
        if 0 < n < len(p):
            out[g] = (rankdata(v[g][use])[p].sum() - n * (n + 1) / 2) / (n * (len(p) - n))
    return out


def report_all():
    d = Data()
    B = Boot(d)
    get = lambda p, k: sum(np.load(str(p) % f)[k] for f in range(N_FOLDS))  # noqa: E731
    ens = lambda a, b: t1(d, pct(d, get(a, "ltr") + get(b, "ltr")) + pct(d, get(a, "lr")))  # noqa: E731
    score, full = {"gốc": original(d)}, {"mt2_de": ens(DE / "t1_main_27_f%d.npz", DE / "t1_main_32_f%d.npz")}
    for n, p in (("mlft", ROOT / "outputs/rerank_trial/minilm_ft"), ("srm", OUTJ / "srm"), ("nei", OUTJ / "nei")):
        M.OUTM = p
        score[n], full["+ " + n] = column(d), ens(p / "t1_27_f%d.npz", p / "t1_32_f%d.npz")
    alone = {n: t1(d, v) for n, v in score.items()}
    for n, x in (*alone.items(), *full.items()):
        show(d, n, x)
    a, b = (B.delta(alone[x], alone[y], level=97.5) for x, y in (("nei", "gốc"), ("srm", "nei")))
    print("P1 đứng riêng nei − gốc, CI 97,5%:", fmt(a), ">>>", "TRÊN 0" if a["TB"]["lo"] > 0 else "CHỨA 0" if a["TB"]["hi"] >= 0 else "DƯỚI 0")
    print("P2 đứng riêng srm − nei, CI 97,5%:", fmt(b), ">>>", "TRÊN 0" if b["TB"]["lo"] > 0 else "CHỨA 0" if b["TB"]["hi"] >= 0 else "DƯỚI 0")
    print("Mô tả, CI 95%:")
    for x, y in (("+ nei", "mt2_de"), ("+ srm", "mt2_de"), ("+ srm", "+ nei")):
        print(f"  {x} − {y}:", fmt(B.delta(full[x], full[y], level=95)))
    ids = sorted({k[1] for k in d.keys})
    at = {(k[0], k[1]): i for i, k in enumerate(d.keys)}
    W = np.random.default_rng(27).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 5000)
    for mode in ("judged", "SR"):
        base = None
        for n, v in score.items():
            u = _mean(auc_by_claim(d, v, mode), at, ids)
            base = u if base is None else base
            ok = ~np.isnan(u)
            w = W[:, ok] / W[:, ok].sum(1, keepdims=True)
            q = np.percentile(w @ (u - base)[ok], [2.5, 97.5])
            print(f"  AUC {mode:<6} {n:<5} {u[ok].mean():.4f} | trừ gốc {(u - base)[ok].mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}] | {ok.sum()} claim")


def report2():
    d = Data()
    B = Boot(d)
    get = lambda p, k: sum(np.load(str(p) % f)[k] for f in range(N_FOLDS))  # noqa: E731
    ens = lambda a, b: t1(d, pct(d, get(a, "ltr") + get(b, "ltr")) + pct(d, get(a, "lr")))  # noqa: E731
    A = {"mt2_de": ens(DE / "t1_main_27_f%d.npz", DE / "t1_main_32_f%d.npz")}
    for n in ("nei", "top", "nei_s127"):
        M.OUTM = OUTJ / n
        show(d, n + " đứng riêng", t1(d, column(d)))
        A[n] = ens(OUTJ / n / "t1_27_f%d.npz", OUTJ / n / "t1_32_f%d.npz")
    for n, x in A.items():
        show(d, "+ " + n, x)
    for q, a, b in (("Q1", "top", "mt2_de"), ("Q2", "nei", "top"), ("Q3", "nei_s127", "mt2_de")):
        x = B.delta(A[a], A[b], level=98.3)
        print(f"{q} ghép {a} − {b}, CI 98,3%:", fmt(x), ">>>", "TRÊN 0" if x["TB"]["lo"] > 0 else "DƯỚI 0" if x["TB"]["hi"] < 0 else "CHỨA 0")


def _mean(u, at, ids):
    x = np.asarray([[u[at[l, c]] for l in ("ar", "de")] for c in ids])
    n = (~np.isnan(x)).sum(1)
    return np.where(n > 0, np.nansum(x, 1) / np.maximum(n, 1), np.nan)


if __name__ == "__main__":
    if sys.argv[1].startswith("report"):
        {"report": report_all, "report2": report2}[sys.argv[1]]()
    else:
        pick(sys.argv[1])
        what, args = sys.argv[2], [int(x) for x in sys.argv[3:]]
        {"check": lambda: M.gpu(0, limit=100), "gpu": M.gpu, "fit": M.fit}[what](*args)
