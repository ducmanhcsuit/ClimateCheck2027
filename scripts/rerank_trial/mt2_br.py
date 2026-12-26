"""Sàng lọc mt2_br trên pool A: điểm SPLADE, ColBERTv2, jina của bản dịch AR thứ hai. Đăng ký trước: PROGRESS.md, 2026-12-25.
    py -3.14 scripts/rerank_trial/mt2_br.py encode <splade|colbert|jina> [--check N]
    py -3.14 scripts/rerank_trial/mt2_br.py fit <base|new> <fold> <seed đầu>      5 seed LightGBM + logreg
    py -3.14 scripts/rerank_trial/mt2_br.py report

Mỗi nhánh chấm đúng 280 ứng viên của pool A với hai bản dịch: "old" (NLLB) và "new" (AR: Claude; DE: lặp lại NLLB)."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "outputs/ceiling/retrans"))
sys.path.insert(0, str(ROOT / "src"))
from common import *  # noqa: E402,F403

sys.stdout.reconfigure(encoding="utf-8")
OUTB = ROOT / "outputs/rerank_trial/mt2_br"
DE = ROOT / "outputs/ceiling/retrans_de/cache"
HUB = Path.home() / ".cache/huggingface/hub"
BRANCHES, BATCH = ("splade", "colbert", "jina"), 64


def queries(d):
    """[(ngôn ngữ, claim) theo dòng 0..G-1] → (văn bản old, văn bản new)."""
    import polars as pl
    old = {(a, b): c for a, b, c in pl.read_parquet(S / "bundle/claims.parquet").select("lang", "claim_id", "claim_en").rows()}
    ar = {(a, b): c for a, b, c in json.loads((S / "retrans/ar_claude.json").read_text(encoding="utf-8"))}
    return [old[k] for k in d.keys], [ar[k] if k[0] == "ar" else old[k] for k in d.keys]


def documents(ids):
    import polars as pl
    t = pl.scan_parquet(ROOT / "outputs/v5_local/00/shared/corpus.parquet").select("abstract_id", "document").filter(pl.col("abstract_id").is_in(ids.tolist())).collect()
    text = dict(t.rows())
    return [text[a] for a in ids.tolist()]


def pair_batches(d, texts, inverse):
    """Lô abstract (dài trước), kèm các dòng của bảng cặp trỏ tới từng abstract."""
    order = np.argsort(-np.asarray([len(t) for t in texts]), kind="stable")
    by_doc = np.argsort(inverse, kind="stable")
    start = np.searchsorted(inverse[by_doc], np.arange(len(texts) + 1))
    for i in range(0, len(order), BATCH):
        part = order[i:i + BATCH]
        rows = [by_doc[start[a]:start[a + 1]] for a in part]
        yield part, np.concatenate(rows), np.repeat(np.arange(len(part)), [len(r) for r in rows])


def encode(branch, check):
    import torch
    d, t0 = Data(), time.time()
    ids, inverse = np.unique(d.docs, return_inverse=True)
    out = np.full((2, len(d.docs)), np.nan, "float32")
    path = OUTB / f"{branch}.npz"
    if branch == "jina":
        block = 4096
        V = {n: np.load(ROOT / f"outputs/dense_trial/jina5s/{n}.npy", mmap_mode="r") for n in range(0, 97 * block, block)}
        corpus = __import__("polars").read_parquet(ROOT / "outputs/v5_local/00/shared/corpus.parquet", columns=["abstract_id"])["abstract_id"].to_numpy()
        at = np.argsort(corpus)
        row = at[np.searchsorted(corpus[at], ids)]
        assert (corpus[row] == ids).all() and sum(len(v) for v in V.values()) == len(corpus)
        D = np.stack([V[r // block * block][r % block] for r in row]).astype("float32")
        langs = [np.flatnonzero(d.is_ar), np.flatnonzero(~d.is_ar)]
        for v, name in enumerate(("nllb", "claude")):
            Q = np.zeros((d.G, D.shape[1]), "float32")
            Q[langs[0]], Q[langs[1]] = np.load(CACHE / f"q_jina_{name}.npy"), np.load(DE / "q_jina_nllb.npy")
            for lo in range(0, len(d.docs), POOL_K * 100):
                s = slice(lo, lo + POOL_K * 100)
                out[v, s] = np.einsum("ij,ij->i", Q[d.g[s]], D[inverse[s]])
    else:
        texts = documents(ids)
        old, new = queries(d)
        asked = old + [new[i] for i in np.flatnonzero(d.is_ar)]    # AR new nằm sau G câu old
        at_new = np.arange(d.G)
        at_new[d.is_ar] = d.G + np.arange(int(d.is_ar.sum()))
        with torch.inference_mode():
            if branch == "splade":
                from transformers import AutoModelForMaskedLM, AutoTokenizer
                p = next(q.parent for q in (HUB / "models--prithivida--Splade_PP_en_v2/snapshots").glob("*/pytorch_model.bin"))
                tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
                model = AutoModelForMaskedLM.from_pretrained(p, dtype=torch.float16, local_files_only=True).cuda().eval()

                def vectors(x):                                   # như retrieval/sparse.py: 320 token, giữ 200 từ nặng nhất
                    t = tok(x, padding=True, truncation=True, max_length=320, return_tensors="pt").to("cuda")
                    w = torch.log1p(torch.relu(model(**t).logits.masked_fill(t["attention_mask"].unsqueeze(-1) == 0, 0).amax(1).float()))
                    v, i = w.topk(200, dim=1)
                    return torch.zeros_like(w).scatter_(1, i, v)
                Q = torch.cat([vectors(asked[i:i + 64]) for i in range(0, len(asked), 64)])
                score = lambda q, t, own: (Q[q] * t[own]).sum(1)  # noqa: E731
                embed = vectors
            else:
                from types import SimpleNamespace

                from climatecheck.common.settings import load_settings
                from climatecheck.retrieval import colbert as cb
                os.environ["CC27_CONFIG"], os.environ["HF_HUB_OFFLINE"] = str(S / "retrans/cfg.json"), "1"
                cfg = load_settings(**cb.DEFAULTS)
                m = cb.ColBERT(cfg if hasattr(cfg, "QUERY_LENGTH") else SimpleNamespace(**cb.DEFAULTS), "cuda")
                Q = m.queries(asked)
                embed = m.documents

                def score(q, t, own):
                    D, valid = t
                    sims = torch.einsum("pqd,pad->pqa", Q[q], D[own]).masked_fill(~valid[own].unsqueeze(1), -1.0)
                    return sims.amax(2).sum(1, dtype=torch.float32)
            t1 = time.time()
            for n, (part, rows, own) in enumerate(pair_batches(d, texts, inverse)):
                if check and n >= check:
                    break
                t = embed([texts[a] for a in part])
                for lo in range(0, len(rows), 1024):
                    r, o = rows[lo:lo + 1024], torch.from_numpy(own[lo:lo + 1024]).cuda()
                    for v, look in enumerate((np.arange(d.G), at_new)):
                        out[v, r] = score(torch.from_numpy(look[d.g[r]]).cuda(), t, o).float().cpu().numpy()
                if n % 200 == 0:
                    print(f"{branch} {(n + 1) * BATCH}/{len(texts)} abstract, {(n + 1) * BATCH / (time.time() - t1):.0f}/s", flush=True)
    de = np.repeat(~d.is_ar, POOL_K)
    assert np.array_equal(out[0, de], out[1, de], equal_nan=True)
    if check:
        return
    assert np.isfinite(out).all()
    auc = [np.mean([(out[v, d.g == g][d.y[d.g == g] == 2].mean() > np.median(out[v, d.g == g])) for g in np.flatnonzero(d.is_ar & (d.R > 0)) if (d.y[d.g == g] == 2).any()]) for v in (0, 1)]
    print(f"{branch}: tỷ lệ claim AR có điểm TB của S/R trên trung vị pool, old {auc[0]:.3f}, new {auc[1]:.3f} (kiểm tra kỹ thuật)")
    np.savez(path, old=out[0], new=out[1])
    print("xong", round(time.time() - t0), "s")


def features(d, view):
    """Mỗi nhánh 3 cột: điểm, hạng phần trăm trong pool, khoảng cách tới điểm cao nhất."""
    cols = []
    for b in BRANCHES:
        s = np.load(OUTB / f"{b}.npz")[view].astype("float64").reshape(d.G, POOL_K)
        cols += [s.ravel(), pct(d, s.ravel()), (s.max(1, keepdims=True) - s).ravel()]
    return np.column_stack(cols).astype("float32")


def fit(mode, f, s0):
    t0, d = time.time(), Data()
    base = d.col(d.ft_cols())
    ar = np.repeat(d.is_ar, POOL_K)
    N = base.copy()
    N[ar] = np.load(CACHE / "F_claude_cheap.npy")                 # đúng cấu hình mt2 trên pool A
    changed = [i for i in range(N.shape[1]) if not np.array_equal(N[:, i], base[:, i], equal_nan=True)]
    parts = [base, np.load(CACHE / f"prior_f{f}.npy"), N[:, changed], np.load(CACHE / f"prior_claude_f{f}.npy"), features(d, "old")]
    if mode == "new":
        parts.append(features(d, "new"))
    X = np.hstack(parts)
    del base, N, parts
    held, inner = d.fold == f, d.fold == (f + 1) % N_FOLDS
    ltr, lr, rounds = np.zeros(len(d.y)), np.zeros(len(d.y)), []
    for s in range(s0, s0 + 5):
        m = fit_lgbm(d, X, d.y, ~held & ~inner, inner, s)
        rounds.append(m.best_iteration)
        ltr[held] += pct(d, m.predict(X, num_iteration=m.best_iteration, num_threads=THREADS))[held] / 5
    if s0 == 27:                                                  # logreg không phụ thuộc seed
        m, Z = fit_logreg(X, d.y, ~held)
        lr[held] = m.decision_function(Z)[held]
    np.savez(OUTB / f"t1_{mode}_{s0}_f{f}.npz", ltr=ltr, lr=lr)
    print(mode, s0, f, X.shape, rounds, round(time.time() - t0), "s")


def report():
    d = Data()
    B = Boot(d)
    get = lambda p, k: sum(np.load(str(p) % f)[k] for f in range(N_FOLDS))  # noqa: E731
    ens = lambda a, b, lr: t1(d, pct(d, a + b) + pct(d, lr))  # noqa: E731
    T = {"mt2": ens(get(CACHE / "t1_claude_addcheap_f%d.npz", "ltr"), get(CACHE / "t1_s2_addcheap_f%d.npz", "ltr"), get(CACHE / "t1_claude_addcheap_f%d.npz", "lr"))}
    for n in ("base", "new"):
        T[n] = ens(get(OUTB / f"t1_{n}_27_f%d.npz", "ltr"), get(OUTB / f"t1_{n}_32_f%d.npz", "ltr"), get(OUTB / f"t1_{n}_27_f%d.npz", "lr"))
    for n, x in T.items():
        show(d, n, x)
    main = B.delta(T["new"], T["base"])
    print("Δ new − base (CHÍNH), CI 90%:", fmt(main))
    print("Δ new − base, CI 95%:        ", fmt(B.delta(T["new"], T["base"], level=95)))
    print("Δ base − mt2 (tham khảo), CI 90%:", fmt(B.delta(T["base"], T["mt2"])))
    print("Δ new − mt2 (tham khảo), CI 90%: ", fmt(B.delta(T["new"], T["mt2"])))
    print(">>> QUY TẮC SÀNG LỌC:", "ĐẠT" if main["AR"]["lo"] > 0 and main["DE"]["delta"] >= -0.003 else "KHÔNG ĐẠT")


if __name__ == "__main__":
    OUTB.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1]
    if what == "encode":
        encode(sys.argv[2], int(sys.argv[4]) if "--check" in sys.argv else 0)
    elif what == "fit":
        fit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        report()
