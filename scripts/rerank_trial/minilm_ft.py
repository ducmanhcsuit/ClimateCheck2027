"""Tinh chỉnh MiniLM trên bản dịch thứ hai, chấm OOF 280 ứng viên của pool A. Đăng ký trước: PROGRESS.md, 2026-12-25.
    py -3.14 scripts/rerank_trial/minilm_ft.py check | gpu <fold> | fit <fold> <seed đầu> | report
Nhóm, negative, lr, số epoch như bge_mt2.py (tức như bgeft); khác: học mọi layer và chỉ dùng claim tiếng Anh, vì MiniLM là model tiếng Anh nhỏ."""
from bge_mt2 import *  # noqa: F403

OUTM = ROOT / ("outputs/rerank_trial/minilm_ft" + ("" if SEED == 27 else f"_s{SEED}") + ("_nllb" if os.environ.get("FT_VIEW") == "nllb" else ""))   # FT_SEED: lặp lại với seed khác


NLLB = OUTM.name.endswith("_nllb")                                # FT_VIEW=nllb: đối chứng, học và chấm trên bản dịch NLLB


def english(d):
    if not NLLB:
        return claims(d)[1]
    import polars as pl
    en = {(a, b): c for a, b, c in pl.read_parquet(S / "bundle/claims.parquet").select("lang", "claim_id", "claim_en").rows()}
    return [en[k] for k in d.keys]


def original(d):
    """Điểm MiniLM gốc trên cùng bản dịch."""
    ar, at = np.repeat(d.is_ar, POOL_K), d.ft_cols().index("minilm_en")
    if NLLB:
        return np.asarray(d.X[:, d.at["minilm_en"]], "float64")
    v = np.empty(len(ar))
    v[ar], v[~ar] = np.load(CACHE / "F_claude_cheap.npy")[:, at], np.load(DE / "F_claude_cheap.npy")[:, at]
    return v


def load_mini(dtype):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    p = next(q.parent for q in (Path.home() / ".cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L12-v2/snapshots").glob("*/pytorch_model.bin"))
    torch.set_float32_matmul_precision("high")
    return AutoTokenizer.from_pretrained(p, local_files_only=True), AutoModelForSequenceClassification.from_pretrained(p, dtype=dtype, local_files_only=True).cuda()


def gpu(fold, limit=0):
    import torch
    torch.manual_seed(SEED * 100 + fold)
    d, t0 = Data(), time.time()
    steps = groups_of(d, cascade(d), fold)
    assert all(d.key_fold[g] != fold for g, _ in steps)
    en = english(d)
    rows = np.flatnonzero(d.fold == fold)
    text = documents(np.concatenate([d.docs[rows], np.asarray([a for _, x in steps for a in x])]))
    tok, model = load_mini(torch.float32)
    enc_all = lambda c, x: tok(c, x, truncation="only_second", max_length=LENGTH)  # noqa: E731

    def predict(r):
        e = enc_all([en[d.g[i]] for i in r], [text[a] for a in d.docs[r]])
        n = np.asarray([len(x) for x in e["input_ids"]])
        order, out, i = np.argsort(-n, kind="stable"), np.full(len(r), np.nan, "float32"), 0
        model.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            while i < len(order):
                part = order[i:i + max(1, min(256, 65536 // n[order[i]]))]
                t = tok.pad({k: [e[k][j] for j in part] for k in e}, return_tensors="pt").to("cuda")
                out[part] = model(**t).logits.float()[:, 0].cpu().numpy()
                i += len(part)
        assert np.isfinite(out).all()
        return out
    if limit:                                                     # trọng số gốc phải khớp cột MiniLM đã có của bản dịch thứ hai
        r, have = rows[::len(rows) // 1500], original(d)
        print("điểm trọng số gốc lệch tối đa so với cột đã có:", round(float(np.abs(predict(r) - have[r]).max()), 4))
    params = [p for p in model.parameters() if p.requires_grad]
    opt, scaler, target = torch.optim.AdamW(params, lr=LR), torch.amp.GradScaler("cuda"), torch.zeros(1, dtype=torch.long, device="cuda")
    model.train()
    losses, t1_ = [], time.time()
    for i, (g, group) in enumerate(steps[:limit] if limit else steps):
        t = tok([en[g]] * len(group), [text[a] for a in group], padding=True, truncation="only_second", max_length=LENGTH, return_tensors="pt").to("cuda")
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**t).logits.float()[:, 0]
        loss = torch.nn.functional.cross_entropy(logits[None], target)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
    if limit:
        print(f"{len(steps)} nhóm; {limit / (time.time() - t1_):.1f} nhóm/s; loss TB {np.mean(losses):.3f}")
        return
    assert np.isfinite(losses).all()
    np.savez(OUTM / f"score_f{fold}.npz", rows=rows, score=predict(rows))
    print(f"fold {fold}: {len(steps)} nhóm, loss đầu {np.mean(losses[:300]):.3f} cuối {np.mean(losses[-300:]):.3f}, {len(rows)} cặp, {time.time() - t0:.0f} s")


def column(d):
    v = np.full(len(d.docs), np.nan)
    for f in range(N_FOLDS):
        z = np.load(OUTM / f"score_f{f}.npz")
        v[z["rows"]] = z["score"]
    assert np.isfinite(v).all()
    return v


def fit(f, s0):
    t0, d = time.time(), Data()
    base, ar = d.col(d.ft_cols()), np.repeat(d.is_ar, POOL_K)
    M, Q = base.copy(), np.load(CACHE / f"prior_claude_f{f}.npy").copy()
    M[ar] = np.load(CACHE / "F_claude_cheap.npy")
    changed = [i for i in range(M.shape[1]) if not np.array_equal(M[:, i], base[:, i], equal_nan=True)]
    M[~ar], Q[~ar] = np.load(DE / "F_claude_cheap.npy"), np.load(DE / f"prior_claude_f{f}.npy")[~ar]
    V = column(d).reshape(d.G, POOL_K)
    sd = V.std(1, ddof=1, keepdims=True)
    new = np.stack([V.ravel(), ((V - V.mean(1, keepdims=True)) / sd).ravel(), (V.max(1, keepdims=True) - V).ravel(), 1 - pct(d, V.ravel())], 1).astype("float32")
    X = np.hstack([base, np.load(CACHE / f"prior_f{f}.npy"), M[:, changed], Q, new])
    del base, M
    held, inner = d.fold == f, d.fold == (f + 1) % N_FOLDS
    ltr, lr, rounds = np.zeros(len(d.y)), np.zeros(len(d.y)), []
    for s in range(s0, s0 + 5):
        m = fit_lgbm(d, X, d.y, ~held & ~inner, inner, s)
        rounds.append(m.best_iteration)
        ltr[held] += pct(d, m.predict(X, num_iteration=m.best_iteration, num_threads=THREADS))[held] / 5
    if s0 == 27:
        m, Z = fit_logreg(X, d.y, ~held)
        lr[held] = m.decision_function(Z)[held]
    np.savez(OUTM / f"t1_{s0}_f{f}.npz", ltr=ltr, lr=lr)
    print("mlft", s0, f, X.shape, rounds, round(time.time() - t0), "s")


def report():
    d = Data()
    B = Boot(d)
    get = lambda p, k: sum(np.load(str(p) % f)[k] for f in range(N_FOLDS))  # noqa: E731
    A = {"MiniLM gốc đứng riêng": t1(d, original(d)), "MiniLM tinh chỉnh đứng riêng": t1(d, column(d))}
    for n, (a, b) in {"mt2_de": (DE / "t1_main_27_f%d.npz", DE / "t1_main_32_f%d.npz"), "mlft": (OUTM / "t1_27_f%d.npz", OUTM / "t1_32_f%d.npz")}.items():
        A[n] = t1(d, pct(d, get(a, "ltr") + get(b, "ltr")) + pct(d, get(a, "lr")))
    for n, x in A.items():
        show(d, n, x)
    print("Δ đứng riêng, CI 90%:", fmt(B.delta(A["MiniLM tinh chỉnh đứng riêng"], A["MiniLM gốc đứng riêng"])))
    x = B.delta(A["mlft"], A["mt2_de"])
    print("Δ mlft − mt2_de (CHÍNH), CI 90%:", fmt(x))
    print("                         CI 95%:", fmt(B.delta(A["mlft"], A["mt2_de"], level=95)))
    print(">>> QUY TẮC:", "ĐẠT" if x["TB"]["lo"] > 0 and min(x["AR"]["delta"], x["DE"]["delta"]) >= -0.003 else "KHÔNG ĐẠT")


if __name__ == "__main__":
    OUTM.mkdir(parents=True, exist_ok=True)
    what, args = sys.argv[1], [int(x) for x in sys.argv[2:]]
    {"check": lambda: gpu(0, limit=100), "gpu": gpu, "fit": fit, "report": report}[what](*args)
