"""Tinh chỉnh gte-reranker-modernbert-base theo đúng công thức của minilm_ft.py, đo thêm trên mlft. Đăng ký trước: PROGRESS.md, 2026-12-25.
    py -3.14 scripts/rerank_trial/mbert_ft.py check | gpu <fold> | fit <fold> <seed đầu> | report"""
import minilm_ft as m
from minilm_ft import *  # noqa: F403

MLFT = ROOT / "outputs/rerank_trial/minilm_ft"                     # mlft seed 27, bản dịch Claude: mốc
m.OUTM = OUTB = ROOT / ("outputs/rerank_trial/mbert_ft" + ("" if SEED == 27 else f"_s{SEED}"))
assert not m.NLLB
REVISION = "f7481e6055501a30fb19d090657df9ec1f79ab2c"


def load_mbert(dtype):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    p = Path.home() / ".cache/huggingface/hub/models--Alibaba-NLP--gte-reranker-modernbert-base/snapshots" / REVISION
    torch.set_float32_matmul_precision("high")
    model, info = AutoModelForSequenceClassification.from_pretrained(p, dtype=dtype, local_files_only=True, output_loading_info=True)
    assert not info["missing_keys"], info["missing_keys"]
    return AutoTokenizer.from_pretrained(p, local_files_only=True), model.cuda()


m.load_mini = load_mbert


def check():
    """Ví dụ trên trang mô hình phải ra đúng điểm công bố; tốc độ và bộ nhớ khi chấm và khi học."""
    import torch
    tok, model = load_mbert(torch.float32)
    q = ["what is the capital of China?", "how to implement quick sort in python?", "how to implement quick sort in python?"]
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        t = tok(q, ["Beijing", "Introduction of quick sort", "The weather is nice today"], padding=True, return_tensors="pt").to("cuda")
        print("điểm ví dụ (trang mô hình: 2.1387 2.4609 -1.6729):", model(**t).logits.float()[:, 0].tolist())
        ids = torch.randint(1000, 40000, (64, 400), device="cuda")
        model(input_ids=ids, attention_mask=torch.ones_like(ids))
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            model(input_ids=ids, attention_mask=torch.ones_like(ids))
        torch.cuda.synchronize()
        print(f"chấm: {320 / (time.time() - t0):.0f} cặp/s ở 400 token")
    print(f"bộ nhớ GPU cao nhất khi chấm {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    model.train()
    opt, t0 = torch.optim.AdamW(model.parameters(), lr=0.0), time.time()
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        ids = torch.randint(1000, 40000, (6, 512), device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float().sum()
        loss.backward()
        opt.step()
    print(f"học: {10 / (time.time() - t0):.1f} nhóm/s; bộ nhớ GPU cao nhất {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def four(d, v):
    V = v.reshape(d.G, POOL_K)
    sd = V.std(1, ddof=1, keepdims=True)
    return np.stack([V.ravel(), ((V - V.mean(1, keepdims=True)) / sd).ravel(), (V.max(1, keepdims=True) - V).ravel(), 1 - pct(d, V.ravel())], 1).astype("float32")


def saved(d, folder):
    v = np.full(len(d.docs), np.nan)
    for f in range(N_FOLDS):
        z = np.load(folder / f"score_f{f}.npz")
        v[z["rows"]] = z["score"]
    assert np.isfinite(v).all()
    return v


def fit(f, s0, use_new=True):
    """Bảng feature của mlft (minilm_ft.fit), thêm 4 cột mới ở cuối. use_new=False: phải ra lại đúng mlft đã lưu."""
    t0, d = time.time(), Data()
    base, ar = d.col(d.ft_cols()), np.repeat(d.is_ar, POOL_K)
    M, Q = base.copy(), np.load(CACHE / f"prior_claude_f{f}.npy").copy()
    M[ar] = np.load(CACHE / "F_claude_cheap.npy")
    changed = [i for i in range(M.shape[1]) if not np.array_equal(M[:, i], base[:, i], equal_nan=True)]
    M[~ar], Q[~ar] = np.load(DE / "F_claude_cheap.npy"), np.load(DE / f"prior_claude_f{f}.npy")[~ar]
    X = np.hstack([base, np.load(CACHE / f"prior_f{f}.npy"), M[:, changed], Q, four(d, saved(d, MLFT))] + ([four(d, saved(d, OUTB))] if use_new else []))
    del base, M
    held, inner = d.fold == f, d.fold == (f + 1) % N_FOLDS
    ltr, lr, rounds = np.zeros(len(d.y)), np.zeros(len(d.y)), []
    for s in range(s0, s0 + 5):
        b = fit_lgbm(d, X, d.y, ~held & ~inner, inner, s)
        rounds.append(b.best_iteration)
        ltr[held] += pct(d, b.predict(X, num_iteration=b.best_iteration, num_threads=THREADS))[held] / 5
    if s0 == 27:
        b, Z = fit_logreg(X, d.y, ~held)
        lr[held] = b.decision_function(Z)[held]
    if not use_new:
        z = np.load(MLFT / f"t1_{s0}_f{f}.npz")
        print("ra lại mlft, lệch tối đa:", float(np.abs(z["ltr"] - ltr).max()), float(np.abs(z["lr"] - lr).max()))
        return
    np.savez(OUTB / f"t1_{s0}_f{f}.npz", ltr=ltr, lr=lr)
    print("mbft", s0, f, X.shape, rounds, round(time.time() - t0), "s")


def report():
    d = Data()
    B = Boot(d)
    total = lambda folder: pct(d, sum(np.load(folder / f"t1_{s}_f{f}.npz")["ltr"] for s in (27, 32) for f in range(N_FOLDS))) + pct(d, sum(np.load(folder / f"t1_27_f{f}.npz")["lr"] for f in range(N_FOLDS)))  # noqa: E731
    A = {"MiniLM tinh chỉnh đứng riêng": t1(d, saved(d, MLFT)), "ModernBERT tinh chỉnh đứng riêng": t1(d, saved(d, OUTB)), "mlft": t1(d, total(MLFT)), "mbft": t1(d, total(OUTB))}
    for n, x in A.items():
        show(d, n, x)
    print("Δ đứng riêng, CI 95%:", fmt(B.delta(A["ModernBERT tinh chỉnh đứng riêng"], A["MiniLM tinh chỉnh đứng riêng"], level=95)))
    x = B.delta(A["mbft"], A["mlft"])
    print("Δ mbft − mlft (CHÍNH), CI 90%:", fmt(x))
    print("                       CI 95%:", fmt(B.delta(A["mbft"], A["mlft"], level=95)))
    print(">>> QUY TẮC:", "ĐẠT" if x["TB"]["lo"] > 0 and min(x["AR"]["delta"], x["DE"]["delta"]) >= -0.003 else "KHÔNG ĐẠT")


if __name__ == "__main__":
    OUTB.mkdir(parents=True, exist_ok=True)
    what, args = sys.argv[1], [int(x) for x in sys.argv[2:]]
    {"check": check, "gpu": m.gpu, "fit": fit, "same": lambda f, s: fit(f, s, False), "report": report}[what](*args)
