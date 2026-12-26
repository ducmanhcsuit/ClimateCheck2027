"""Tinh chỉnh lại BGE reranker với bản dịch thứ hai (Claude) thay cho bản NLLB, đo trên pool A. Đăng ký trước: PROGRESS.md, 2026-12-25.
    py -3.14 scripts/rerank_trial/bge_mt2.py check                kiểm tra cascade và tốc độ
    py -3.14 scripts/rerank_trial/bge_mt2.py train <fold>         học 4 layer cuối trên claim ngoài fold
    py -3.14 scripts/rerank_trial/bge_mt2.py score <fold>         chấm top 100 của claim trong fold
    py -3.14 scripts/rerank_trial/bge_mt2.py fit <fold> <seed đầu>
    py -3.14 scripts/rerank_trial/bge_mt2.py report

Siêu tham số giữ đúng như bgeft của pipeline (src/climatecheck/rerank/stages/finetune.py): nhóm 1 + 5, loss softmax, 1 epoch, lr 1e-5,
luân phiên claim gốc và claim tiếng Anh. Chỉ đổi claim tiếng Anh từ NLLB sang bản dịch thứ hai."""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "outputs/ceiling/retrans"))
from common import *  # noqa: E402,F403

sys.stdout.reconfigure(encoding="utf-8")
OUTF = ROOT / "outputs/rerank_trial/bge_mt2"
DE = S / "retrans_de/cache"
SEED = int(os.environ.get("FT_SEED", 27))                         # chỉ đổi khi lặp lại việc tinh chỉnh
NEG_RANKS, GROUP, MAX_POS, LAYERS, LR, LENGTH = (20, 200), 6, 4, 4, 1e-5, 512
SPEC = (("bge0_orig", .35), ("bge0_en", .35), ("minilm_en", .20), ("pool", .10))   # V2_RRF, k = 20


def cascade(d):
    """(G, 280) chỉ số cột theo thứ tự cascade zero-shot (tính trên bản NLLB như pipeline)."""
    total = np.zeros((d.G, POOL_K))
    for name, w in SPEC:
        s = -np.asarray(d.X[:, d.at["pool_rank"]]) if name == "pool" else np.asarray(d.X[:, d.at[name]])
        rank = (-s.reshape(d.G, POOL_K)).argsort(1, kind="stable").argsort(1) + 1
        total += w / (20 + rank)
    return (-total).argsort(1, kind="stable")


def claims(d):
    import polars as pl
    orig = {(a, b): c for a, b, c in pl.read_parquet(S / "bundle/claims.parquet").select("lang", "claim_id", "claim").rows()}
    en = {}
    for p in (S / "retrans/ar_claude.json", S / "retrans_de/de_train_claude.json"):
        en |= {(a, b): c for a, b, c in json.loads(p.read_text(encoding="utf-8"))}
    return [orig[k] for k in d.keys], [en[k] for k in d.keys]


def documents(ids):
    import polars as pl
    t = pl.scan_parquet(ROOT / "outputs/v5_local/00/shared/corpus.parquet").select("abstract_id", "document").filter(pl.col("abstract_id").is_in(np.unique(ids).tolist())).collect()
    return dict(t.rows())


def load(dtype):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    p = next(q.parent for q in (Path.home() / ".cache/huggingface/hub/models--BAAI--bge-reranker-v2-m3/snapshots").glob("*/model.safetensors"))
    torch.set_float32_matmul_precision("high")
    return AutoTokenizer.from_pretrained(p, local_files_only=True), AutoModelForSequenceClassification.from_pretrained(p, dtype=dtype, local_files_only=True).cuda()


def groups_of(d, order, fold):
    """Như bge_steps của pipeline: S/R là positive; tối đa 2 NEI, còn lại lấy từ hạng [20, 200) chưa có nhãn."""
    rng, out = random.Random(SEED * 100 + fold), []
    for g, k in enumerate(d.keys):
        if d.key_fold[g] == fold:
            continue
        labels = d.jud[k]
        pos = [a for a, l in sorted(labels.items()) if l in LABELS[:2]]
        nei = [a for a, l in sorted(labels.items()) if l not in LABELS[:2]]
        free = [a for a in d.docs[g * POOL_K + order[g, NEG_RANKS[0]:NEG_RANKS[1]]].tolist() if a not in labels]
        for p in pos[:MAX_POS]:
            n = min(len(nei), (GROUP - 1) // 2)
            neg = rng.sample(nei, n) + rng.sample(free, min(len(free), GROUP - 1 - n))
            if neg:
                out.append((g, [p] + neg))
    return rng.sample(out, len(out))


def train(fold, limit=0):
    import torch
    torch.manual_seed(SEED * 100 + fold)
    d, t0 = Data(), time.time()
    steps = groups_of(d, cascade(d), fold)
    assert all(d.key_fold[g] != fold for g, _ in steps)
    orig, en = claims(d)
    text = documents(np.asarray([a for _, x in steps for a in x]))
    tok, model = load(torch.float32)
    model.base_model.requires_grad_(False)
    for layer in model.base_model.encoder.layer[-LAYERS:]:
        layer.requires_grad_(True)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    opt, scaler, target = torch.optim.AdamW(params.values(), lr=LR), torch.amp.GradScaler("cuda"), torch.zeros(1, dtype=torch.long, device="cuda")
    model.train()
    losses, t1 = [], time.time()
    for i, (g, group) in enumerate(steps[:limit] if limit else steps):
        claim = (en if i % 2 else orig)[g]
        tokens = tok([claim] * len(group), [text[a] for a in group], padding=True, truncation="only_second", max_length=LENGTH, return_tensors="pt").to("cuda")
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**tokens).logits.float()[:, 0]
        loss = torch.nn.functional.cross_entropy(logits[None], target)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
        if i % 500 == 499:
            print(f"fold {fold} bước {i + 1}/{len(steps)} loss {np.mean(losses[-500:]):.3f} {(i + 1) / (time.time() - t1):.1f} nhóm/s", flush=True)
    if limit:
        print(f"{len(steps)} nhóm mỗi fold; {limit / (time.time() - t1):.1f} nhóm/s; VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB; loss TB {np.mean(losses):.3f}")
        return
    assert np.isfinite(losses).all()
    torch.save({n: p.detach().to("cpu", torch.float16).clone() for n, p in params.items()}, OUTF / f"bge_mt2_fold{fold}.pt")
    print(f"fold {fold}: {len(steps)} nhóm, loss đầu {np.mean(losses[:300]):.3f} cuối {np.mean(losses[-300:]):.3f}, {time.time() - t0:.0f} s")


def score(fold):
    import torch
    d, t0 = Data(), time.time()
    _, en = claims(d)
    rows = np.flatnonzero((d.fold == fold) & ~np.isnan(np.asarray(d.X[:, d.at["bgeft_en"]])))     # đúng các cặp top 100 của cột cũ
    text = documents(d.docs[rows])
    tok, model = load(torch.float16)
    state = torch.load(OUTF / f"bge_mt2_fold{fold}.pt", map_location="cuda")
    assert set(state) <= set(dict(model.named_parameters()))
    model.load_state_dict(state, strict=False)
    model.eval()
    enc = tok([en[d.g[r]] for r in rows], [text[a] for a in d.docs[rows]], truncation="only_second", max_length=LENGTH)["input_ids"]
    n = np.asarray([len(x) for x in enc])
    order, out, i = np.argsort(-n, kind="stable"), np.full(len(rows), np.nan, "float32"), 0
    with torch.inference_mode():
        while i < len(order):
            part = order[i:i + max(1, min(256, 40000 // n[order[i]]))]
            t = tok.pad({"input_ids": [enc[j] for j in part]}, return_tensors="pt").to("cuda")
            out[part] = model(**t).logits.float()[:, 0].cpu().numpy()
            i += len(part)
    assert np.isfinite(out).all()
    np.savez(OUTF / f"score_f{fold}.npz", rows=rows, score=out)
    print(f"fold {fold}: {len(rows)} cặp, {time.time() - t0:.0f} s, tương quan với cột cũ {np.corrcoef(out, np.asarray(d.X[:, d.at['bgeft_en']])[rows])[0, 1]:.3f}")


def full_view(d, new):
    """59 cột theo bản dịch thứ hai, có điểm BGE và NLI (cấu hình cfull); new=True thì 4 cột bgeft_en lấy từ model học lại."""
    from scipy.stats import rankdata
    ar, ft = np.repeat(d.is_ar, POOL_K), d.ft_cols()
    M = d.col(ft)
    M[ar], M[~ar] = np.load(CACHE / "F_claude_full.npy"), np.load(DE / "F_claude_full.npy")
    if new:
        v, at = np.full(len(M), np.nan), ft.index
        for f in range(N_FOLDS):
            z = np.load(OUTF / f"score_f{f}.npz")
            v[z["rows"]] = z["score"]
        assert np.array_equal(np.isnan(v), np.isnan(M[:, at("bgeft_en")])), "tập cặp có điểm phải giữ nguyên"
        V = v.reshape(-1, POOL_K)
        sd = np.nanstd(V, 1, ddof=1, keepdims=True)
        M[:, at("bgeft_en")] = v
        M[:, at("bgeft_en__z")] = ((V - np.nanmean(V, 1, keepdims=True)) / np.where(sd == 0, 1, sd)).ravel()
        M[:, at("bgeft_en__gap")] = (np.nanmax(V, 1, keepdims=True) - V).ravel()
        M[:, at("bgeft_en__rk")] = (rankdata(-V, axis=1, nan_policy="omit") / (~np.isnan(V)).sum(1, keepdims=True)).ravel()
    return M


def fit(f, s0):
    t0, d = time.time(), Data()
    base, ar = d.col(d.ft_cols()), np.repeat(d.is_ar, POOL_K)
    N = base.copy()
    N[ar] = np.load(CACHE / "F_claude_full.npy")
    changed = [i for i in range(N.shape[1]) if not np.array_equal(N[:, i], base[:, i], equal_nan=True)]
    del N
    Q = np.load(CACHE / f"prior_claude_f{f}.npy").copy()
    Q[~ar] = np.load(DE / f"prior_claude_f{f}.npy")[~ar]
    X = np.hstack([base, np.load(CACHE / f"prior_f{f}.npy"), full_view(d, True)[:, changed], Q])
    del base
    held, inner = d.fold == f, d.fold == (f + 1) % N_FOLDS
    ltr, lr, rounds = np.zeros(len(d.y)), np.zeros(len(d.y)), []
    for s in range(s0, s0 + 5):
        m = fit_lgbm(d, X, d.y, ~held & ~inner, inner, s)
        rounds.append(m.best_iteration)
        ltr[held] += pct(d, m.predict(X, num_iteration=m.best_iteration, num_threads=THREADS))[held] / 5
    if s0 == 27:
        m, Z = fit_logreg(X, d.y, ~held)
        lr[held] = m.decision_function(Z)[held]
    np.savez(OUTF / f"t1_{s0}_f{f}.npz", ltr=ltr, lr=lr)
    print("cft", s0, f, X.shape, rounds, round(time.time() - t0), "s")


def report():
    d = Data()
    B = Boot(d)
    get = lambda p, k: sum(np.load(str(p) % f)[k] for f in range(N_FOLDS))  # noqa: E731
    paths = {"mt2_de": (DE / "t1_main_27_f%d.npz", DE / "t1_main_32_f%d.npz"), "cfull": (DE / "t1_cfull_27_f%d.npz", DE / "t1_cfull_32_f%d.npz"),
             "cft": (OUTF / "t1_27_f%d.npz", OUTF / "t1_32_f%d.npz")}
    T = {n: t1(d, pct(d, get(a, "ltr") + get(b, "ltr")) + pct(d, get(a, "lr"))) for n, (a, b) in paths.items()}
    for new in (False, True):                                     # từng scorer đứng riêng, cặp ngoài top 100 xếp cuối
        v = full_view(d, new)[:, d.ft_cols().index("bgeft_en")]
        show(d, "BGE đứng riêng, " + ("học lại" if new else "trọng số cũ"), t1(d, np.nan_to_num(v, nan=-1e9)))
    for n, x in T.items():
        show(d, n, x)
    r = {b: B.delta(T["cft"], T[b]) for b in ("cfull", "mt2_de")}
    for b, x in r.items():
        print(f"Δ cft − {b}, CI 90%:", fmt(x))
        print("          CI 95%:", fmt(B.delta(T["cft"], T[b], level=95)))
    good = lambda x: x["TB"]["lo"] > 0 and min(x["AR"]["delta"], x["DE"]["delta"]) >= -0.003  # noqa: E731
    print(">>> (1) học lại BGE có ích:", "ĐẠT" if good(r["cfull"]) else "KHÔNG ĐẠT")
    print(">>> (2) hơn mt2_de, đáng đo trên E4:", "ĐẠT" if good(r["cfull"]) and good(r["mt2_de"]) else "KHÔNG ĐẠT")


def check():
    d = Data()
    order = cascade(d)
    top = np.zeros((d.G, POOL_K), bool)
    np.put_along_axis(top, order[:, :100], True, 1)
    stored = ~np.isnan(np.asarray(d.X[:, d.at["bgeft_en"]])).reshape(d.G, POOL_K)
    print("top 100 của cascade dựng lại trùng tập đã chấm trên Kaggle:", round(float((top & stored).sum() / stored.sum()), 5))
    train(0, limit=60)


if __name__ == "__main__":
    OUTF.mkdir(parents=True, exist_ok=True)
    what, args = sys.argv[1], [int(x) for x in sys.argv[2:]]
    {"check": check, "train": train, "score": score, "fit": fit, "report": report}[what](*args)
