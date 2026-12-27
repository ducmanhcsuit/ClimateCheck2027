"""Chấm lại cặp AR của pool A bằng một bản dịch. python r3_score.py <view> <minilm|bge|nli> [--check N]"""
from rlib import *
import torch, re, glob; torch.set_float32_matmul_precision("high")
from common import CACHE, POOL_K
from climatecheck.retrieval.lexical import terms
HUB = str(Path.home() / ".cache/huggingface/hub") + "/"; FT = str(ROOT / "outputs/results (1)/cc27-cache/finetune")
view, what = sys.argv[1:3]; ck = int(sys.argv[4]) if "--check" in sys.argv else 0; t0 = time.time()
cols = json.load(open(CACHE / "cols.json")); X = np.load(CACHE / "X.npy", mmap_mode="r"); z = np.load(CACHE / "meta.npz"); K = pl.read_parquet(CACHE / "keys.parquet")
gs = np.flatnonzero((K["lang"] == "ar").to_numpy()); fold = K["fold"].to_numpy(); cid = K["claim_id"].to_list(); old = lambda c: np.asarray(X[:, cols.index(c)])
if ck: gs = gs[np.linspace(0, len(gs) - 1, ck).astype(int)]
E = dict(pl.read_parquet(ROOT / "outputs/ceiling/bundle/claims.parquet").filter(pl.col("lang") == "ar").select("claim_id", "claim_en").rows()) if view == "nllb" else {c: t for _, c, t in json.load(open(H / {"claude": "ar_claude.json", "qwen06": "cache/qwen06_ar.json"}[view], encoding="utf-8"))}
rows = (gs[:, None] * POOL_K + np.arange(POOL_K)).ravel(); g = rows // POOL_K
if what == "nli": rows = rows[~np.isnan(old("nli0_full_S")[rows])]
if what == "bge":
    keep = ~np.isnan(old("bgeft_en")[rows])                       # top 100 cascade cũ
    if not ck:
        m = np.load(CACHE / f"s_{view}_minilm.npz"); s = np.full(len(X), -1e9); s[m["rows"]] = m["minilm"]; s = s[rows].reshape(-1, POOL_K)
        keep |= ((-s).argsort(1).argsort(1) < 60).ravel()          # và top 60 theo MiniLM mới
        full = np.random.default_rng(27).choice(gs, 15, replace=False); keep |= np.isin(g, full); np.save(CACHE / "bge_full_claims.npy", full)
    rows = rows[keep]
g = rows // POOL_K; dd = z["abstract_id"][rows]
D = {a: (t, d) for a, t, d in pl.scan_parquet(ROOT / "outputs/v5_local/00/shared/corpus.parquet").select("abstract_id", "title", "document").filter(pl.col("abstract_id").is_in(np.unique(dd).tolist())).collect().rows()}
out = {}; print(what, len(rows), "cặp", round(time.time() - t0), "s", flush=True)
from transformers import AutoTokenizer, AutoModelForSequenceClassification as M
def load(repo, dtype):
    p = [q for q in glob.glob(f"{HUB}models--{repo}/snapshots/*") if glob.glob(q + "/*.safetensors") + glob.glob(q + "/pytorch_model.bin")][0]
    return AutoTokenizer.from_pretrained(p, local_files_only=True), M.from_pretrained(p, dtype=dtype, local_files_only=True).cuda().eval()
def run(tok, m, A, B, trunc, budget, layers=None, tail=0, tuned=None, prob=None):
    """Điểm gốc và (nếu có) điểm mô hình tinh chỉnh: dùng chung các lớp dưới, chỉ chạy lại `tail` lớp cuối."""
    import copy
    e = tok(A, B, truncation=trunc, max_length=512); enc = [np.asarray(x, "int64") for x in e["input_ids"]]; tt = [np.asarray(x, "int64") for x in e["token_type_ids"]] if "token_type_ids" in e else None; del e; n = np.array([len(x) for x in enc]); od = np.argsort(-n, kind="stable"); s = 0; r0 = r1 = None; cap = {}
    if tuned: h = layers[-tail].register_forward_pre_hook(lambda mod, a, k: cap.update(a=a, k=k), with_kwargs=True); h2 = head_in(m).register_forward_pre_hook(lambda mod, a: cap.update(seq=a[0]))
    while s < len(od):
        p = od[s:s + max(1, min(256, budget // n[od[s]]))]; w = int(n[p[0]]); I = np.full((len(p), w), tok.pad_token_id, "int64"); A_ = np.zeros((len(p), w), "int64"); T_ = np.zeros((len(p), w), "int64")
        for j, i in enumerate(p):
            I[j, :n[i]] = enc[i]; A_[j, :n[i]] = 1
            if tt is not None: T_[j, :n[i]] = tt[i]
        b = {"input_ids": torch.from_numpy(I).cuda(), "attention_mask": torch.from_numpy(A_).cuda()}
        if tt is not None: b["token_type_ids"] = torch.from_numpy(T_).cuda()
        y = m(**b).logits.float()
        if r0 is None: r0 = np.zeros((len(od), y.shape[1]), "float32"); r1 = r0.copy()
        r0[p] = y.cpu().numpy()
        if tuned:
            x, rest = (cap["a"][0], cap["a"][1:]) if cap["a"] else (cap["k"].pop("hidden_states"), ())
            for l in tuned[0]:
                x = l(x, *rest, **cap["k"]); x = x[0] if isinstance(x, tuple) else x
            r1[p] = tuned[1](x).float().cpu().numpy()
        s += len(p)
    if tuned: h.remove(); h2.remove()
    assert np.isfinite(r0).all() and np.isfinite(r1).all(); return r0, r1
head_in = lambda m: m.classifier if what == "bge" else m.pooler
def tuned_of(m, layers, tail, f, dtype):
    import copy
    st = torch.load(glob.glob(f"{FT}/{'bgeft' if what == 'bge' else 'nliFT'}-*-fold{f}.pt")[0], map_location="cuda"); c = copy.deepcopy(m)
    miss = set(st) - set(dict(c.named_parameters())); assert not miss, list(miss)[:3]
    c.load_state_dict({k: v.to(dtype) for k, v in st.items()}, strict=False); L2 = list(c.base_model.encoder.layer)[-tail:]
    hd = c.classifier if what == "bge" else (lambda x: c.classifier(c.dropout(c.pooler(x)))); return L2, hd
with torch.inference_mode():
    if what == "minilm":
        tok, m = load("cross-encoder--ms-marco-MiniLM-L12-v2", torch.float16); v = np.zeros(len(rows), "float32"); t1 = time.time()
        for lo in range(0, len(rows), 11200):
            i = np.arange(lo, min(lo + 11200, len(rows))); v[i] = run(tok, m, [E[cid[a]] for a in g[i]], [D[x][1] for x in dd[i]], "only_second", 65536)[0][:, 0]; print(i[-1] + 1, f"{(i[-1] + 1) / (time.time() - t1):.0f} cặp/s", flush=True)
        out["minilm"] = v
    else:
        dt = torch.float16 if what == "bge" else torch.float32; tok, m = load("BAAI--bge-reranker-v2-m3" if what == "bge" else "MoritzLaurer--DeBERTa-v3-base-mnli-fever-anli", dt); layers = list(m.base_model.encoder.layer); tail = 4 if what == "bge" else 2
        part = CACHE / f"part_{view}_{what}.npz"; nc = 2 if what == "bge" else 12; S = np.full((len(rows), nc), np.nan, "float32"); done = set()
        if part.exists() and not ck: q = np.load(part); S, done = q["S"], set(q["done"].tolist())
        def evid(c, a):
            t, d = D[a]; ab = d[len(t) + 2:] if t else d; se = re.split(r"(?<=[.!?])\s+", ab)
            if len(se) <= 3: return d
            w = set(terms(c)); o = [len(w & set(terms(x))) / max(1, len(terms(x))) ** .5 for x in se]
            if max(o) == 0: return d
            b = max(range(len(se)), key=lambda i: o[i]); return " ".join(([t] if t else []) + se[max(0, b - 1):b + 2])
        ln = 0; t1 = time.time()
        for f in range(5):
            T = tuned_of(m, layers, tail, f, dt); mine = gs[fold[gs] == f]
            for ci_, ch in enumerate(np.array_split(mine, max(1, len(mine) // 26))):
                if f * 100 + ci_ in done or not len(ch): continue
                i = np.flatnonzero(np.isin(g, ch)); C = [E[cid[a]] for a in g[i]]
                if what == "bge": a, b = run(tok, m, C, [D[x][1] for x in dd[i]], "only_second", 40000, layers, tail, T); S[i] = np.hstack([a, b])
                else:
                    lab = {v.lower(): int(k) for k, v in m.config.id2label.items()}; o = [lab["entailment"], lab["contradiction"], lab["neutral"]]; pr = lambda y: torch.tensor(y[:, o]).softmax(-1).numpy(); r = []
                    for docs in ([D[x][1] for x in dd[i]], [evid(c, x) for c, x in zip(C, dd[i])]): r.append([pr(y) for y in run(tok, m, docs, C, "only_first", 16000, layers, tail, T)])
                    S[i] = np.hstack([r[0][0], r[1][0], r[0][1], r[1][1]])
                ln += len(i); done.add(f * 100 + ci_)
                if not ck: np.savez(part, S=S, done=sorted(done))
                print(f"f{f} {ln} {ln / (time.time() - t1):.0f} cặp/s", flush=True)
        names = ["bge0_en", "bgeft_en"] if what == "bge" else [f"{a}_{w}_{t}" for a in ("nli0", "nliFT") for w in ("full", "win") for t in "SRN"]
        out = {c: S[:, j] for j, c in enumerate(names)}
if ck or view == "nllb":
    for c, v in out.items(): r = old(c if c != "minilm" else "minilm_en")[rows]; ok = ~np.isnan(r); print(c, "khớp Kaggle: tương quan %.5f lệch max %.3f TB %.4f" % (np.corrcoef(v[ok], r[ok])[0, 1], np.abs(v - r)[ok].max(), np.abs(v - r)[ok].mean()))
if not ck: np.savez(CACHE / f"s_{view}_{what}.npz", rows=rows, **out)
print("xong", round(time.time() - t0), "s")
