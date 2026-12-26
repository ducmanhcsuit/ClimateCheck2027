"""Dịch abstract top 30 của pool A sang ngôn ngữ của claim (docmt). Đăng ký trước: PROGRESS.md, 2026-12-25.
    py -3.14 scripts/rerank_trial/docmt.py pilot     dịch thử 100 abstract: tốc độ, câu lỗi, chrF dịch vòng (không dùng nhãn)
    py -3.14 scripts/rerank_trial/docmt.py translate [số lô tối đa]   dịch hết top 30, lưu theo lô 100 abstract, chạy lại thì tiếp tục
    py -3.14 scripts/rerank_trial/docmt.py score <ctl|docmt> [check]  chấm điểm; check: so với cột bge0_orig đã có
    py -3.14 scripts/rerank_trial/docmt.py fit <none|ctl|docmt> <fold> <seed đầu>
    py -3.14 scripts/rerank_trial/docmt.py report"""
import re
from collections import Counter

from bge_mt2 import *  # noqa: F403

OUTD = ROOT / "outputs/rerank_trial/docmt"
TOP, CODES = 30, {"de": ("deu_Latn",), "ar": ("apc_Arab", "arb_Arab")}
NLLB_DIR = Path.home() / ".cache/huggingface/hub/models--facebook--nllb-200-distilled-1.3B/snapshots/7be3e24664b38ce1cac29b8aeed6911aa0cf0576"
MAX_IN = 400


def needed(d):
    """abstract_id duy nhất trong top 30 của cascade zero-shot, theo ngôn ngữ."""
    D = np.take_along_axis(d.docs.reshape(d.G, POOL_K), cascade(d)[:, :TOP], 1)
    return {"ar": np.unique(D[d.is_ar]), "de": np.unique(D[~d.is_ar])}


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n+", text) if s.strip()]


class Translator:
    def __init__(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch, self.tok = torch, AutoTokenizer.from_pretrained(str(NLLB_DIR), local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(NLLB_DIR), dtype=torch.float16, local_files_only=True).cuda().eval()
        self.model.generation_config.max_length = None            # chỉ dùng max_new_tokens
        torch.cuda.set_per_process_memory_fraction(0.8)           # quá mức này thì báo lỗi, không tràn sang RAM chung (rất chậm)

    def generate(self, batch, **kw):
        """Hết VRAM thì chia đôi lô; chỉ đổi cách chia lô, không đổi mô hình hay beam."""
        try:
            return list(self.model.generate(**batch, **kw).cpu())
        except RuntimeError as e:
            if "out of memory" not in str(e) or len(batch["input_ids"]) == 1:
                raise
        self.torch.cuda.empty_cache()
        h = len(batch["input_ids"]) // 2
        return self.generate({k: v[:h] for k, v in batch.items()}, **kw) + self.generate({k: v[h:] for k, v in batch.items()}, **kw)

    def __call__(self, texts, src, tgt, beams=1, budget=6144):
        """-> (bản dịch, câu chạm giới hạn token, số câu bị cắt đầu vào, giây)."""
        self.tok.src_lang = src
        full = self.tok(texts)["input_ids"]
        n = np.asarray([len(x) for x in full])
        ids = self.tok(texts, truncation=True, max_length=MAX_IN)["input_ids"]
        order, out, hit, i, t0 = np.argsort(-n, kind="stable"), [None] * len(texts), np.zeros(len(texts), bool), 0, time.time()
        with self.torch.inference_mode():
            while i < len(order):
                w = min(int(n[order[i]]), MAX_IN)
                part = order[i:i + max(1, min(96, budget // (w * beams)))]
                batch = self.tok.pad({"input_ids": [ids[j] for j in part]}, return_tensors="pt").to("cuda")
                limit = 2 * w + 20
                g = self.generate(batch, forced_bos_token_id=self.tok.convert_tokens_to_ids(tgt), max_new_tokens=limit, num_beams=beams, do_sample=False)
                eos = [bool((x[1:] == self.tok.eos_token_id).any()) for x in g]
                self.torch.cuda.empty_cache()
                for j, t, e in zip(part, self.tok.batch_decode(g, skip_special_tokens=True), eos):
                    out[j], hit[j] = t.strip(), not e
                i += len(part)
        return out, hit, int((n > MAX_IN).sum()), time.time() - t0


def flags(src, out, hit):
    ratio = np.asarray([len(o) / len(s) for s, o in zip(src, out)])
    med = np.median(ratio)
    grams = lambda t: Counter(zip(*[t.split()[k:] for k in range(4)]))  # noqa: E731
    F = {"rỗng": np.asarray([not o for o in out]), "chạm giới hạn": hit,
         "lặp": np.asarray([max(grams(o).values(), default=0) >= 3 for o in out]), "độ dài": (ratio > 2 * med) | (ratio < med / 2)}
    return F, np.any(list(F.values()), axis=0)


def chrf(hyp, ref, n=6, beta=2):
    """chrF mức câu (bỏ khoảng trắng), trung bình các bậc 1..n có mặt ở cả hai bên."""
    h, r, ps, rs = "".join(hyp.split()), "".join(ref.split()), [], []
    for k in range(1, n + 1):
        a, b = (Counter(x[i:i + k] for i in range(len(x) - k + 1)) for x in (h, r))
        if a and b:
            m = sum((a & b).values())
            ps.append(m / sum(a.values()))
            rs.append(m / sum(b.values()))
    p, q = (float(np.mean(x)) if x else 0.0 for x in (ps, rs))
    return 100 * (1 + beta ** 2) * p * q / (beta ** 2 * p + q) if p + q else 0.0


def gpu_free(limit=3000):
    """Đo tốc độ chỉ có nghĩa khi GPU không có việc nặng khác."""
    import subprocess
    used = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).split()[0])
    return used < limit


def pilot(n_docs=100, n_back=40, n_beam=20):
    assert gpu_free(), "GPU đang bận việc khác, chưa chạy"
    d = Data()
    need = needed(d)
    print({k: len(v) for k, v in need.items()})
    ids = np.random.default_rng(0).choice(np.union1d(need["ar"], need["de"]), n_docs, replace=False)
    text = documents(ids)
    split = [sentences(text[a]) for a in ids]
    src, owner = [s for x in split for s in x], np.repeat(np.arange(n_docs), [len(x) for x in split])
    back, small = np.flatnonzero(owner < n_back), np.flatnonzero(owner < n_beam)
    print(n_docs, "abstract,", len(src), "câu", flush=True)
    tr, res = Translator(), {}
    tr(src[:32], "eng_Latn", "deu_Latn")                          # khởi động
    for code in (c for cs in CODES.values() for c in cs):
        out, hit, cut, sec = tr(src, "eng_Latn", code)
        F, bad = flags(src, out, hit)
        b, _, _, _ = tr([out[i] or "." for i in back], code, "eng_Latn")
        c = np.asarray([chrf(x, src[i]) for x, i in zip(b, back)])
        _, _, _, sb = tr([src[i] for i in small], "eng_Latn", code, beams=3)
        _, _, _, sg = tr([src[i] for i in small], "eng_Latn", code)
        res[code] = dict(greedy_abs_s=n_docs / sec, beam3_ratio=sb / sg, flagged=float(bad.mean()), flags={k: int(v.sum()) for k, v in F.items()},
                         cut=cut, chrf=float(c.mean()), chrf_each=c.tolist(), out=out, bad=np.flatnonzero(bad).tolist(), back=b)
        r = res[code]
        print(f"{code}: greedy {r['greedy_abs_s']:.2f} abstract/s, beam 3 chậm {r['beam3_ratio']:.2f} lần, gắn cờ {100 * r['flagged']:.1f}% {r['flags']}, "
              f"cắt đầu vào {cut}, chrF vòng {r['chrf']:.1f}, VRAM {tr.torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    apc, arb = res["apc_Arab"], res["arb_Arab"]
    ar = "arb_Arab" if apc["chrf"] < arb["chrf"] - 2 or apc["flagged"] > arb["flagged"] + .02 else "apc_Arab"
    diff = np.asarray(apc["chrf_each"]) - np.asarray(arb["chrf_each"])
    print(f"chrF apc − arb: {diff.mean():+.2f} (sai số chuẩn {diff.std(ddof=1) / len(diff) ** .5:.2f}, {len(diff)} câu)")
    hours = {b: sum(len(need[l]) / res[c]["greedy_abs_s"] * (res[c]["beam3_ratio"] if b == 3 else 1) for l, c in (("de", "deu_Latn"), ("ar", ar))) / 3600 for b in (1, 3)}
    print(f">>> mã AR: {ar}; ước lượng dịch hết: greedy {hours[1]:.1f} giờ, beam 3 {hours[3]:.1f} giờ -> beam {3 if hours[3] <= 8 else 1}")
    stop = max(res["deu_Latn"]["flagged"], res[ar]["flagged"]) > .05 or hours[1] > 24
    print(">>> QUY TẮC DỊCH THỬ:", "DỪNG, hỏi người dùng" if stop else "đi tiếp được")
    (OUTD / "pilot.json").write_text(json.dumps(dict(ids=ids.tolist(), owner=owner.tolist(), src=src, back_idx=back.tolist(), ar=ar, hours=hours, res=res), ensure_ascii=False), encoding="utf-8")


# ---- Chốt theo kết quả dịch thử (PROGRESS.md, 2026-12-25) ----
TARGET, BEAMS, SHARD = {"de": "deu_Latn", "ar": "arb_Arab"}, 3, 100


def shard_path(lang, k):
    return OUTD / "text" / f"{TARGET[lang]}_b{BEAMS}_{k:04d}.json"


def translate(limit=10 ** 6):
    assert gpu_free(), "GPU đang bận việc khác, chưa chạy"
    d = Data()
    need = needed(d)
    del d
    shards = [(l, k, need[l][k * SHARD:(k + 1) * SHARD]) for l in ("de", "ar") for k in range(-(-len(need[l]) // SHARD))]
    shards.sort(key=lambda x: (x[1], x[0]))                       # xen kẽ hai ngôn ngữ
    todo = [x for x in shards if not shard_path(*x[:2]).exists()][:limit]
    text = documents(np.concatenate([x[2] for x in todo])) if todo else {}
    (OUTD / "text").mkdir(exist_ok=True)
    tr, t0 = Translator() if todo else None, time.time()
    for n, (lang, k, ids) in enumerate(todo, 1):
        split = [sentences(text[a]) for a in ids]
        src, owner = [s for x in split for s in x], np.repeat(np.arange(len(ids)), [len(x) for x in split])
        out, hit, cut, sec = tr(src, "eng_Latn", TARGET[lang], beams=BEAMS)
        F, bad = flags(src, out, hit)
        docs = [" ".join(o for o, w in zip(out, owner) if w == j and o) for j in range(len(ids))]
        assert all(docs)
        p = shard_path(lang, k)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(ids=ids.tolist(), text=docs, sentences=len(src), bad=int(bad.sum()), flags={a: int(v.sum()) for a, v in F.items()}, cut=cut), ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
        left = (time.time() - t0) / n * (len(todo) - n) / 3600
        print(f"{n}/{len(todo)} {p.name}: {len(src)} câu, {sec:.0f} s, gắn cờ {100 * bad.mean():.1f}%, còn {left:.1f} giờ", flush=True)


def translated(lang, ids):
    out, stat = {}, Counter()
    for k in range(-(-len(ids) // SHARD)):
        z = json.loads(shard_path(lang, k).read_text(encoding="utf-8"))
        assert z["ids"] == ids[k * SHARD:(k + 1) * SHARD].tolist()
        out |= dict(zip(z["ids"], z["text"]))
        stat.update(sentences=z["sentences"], bad=z["bad"])
    print(lang, len(out), "abstract, câu gắn cờ", f"{100 * stat['bad'] / stat['sentences']:.2f}%", flush=True)
    return out


def load_scorer(name):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if name == "bge":
        return load(torch.float16)
    p = next((Path.home() / ".cache/huggingface/hub/models--cross-encoder--mmarco-mMiniLMv2-L12-H384-v1/snapshots").glob("*/model.safetensors")).parent
    return AutoTokenizer.from_pretrained(p, local_files_only=True), AutoModelForSequenceClassification.from_pretrained(p, dtype=torch.float16, local_files_only=True).cuda()


def run_scorer(name, q, x):
    import torch
    tok, model = load_scorer(name)
    model.eval()
    full = np.asarray([len(i) for i in tok(q, x)["input_ids"]])
    enc = tok(q, x, truncation="only_second", max_length=LENGTH)
    n = np.asarray([len(i) for i in enc["input_ids"]])
    order, out, i = np.argsort(-n, kind="stable"), np.full(len(q), np.nan, "float32"), 0
    with torch.inference_mode():
        while i < len(order):
            part = order[i:i + max(1, min(256, 40000 // n[order[i]]))]
            t = tok.pad({k: [enc[k][j] for j in part] for k in enc}, return_tensors="pt").to("cuda")
            out[part] = model(**t).logits.float()[:, 0].cpu().numpy()
            i += len(part)
    assert np.isfinite(out).all()
    print(f"{name}: {len(q)} cặp, bị cắt ở {LENGTH} token {100 * (full > LENGTH).mean():.1f}%", flush=True)
    return out


def score(what, check=False):
    assert gpu_free(), "GPU đang bận việc khác, chưa chạy"
    d = Data()
    rows = (np.arange(d.G)[:, None] * POOL_K + cascade(d)[:, :TOP]).ravel()
    orig = claims(d)[0]
    if what == "docmt":
        T = {l: translated(l, ids) for l, ids in needed(d).items()}
        x = [T["ar" if d.is_ar[d.g[r]] else "de"][int(d.docs[r])] for r in rows]
    else:
        en = documents(d.docs[rows])
        x = [en[d.docs[r]] for r in rows]
    q = [orig[d.g[r]] for r in rows]
    if check:                                                     # BGE claim gốc × abstract EN phải khớp cột đã có
        s = np.arange(0, len(rows), 60)
        v, old = run_scorer("bge", [q[i] for i in s], [x[i] for i in s]), np.asarray(d.X[:, d.at["bge0_orig"]])[rows[s]]
        print("lệch so với bge0_orig: tối đa", round(float(np.abs(v - old).max()), 4), "tương quan", round(float(np.corrcoef(v, old)[0, 1]), 5))
        assert np.corrcoef(v, old)[0, 1] > .999
        return
    np.savez(OUTD / f"score_{what}.npz", rows=rows, **{n: run_scorer(n, q, x) for n in (("bge", "mmini") if what == "docmt" else ("mmini",))})


def new_columns(d, what):
    """4 cột mỗi scorer: điểm, z-score, hạng, khoảng cách tới max trong claim; ngoài top 30 là NaN."""
    from scipy.stats import rankdata
    z, cols = np.load(OUTD / f"score_{what}.npz"), []
    for n in (k for k in z.files if k != "rows"):
        v = np.full(len(d.y), np.nan)
        v[z["rows"]] = z[n]
        V = v.reshape(d.G, POOL_K)
        assert ((~np.isnan(V)).sum(1) == TOP).all()
        sd = np.nanstd(V, 1, ddof=1, keepdims=True)
        cols += [V, (V - np.nanmean(V, 1, keepdims=True)) / np.where(sd == 0, 1, sd), rankdata(-V, axis=1, nan_policy="omit") / TOP, np.nanmax(V, 1, keepdims=True) - V]
    return np.stack([c.ravel() for c in cols], 1).astype("float32")


def fit(what, f, s0):
    t0, d = time.time(), Data()
    base, ar = d.col(d.ft_cols()), np.repeat(d.is_ar, POOL_K)
    M, Q = base.copy(), np.load(CACHE / f"prior_claude_f{f}.npy").copy()
    M[ar] = np.load(CACHE / "F_claude_cheap.npy")
    changed = [i for i in range(M.shape[1]) if not np.array_equal(M[:, i], base[:, i], equal_nan=True)]
    M[~ar], Q[~ar] = np.load(DE / "F_claude_cheap.npy"), np.load(DE / f"prior_claude_f{f}.npy")[~ar]
    parts = [base, np.load(CACHE / f"prior_f{f}.npy"), M[:, changed], Q] + ([] if what == "none" else [new_columns(d, what)])
    X = np.hstack(parts)
    del base, M, parts
    held, inner = d.fold == f, d.fold == (f + 1) % N_FOLDS
    ltr, lr = np.zeros(len(d.y)), np.zeros(len(d.y))
    for s in range(s0, s0 + 5):
        m = fit_lgbm(d, X, d.y, ~held & ~inner, inner, s)
        ltr[held] += pct(d, m.predict(X, num_iteration=m.best_iteration, num_threads=THREADS))[held] / 5
    if s0 == 27:
        m, Z = fit_logreg(X, d.y, ~held)
        lr[held] = m.decision_function(Z)[held]
    if what == "none":                                            # kiểm tra: phải ra đúng mt2_de đã lưu
        z = np.load(DE / f"t1_main_{s0}_f{f}.npz")
        print("lệch so với mt2_de:", float(np.abs(z["ltr"] - ltr).max()), float(np.abs(z["lr"] - lr).max()) if s0 == 27 else "")
    else:
        np.savez(OUTD / f"t1_{what}_{s0}_f{f}.npz", ltr=ltr, lr=lr)
    print(what, s0, f, X.shape, round(time.time() - t0), "s", flush=True)


def report():
    d = Data()
    B = Boot(d)
    get = lambda p, k: sum(np.load(str(p) % f)[k] for f in range(N_FOLDS))  # noqa: E731
    T = {}
    for n, (a, b) in {"mt2_de": (DE / "t1_main_27_f%d.npz", DE / "t1_main_32_f%d.npz"), **{m: (OUTD / f"t1_{m}_27_f%d.npz", OUTD / f"t1_{m}_32_f%d.npz") for m in ("ctl", "docmt")}}.items():
        T[n] = t1(d, pct(d, get(a, "ltr") + get(b, "ltr")) + pct(d, get(a, "lr")))
        show(d, n, T[n])
    rows = np.load(OUTD / "score_docmt.npz")["rows"]              # đứng riêng, cùng tập top 30, cặp ngoài tập xếp cuối
    alone = {"BGE gốc × EN": np.asarray(d.X[:, d.at["bge0_orig"]])[rows], "BGE gốc × dịch": np.load(OUTD / "score_docmt.npz")["bge"],
             "mMiniLM gốc × EN": np.load(OUTD / "score_ctl.npz")["mmini"], "mMiniLM gốc × dịch": np.load(OUTD / "score_docmt.npz")["mmini"],
             "MiniLM EN × EN (NLLB)": np.asarray(d.X[:, d.at["minilm_en"]])[rows]}
    for n, s in alone.items():
        v = np.full(len(d.y), -1e9)
        v[rows] = s
        alone[n] = t1(d, v)
        show(d, "đứng riêng top 30: " + n, alone[n])
    for n in ("BGE", "mMiniLM"):
        print(f"Δ đứng riêng {n}, dịch − EN, CI 95%:", fmt(B.delta(alone[n + " gốc × dịch"], alone[n + " gốc × EN"], level=95)))
    x = B.delta(T["docmt"], T["mt2_de"], level=95)
    print("Δ docmt − mt2_de (CHÍNH), CI 95%:", fmt(x))
    print("                          CI 90%:", fmt(B.delta(T["docmt"], T["mt2_de"])))
    y = B.delta(T["docmt"], T["ctl"], level=95)
    print("Δ docmt − ctl (phụ), CI 95%:", fmt(y))
    print("Δ ctl − mt2_de (mô tả), CI 95%:", fmt(B.delta(T["ctl"], T["mt2_de"], level=95)))
    ok = x["TB"]["lo"] > 0 and min(x["AR"]["delta"], x["DE"]["delta"]) >= -0.003
    print(">>> QUY TẮC:", "ĐẠT" if ok else "KHÔNG ĐẠT", "· được viết là nhờ dịch abstract:", "có" if ok and y["TB"]["lo"] > 0 else "không")


if __name__ == "__main__":
    OUTD.mkdir(parents=True, exist_ok=True)
    what, args = sys.argv[1], sys.argv[2:]
    {"pilot": pilot, "translate": lambda *a: translate(*map(int, a)), "score": lambda w, c="": score(w, bool(c)), "fit": lambda w, f, s: fit(w, int(f), int(s)), "report": report}[what](*args)
