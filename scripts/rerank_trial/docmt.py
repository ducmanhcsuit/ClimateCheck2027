"""Dịch abstract top 30 của pool A sang ngôn ngữ của claim (docmt). Đăng ký trước: PROGRESS.md, 2026-12-25.
    py -3.14 scripts/rerank_trial/docmt.py pilot     dịch thử 100 abstract: tốc độ, câu lỗi, chrF dịch vòng (không dùng nhãn)"""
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
                g = self.model.generate(**batch, forced_bos_token_id=self.tok.convert_tokens_to_ids(tgt), max_new_tokens=limit, num_beams=beams, do_sample=False)
                eos = (g[:, 1:] == self.tok.eos_token_id).any(1).cpu().numpy()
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


def pilot(n_docs=100, n_back=40, n_beam=20):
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


if __name__ == "__main__":
    OUTD.mkdir(parents=True, exist_ok=True)
    {"pilot": pilot}[sys.argv[1]]()
