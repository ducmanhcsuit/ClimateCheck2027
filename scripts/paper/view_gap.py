"""view_gap: claim gốc và bản dịch NLLB cho ra hai danh sách truy hồi khác nhau tới đâu, AR so với DE. Đăng ký trước: PROGRESS.md, 2026-12-28.
    py -3.14 scripts/paper/view_gap.py [đường dẫn ClimateCheck_02.zip]

Phép so chính: trùng top 100 (TB e5, jina, qwen), CI 97,5%: (1) AR − DE; (2) ở AR, phần tư có hai bản dịch lệch nhất − giống nhất.
Phần còn lại là mô tả, CI 95%. Bootstrap 10.000 lần theo claim, seed 27."""
import io
import re
import sys
import zipfile

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
MODELS, LANGS, B = ("e5", "jina", "qwen"), ("ar", "de"), 10000
STOP = set("the a an of to in is are and or for on that this it as by be with from at we our will has have was were not no there its their".split())


def words(text):
    return {w[:6] for w in re.findall(r"[a-z0-9]+", text.lower())} - STOP


C = pd.read_parquet("outputs/ceiling/bundle/claims.parquet")
C = C[C["split"].astype(str) == "train"].assign(lang=lambda t: t["lang"].astype(str)).set_index(["lang", "claim_id"])
ids = sorted({c for _, c in C.index})
assert len(ids) == 780
J = pd.read_parquet("outputs/v5_local/00/shared/judgments.parquet")
gold = {}
for l, c, a in J[J["label"].astype(str).isin(["Supports", "Refutes"])][["lang", "claim_id", "abstract_id"]].itertuples(index=False):
    gold.setdefault((str(l), c), set()).add(int(a))
z = zipfile.ZipFile(sys.argv[1] if len(sys.argv) > 1 else "outputs/ClimateCheck_02.zip")
top = {}
for m in MODELS:
    for view in ("orig", "en"):
        t = pd.read_parquet(io.BytesIO(z.read(f"branches/{m}_{view}.parquet")), columns=["lang", "claim_id", "abstract_id", "rank"])
        t = t[t["claim_id"].isin(ids) & (t["rank"] <= 100)].assign(lang=lambda x: x["lang"].astype(str)).sort_values(["lang", "claim_id", "rank"])
        for k, g in t.groupby(["lang", "claim_id"]):
            top[m, view, *k] = g["abstract_id"].tolist()
assert len(top) == 2 * 3 * 2 * 780 and all(len(set(v)) == 100 for v in top.values())


def rrf(a, b, k=60):
    s = {}
    for docs in (a, b):
        for r, d in enumerate(docs, 1):
            s[d] = s.get(d, 0) + 1 / (k + r)
    return sorted(s, key=lambda d: (-s[d], d))[:100]


O = {n: np.array([[[len(set(top[m, "orig", l, c][:n]) & set(top[m, "en", l, c][:n])) / n for m in MODELS] for l in LANGS] for c in ids]) for n in (10, 100)}
rec = lambda docs, k: len(gold[k] & set(docs)) / len(gold[k])  # noqa: E731
has = np.array([("ar", c) in gold and ("de", c) in gold for c in ids])
R = np.full((len(ids), 2, 3, 3), np.nan)                              # claim × ngôn ngữ × mô hình × (gốc, dịch, RRF)
for i, c in enumerate(ids):
    if has[i]:
        for j, l in enumerate(LANGS):
            for m, name in enumerate(MODELS):
                a, b = top[name, "orig", l, c], top[name, "en", l, c]
                R[i, j, m] = [rec(x, (l, c)) for x in (a, b, rrf(a, b))]
W = np.random.default_rng(27).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), B).astype(float)


def mean(x, m=None):
    """(giá trị, B giá trị bootstrap) của trung bình x trên nhóm claim m."""
    m = np.ones(len(ids), bool) if m is None else m
    return x[m].mean(), W[:, m] @ x[m] / W[:, m].sum(1)


def text(p, level=95, sign=True):
    lo, hi = np.percentile(p[1], [(100 - level) / 2, (100 + level) / 2])
    f = "{:+.4f}" if sign else "{:.4f}"
    return f"{f} [{f}, {f}]".format(p[0], lo, hi)


minus = lambda a, b: (a[0] - b[0], a[1] - b[1])  # noqa: E731
q = np.load("outputs/dense_trial/jina5s/queries.npz")
vec = dict(zip(zip(q["lang"].tolist(), q["claim_id"].tolist()), q["en"] / np.linalg.norm(q["en"], axis=1, keepdims=True)))
sim = {"cosine jina": np.array([vec["ar", c] @ vec["de", c] for c in ids]),
       "trùng từ": np.array([len(a & b) / max(len(a | b), 1) for a, b in ((words(C.claim_en["ar", c]), words(C.claim_en["de", c])) for c in ids)])}
band = {n: np.digitize(s, np.quantile(s, [.25, .5, .75])) for n, s in sim.items()}

if __name__ == "__main__":
    x = O[100].mean(2)
    one = mean(x[:, 0] - x[:, 1])
    low, high = band["cosine jina"] == 0, band["cosine jina"] == 3
    two = minus(mean(x[:, 0], low), mean(x[:, 0], high))
    ok = [np.percentile(p[1], 98.75) < 0 for p in (one, two)]
    print(f"PHÉP SO CHÍNH 1, trùng top 100, AR − DE: {text(one, 97.5)}\nPHÉP SO CHÍNH 2, AR, phần tư lệch nhất − giống nhất: {text(two, 97.5)}")
    print(f">>> {'ĐƯỢC ủng hộ' if all(ok) else 'KHÔNG được ủng hộ'} {ok}\n\n| Trùng giữa claim gốc và bản dịch | AR | DE | AR − DE [CI 95%] |\n|---|---|---|---|")
    for n in (10, 100):
        for m, name in [*enumerate(MODELS), (slice(None), "TB")]:
            v = O[n][:, :, m] if name != "TB" else O[n].mean(2)
            print(f"| {name}, top {n} | {v[:, 0].mean():.3f} | {v[:, 1].mean():.3f} | {text(mean(v[:, 0] - v[:, 1]))} |")
    for s, b in band.items():
        print(f"\n| Phần tư theo {s} (1 = lệch nhất) | Claim | Trùng top 100 AR | DE | AR − DE [CI 95%] |\n|---|---|---|---|---|")
        for k in range(4):
            print(f"| {k + 1} | {(b == k).sum()} | {x[b == k, 0].mean():.3f} | {x[b == k, 1].mean():.3f} | {text(mean(x[:, 0] - x[:, 1], b == k))} |")
        for lab, v in (("ba mô hình", x), ("bỏ jina", O[100][:, :, [0, 2]].mean(2))):
            d = [minus(mean(v[:, j], b == 0), mean(v[:, j], b == 3)) for j in (0, 1)]
            print(f"Phần tư 1 − 4, {lab}: AR {text(d[0])} · DE {text(d[1])} · AR − DE {text(minus(*d))}")
    print(f"\nRecall@100 trên {has.sum()} claim có S/R\n| Mô hình | Ngôn ngữ | Gốc | Dịch | RRF hai bên, lấy 100 | Dịch − gốc [CI 95%] | RRF − dịch [CI 95%] |\n|---|---|---|---|---|---|---|")
    for m, name in enumerate(MODELS):
        for j, l in enumerate(LANGS):
            r = R[:, j, m]
            print(f"| {name} | {l} | " + " | ".join(text(mean(r[:, k], has), sign=False) for k in range(3)) + f" | {text(mean(r[:, 1] - r[:, 0], has))} | {text(mean(r[:, 2] - r[:, 1], has))} |")
    for k, lab in ((0, "claim gốc"), (1, "bản dịch")):
        print(f"DE − AR recall@100, {lab}: " + " · ".join(f"{n} {text(mean(R[:, 1, m, k] - R[:, 0, m, k], has))}" for m, n in enumerate(MODELS)))
