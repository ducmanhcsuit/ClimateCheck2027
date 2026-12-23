"""AR kém DE vì đâu: chênh T1 theo độ giống giữa hai bản dịch tiếng Anh, cặp S/R ngoài pool, câu bị NLLB bỏ, và 40 claim đã đọc.
    python scripts/paper/translation_gap.py [thư mục submissions-...] [thí nghiệm]     mặc định: v5.2.0-E4, v4_ens_br_llm

AR và DE dùng chung claim_id và nhãn, nên chênh lệch trong cùng một claim không phải do claim khó hay dễ.
Độ giống: cosine jina-v5-small giữa bản dịch từ AR và bản dịch từ DE. CI 95%, bootstrap theo claim."""
import re
import sys

import numpy as np
import pandas as pd

from ceiling import LANGS, OUT, load_ranks, t1

sys.stdout.reconfigure(encoding="utf-8")
rng = np.random.default_rng(27)
STOP = set("the a an of to in is are and or for on that this it as by be with from at we our will has have was were not no there its their".split())


def ci(x):
    x = np.asarray(x, float)
    lo, hi = np.percentile(x[rng.integers(0, len(x), (5000, len(x)))].mean(1), [2.5, 97.5])
    return f"{x.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


def words(text):
    return {w[:6] for w in re.findall(r"[a-z0-9]+", text.lower())} - STOP


def sentences(text):
    """Số câu có từ 3 từ trở lên, bỏ hashtag và ký hiệu."""
    text = re.sub(r"[#@]\S+|[^\w\s.!?؟]", " ", text).strip()
    return sum(len(p.split()) >= 3 for p in re.split(r"[.!?؟]+(?:\s+|$)", text))


C = pd.read_parquet("outputs/ceiling/bundle/claims.parquet").set_index(["lang", "claim_id"])
q = np.load("outputs/dense_trial/jina5s/queries.npz")
vec, org = (dict(zip(zip(q["lang"].tolist(), q["claim_id"].tolist()), q[k] / np.linalg.norm(q[k], axis=1, keepdims=True))) for k in ("en", "orig"))
ranks, _ = load_ranks()
ids = np.array(sorted({c for _, c in ranks}))
T = np.array([[t1(*ranks[lang, c]) for lang in LANGS] for c in ids])
gap = T[:, 1] - T[:, 0]
need = np.array([len(ranks["ar", c][0]) for c in ids])
lost = np.array([[np.sum(ranks[lang, c][0] == OUT) for lang in LANGS] for c in ids])
print(f"{len(ids)} claim: T1 AR {T[:, 0].mean():.4f}, DE {T[:, 1].mean():.4f}, DE − AR {ci(gap)}")

measures = {"Cosine giữa hai bản dịch": np.array([vec["ar", c] @ vec["de", c] for c in ids]),
            "Trùng từ (Jaccard) giữa hai bản dịch": np.array([len(a & b) / max(len(a | b), 1) for a, b in
                                                              ((words(C.claim_en["ar", c]), words(C.claim_en["de", c])) for c in ids)])}
for name, s in measures.items():
    cut = np.quantile(s, [.25, .5, .75])
    band = np.digitize(s, cut)
    print(f"\n| {name} | Claim | T1 AR | T1 DE | DE − AR [CI 95%] | Phần của chênh lệch | S/R ngoài pool, AR / DE |\n|---|---|---|---|---|---|---|")
    for b, label in enumerate((f"< {cut[0]:.2f}", f"{cut[0]:.2f}–{cut[1]:.2f}", f"{cut[1]:.2f}–{cut[2]:.2f}", f"≥ {cut[2]:.2f}")):
        m = band == b
        print(f"| {label} | {m.sum()} | {T[m, 0].mean():.3f} | {T[m, 1].mean():.3f} | {ci(gap[m])} | {gap[m].sum() / gap.sum():.0%} | "
              + " / ".join(f"{lost[m, j].sum()} ({lost[m, j].sum() / need[m].sum():.0%})" for j in (0, 1)) + " |")

# Câu gốc AR và DE có vốn đã khác nhau không: tách nhóm dịch lệch nhất theo cosine jina giữa hai câu gốc
s = measures["Cosine giữa hai bản dịch"]
low, src_sim = s < np.quantile(s, .25), np.array([org["ar", c] @ org["de", c] for c in ids])
print("\nTrong nhóm có hai bản dịch lệch nhất:")
for label, m in {"hai câu gốc cũng khác nhau": low & (src_sim < np.median(src_sim)), "hai câu gốc giống nhau": low & (src_sim >= np.median(src_sim))}.items():
    print(f"  {label}: {m.sum()} claim, T1 AR {T[m, 0].mean():.3f}, DE {T[m, 1].mean():.3f}, DE − AR {ci(gap[m])}")

print("\nClaim có từ 2 câu trở lên mà bản dịch còn ít câu hơn:")
C["src"], C["out"] = C.claim.map(sentences), C.claim_en.map(sentences)
C["cut"] = (C.src >= 2) & (C.out < C.src)
for (split, lang), g in C.reset_index().groupby(["split", "lang"]):
    print(f"  {split} {lang}: {g.cut.sum()} trên {(g.src >= 2).sum()} claim nhiều câu ({g.cut.mean():.1%} của {len(g)} claim)")
cut = np.array([C.cut["de", c] for c in ids])
print(f"  DE − AR ở {cut.sum()} claim DE bị bỏ câu: {ci(gap[cut])}; ở các claim khác: {ci(gap[~cut])}")

R = pd.read_csv("docs/paper/data/translation_reading.csv").set_index("claim_id")
at = {c: i for i, c in enumerate(ids)}
i = np.array([at[c] for c in R.index])
bad, src = R.ar_mt.isin(["sai", "thuat_ngu"]).to_numpy(), R.src_khac.eq(1).to_numpy()
print(f"\n{len(R)} claim đọc ngẫu nhiên trong nhóm cosine thấp nhất. AR→EN: {R.ar_mt.value_counts().to_dict()}; DE→EN: {R.de_mt.value_counts().to_dict()}")
for label, m in {"AR dịch sai nghĩa hoặc thuật ngữ": bad, "AR dịch đúng, câu gốc AR khác DE": ~bad & src, "AR dịch đúng, câu gốc giống": ~bad & ~src}.items():
    print(f"  {label}: {m.sum()} claim, T1 AR {T[i[m], 0].mean():.3f}, DE {T[i[m], 1].mean():.3f}, DE − AR {ci(gap[i[m]])}")
