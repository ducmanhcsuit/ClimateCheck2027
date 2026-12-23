"""Phép chấm mù docs/paper/data/blind_ratings.csv: tỷ lệ được chấm Supports/Refutes theo nhóm, độ đồng thuận, và trần T1 khi gold thiếu nhãn.
    python scripts/paper/blind_ratings.py [thư mục submissions-...] [thí nghiệm]     mặc định: v5.2.0-E4, v4_ens_br_llm

Người chấm đều là LLM. Vì họ cũng chấm S/R cho một phần cặp gold NEI, tỷ lệ thô được hiệu chỉnh bằng mô hình trộn:
    P(chấm S/R | không nhãn) = q · P(chấm S/R | gold S/R) + (1 − q) · P(chấm S/R | gold NEI),
q = phần abstract không nhãn mà tiêu chuẩn gold cũng sẽ gán S/R. Lấy nền NEI là thận trọng: abstract lạc đề có nền thấp hơn nên q thật chỉ có thể cao hơn.
Trần = T1 kỳ vọng của ranker nhận ra đúng mọi abstract liên quan nhưng không biết abstract nào đã có nhãn: gold trong pool và abstract
liên quan không nhãn đứng đầu, theo thứ tự ngẫu nhiên."""
import glob
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
FOLDER = sys.argv[1] if len(sys.argv) > 1 else glob.glob("outputs/submissions-cc27-v5.2.0-E4-*Z")[0]
NAME = sys.argv[2] if len(sys.argv) > 2 else "v4_ens_br_llm"
BANDS = {"unl_1_5": (1, 5), "unl_6_10": (6, 10), "unl_11_30": (11, 30), "unl_31_100": (31, 100), "unl_101_280": (101, 280)}
GROUPS = ["gold_SR", "gold_NEI", *BANDS, "bm25_300_600"]
rng = np.random.default_rng(27)

R = pd.read_csv("docs/paper/data/blind_ratings.csv")
R["yes"] = R.label.isin(["S", "R"]).astype(float)


def table(data, weight=None):
    """Tỷ lệ chấm S/R theo GROUPS; weight: (mẫu bootstrap × claim) số lần mỗi claim được rút. NaN nếu nhóm không có trong dữ liệu."""
    code, claims = pd.factorize(data.claim_id)
    weight = np.ones((1, len(claims))) if weight is None else weight
    out = np.full((len(weight), len(GROUPS)), np.nan)
    for j, g in enumerate(GROUPS):
        at = (data.group == g).to_numpy()
        if at.any():
            w = weight[:, code[at]]
            out[:, j] = w @ data.yes.to_numpy()[at] / np.maximum(w.sum(1), 1e-9)
    return out


def rates(data):
    return table(data)[0]


def boot(data, n=4000):
    m = data.claim_id.nunique()
    return table(data, rng.multinomial(m, np.full(m, 1 / m), n).astype("float64"))


def interval(x):
    return [np.percentile(x[:, j], [2.5, 97.5]) if not np.isnan(x[:, j]).any() else (np.nan, np.nan) for j in range(x.shape[1])]


def share(p):
    """q của từng dải hạng, từ tỷ lệ thô theo thứ tự GROUPS."""
    return np.clip((p[..., 2:2 + len(BANDS)] - p[..., 1:2]) / np.maximum(p[..., :1] - p[..., 1:2], 1e-6), 0, 1)


print("Tỷ lệ được chấm S/R [CI 95%, bootstrap theo claim] (số cặp)\n\n| Nhóm | " + " | ".join(f"Lượt {r} ({g.rater.iloc[0]})" for r, g in R.groupby("round")) + " |\n|" + "---|" * (R["round"].nunique() + 1))
by_round = {r: (rates(g), interval(boot(g)), g.group.value_counts()) for r, g in R.groupby("round")}
for i, g in enumerate(GROUPS):
    print(f"| {g} | " + " | ".join(f"{p[i]:.2f} [{ci[i][0]:.2f}, {ci[i][1]:.2f}] ({n[g]})" if g in n else "–" for p, ci, n in by_round.values()) + " |")

both = R[R["round"] == 1].merge(R[R["round"] == 2], on=["lang", "claim_id", "abstract_id"])
same = (both.label_x == both.label_y).mean()
chance = sum((both.label_x == c).mean() * (both.label_y == c).mean() for c in "SRNX")
print(f"\nĐồng thuận lượt 1 và 2 trên {len(both)} cặp chung: {same:.3f}, kappa {(same - chance) / (1 - chance):.3f}")

# Số abstract không nhãn của từng claim ở mỗi dải hạng = cỡ dải − số cặp có nhãn ở dải đó
gold = pd.read_parquet(glob.glob(f"{glob.escape(FOLDER)}/oof_gold-*.parquet")[0])
gold = gold[gold.experiment == NAME].assign(rel=lambda d: d.gold != "Not Enough Information")
cases = []
for _, g in gold.groupby(["lang", "claim_id"]):
    if g.rel.any():
        cases.append((g.rel.sum(), (g.rel & g["rank"].notna()).sum(), [hi - lo + 1 - g["rank"].between(lo, hi).sum() for lo, hi in BANDS.values()]))


NEED, FOUND, FREE = (np.array(x) for x in zip(*cases))


def ceiling(q, draws=50):
    """T1 kỳ vọng: số gold trong top c khi xếp ngẫu nhiên found gold và h abstract liên quan không nhãn là min(c, found + h) · found / (found + h)."""
    pool = FOUND + rng.binomial(FREE, np.asarray(q), (draws, *FREE.shape)).sum(2)
    hit = [np.minimum(c, pool) * FOUND / np.maximum(pool, 1) for c in (2, 5, 10)]
    return float((sum(h / np.minimum(NEED, c) for h, c in zip(hit, (2, 5, 10))) + hit[2] / NEED).mean() / 4)


free = FREE.mean(0)
print(f"\nSố abstract không nhãn TB mỗi claim theo dải hạng: {dict(zip(BANDS, free.round(1).tolist()))}")
for name, data in {"lượt 2+3, cùng một người chấm": R[R["round"] > 1], "cả ba lượt": R}.items():
    q, Q = share(rates(data)), share(boot(data))
    lo, hi = np.percentile(Q, [2.5, 97.5], axis=0)
    print(f"\n### {name}\nq theo dải: " + ", ".join(f"{b} {x:.2f} [{a:.2f}, {c:.2f}]" for b, x, a, c in zip(BANDS, q, lo, hi)))
    for label, k in {"chỉ top 10": 2, "tới hạng 30": 3, "tới hạng 280": 5}.items():
        cut = np.r_[np.ones(k), np.zeros(len(BANDS) - k)]
        spread = np.percentile([ceiling(x * cut, 2) for x in Q[:1000]], [2.5, 97.5])
        hidden = np.percentile((Q * cut) @ free, [2.5, 97.5])
        print(f"  tính abstract thiếu nhãn {label}: {q * cut @ free:.1f} abstract/claim [{hidden[0]:.1f}, {hidden[1]:.1f}] "
              f"→ trần T1 TB {ceiling(q * cut):.3f} [{spread[0]:.3f}, {spread[1]:.3f}]")
print(f"\nKiểm tra: không thiếu nhãn nào → {ceiling(np.zeros(len(BANDS))):.4f} (phải bằng oracle cả pool của ceiling.py)")
