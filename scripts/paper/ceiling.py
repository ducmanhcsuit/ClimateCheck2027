"""Trần Task 1 theo từng tầng, từ gói OOF của một lần chạy (oof_gold, oof_top10). CI 95%, bootstrap theo claim_id.
    python scripts/paper/ceiling.py [thư mục submissions-...] [thí nghiệm]     mặc định: v5.2.0-E4, v4_ens_br_llm

Oracle top K: mọi cặp S/R đang ở top K được đưa lên đầu, cặp ngoài top K coi như mất. Condensed: bỏ abstract không nhãn khỏi thứ hạng;
chỉ dùng để tách "bị abstract không nhãn chen lên" khỏi "xếp sai giữa các cặp có nhãn", không phải ước lượng của T1 thật."""
import glob
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
LANGS, OUT = ("ar", "de"), 10**6  # OUT: hạng của cặp ngoài pool
FOLDER = sys.argv[1] if len(sys.argv) > 1 else glob.glob("outputs/submissions-cc27-v5.2.0-E4-*Z")[0]
NAME = sys.argv[2] if len(sys.argv) > 2 else "v4_ens_br_llm"


def read(kind):
    found = pd.read_parquet(glob.glob(f"{glob.escape(FOLDER)}/{kind}-*.parquet")[0])
    return found[found.experiment == NAME]


def t1(rel, non):
    """Trung bình R@2, R@5, R@10 (chuẩn hóa min(R, K)) và B-pref trên top 10, như t1_report của notebook 08. rel, non: hạng của cặp S/R và NEI."""
    m = min(len(rel), len(non))
    recall = [np.sum(rel <= c) / min(len(rel), c) for c in (2, 5, 10)]
    gain = [1 if m == 0 else 1 - min(np.sum(non < r), m) / m for r in rel[rel <= 10]]
    return (sum(recall) + sum(gain) / len(rel)) / 4


def oracle(cut):
    def score(rel, non):
        found = np.sum(rel <= cut)
        return t1(np.r_[1:found + 1, np.full(len(rel) - found, OUT)], np.full(len(non), OUT))
    return score


def condensed(rel, non):
    order = {r: i for i, r in enumerate(np.sort(np.r_[rel[rel < OUT], non[non < OUT]]), start=1)}
    return t1(np.array([order.get(r, OUT) for r in rel]), np.array([order.get(r, OUT) for r in non]))



def load_ranks():
    """{(lang, claim_id): (hạng các cặp S/R, hạng các cặp NEI)} của những claim có S/R, cùng bảng gold; hạng OUT nếu ngoài pool."""
    gold = read("oof_gold")
    gold = gold.assign(rank=gold["rank"].astype("float64").fillna(OUT), rel=gold.gold != "Not Enough Information")
    return {k: (g["rank"].to_numpy()[g.rel], g["rank"].to_numpy()[~g.rel]) for k, g in gold.groupby(["lang", "claim_id"]) if g.rel.any()}, gold


def main():
    ranks, gold = load_ranks()
    top = read("oof_top10")
    claims = sorted({c for _, c in ranks})
    pick = np.random.default_rng(27).integers(0, len(claims), (5000, len(claims)))
    score = {}
    for name, f in {"Hiện tại": t1, "Oracle top 30": oracle(30), "Oracle top 60": oracle(60), "Oracle top 100": oracle(100),
                    "Oracle cả pool": oracle(OUT - 1), "Condensed": condensed}.items():
        m = np.array([[f(*ranks[lang, c]) for lang in LANGS] for c in claims])
        score[name] = np.column_stack([m, m.mean(1)])

    print(f"{FOLDER} · {NAME} · {len(claims)} claim có S/R\n\n| | AR | DE | TB |\n|---|---|---|---|")
    for name, m in score.items():
        lo, hi = np.percentile(m[pick].mean(1), [2.5, 97.5], axis=0)
        print(f"| {name} | " + " | ".join(f"{x:.4f} [{a:.3f}, {b:.3f}]" for x, a, b in zip(m.mean(0), lo, hi)) + " |")
    now, best, cond = (score[k][:, 2].mean() for k in ("Hiện tại", "Oracle cả pool", "Condensed"))
    print(f"\nKhoảng cách tới 1.0 (TB {1 - now:.4f}, sửa xếp hạng trước): abstract không nhãn chen lên {(cond - now) / (1 - now):.1%}, "
          f"xếp sai giữa cặp có nhãn {(best - cond) / (1 - now):.1%}, ngoài pool {(1 - best) / (1 - now):.1%}\n")
    for j, lang in enumerate(LANGS):
        first = np.array([ranks[lang, c][0].min() for i, c in enumerate(claims) if score["Hiện tại"][i, j] == 0])
        print(f"{lang.upper()}: {len(first)} claim có T1 = 0; không gold nào trong pool {np.sum(first == OUT)}, gold tốt nhất ở hạng 11–30 "
              f"{np.sum(first <= 30)}, thấp hơn 30 {np.sum((first > 30) & (first < OUT))}")
    sr = gold[gold.rel]
    print("\nCặp S/R theo hạng cuối:", pd.cut(sr["rank"], [0, 10, 30, 100, OUT - 1, OUT], labels=["1–10", "11–30", "31–100", ">100", "ngoài pool"])
          .value_counts(sort=False).to_dict())
    top = top[top.claim_id.isin(claims)]
    print("Tỷ lệ không nhãn ở hạng 1–10:", top.gold.isna().groupby(top["rank"]).mean().round(3).tolist(), "· trung bình", round(top.gold.isna().mean(), 3))


if __name__ == "__main__":
    main()
