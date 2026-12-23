"""Cổng chấm mù llm_rel, bước 2: mở khóa và áp quy tắc đã đăng ký trong PROGRESS.md (2026-12-24).
    py -3.14 scripts/llm_gate/score.py

ratings.csv có 2 cột item,score (0–9). Xác suất thắng = P(điểm cặp S/R > điểm abstract chưa nhãn cùng claim, cùng hạng), hòa tính 0.5."""
import sys

from sample import *  # noqa: F403

r = pl.read_csv(OUT_DIR / "ratings.csv", schema_overrides={"score": pl.Int64})
key = pl.read_parquet(OUT_DIR / "key.parquet")
assert sorted(r["item"].to_list()) == list(range(1, len(key) + 1)) and r["score"].is_between(0, 9).all()
key = key.join(r, on="item")
d = Data()
row = {(l, c): i for i, (l, c) in enumerate(d.keys)}
at = [row[l, c] * POOL_K + int(np.flatnonzero(d.docs[row[l, c] * POOL_K:(row[l, c] + 1) * POOL_K] == a)[0]) for l, c, a in key.select("lang", "claim_id", "abstract_id").rows()]
sig = {"LLM 0–9 (CHÍNH)": key["score"].to_numpy().astype(float)}
sig["LLM bốn mức 0 / 1–3 / 4–6 / 7–9"] = np.ceil(sig["LLM 0–9 (CHÍNH)"] / 3)
for c in d.cols:                                                  # tín hiệu có sẵn trên cùng 200 bộ đôi, để tham khảo
    if c.startswith(("qwen4_", "bgeft_", "nliFT_", "minilm_")):
        sig[c] = np.nan_to_num(np.asarray(d.X[at, d.at[c]], "float64"), nan=-1e9)
pos = key.with_row_index("i").pivot(on="group", index=["lang", "claim_id"], values="i").sort("lang", "claim_id")
g, u = pos["gold_SR"].to_numpy(), pos["unjudged"].to_numpy()
W = np.random.default_rng(27).multinomial(len(g), np.full(len(g), 1 / len(g)), 10000) / len(g)
print("bộ đôi", len(g))
for n, s in sig.items():
    w = (s[g] > s[u]) + .5 * (s[g] == s[u])
    lo, hi = np.percentile(W @ w, [5, 95])
    by = {l: round(float(w[(pos["lang"] == l).to_numpy()].mean()), 3) for l in ("ar", "de")}
    print(f"{n:<34} {w.mean():.3f} CI90 [{lo:.3f}, {hi:.3f}]  AR/DE {by['ar']}/{by['de']}  hòa {(s[g] == s[u]).mean():.2f}")
    if "CHÍNH" in n:
        print(f"  TB điểm S/R {s[g].mean():.2f}, chưa nhãn {s[u].mean():.2f}; tỷ lệ điểm ≥ 7: {(s[g] >= 7).mean():.2f} / {(s[u] >= 7).mean():.2f}")
        print("  >>> QUY TẮC CỔNG:", "ĐẠT" if w.mean() >= .60 and lo > .55 else "KHÔNG ĐẠT")
