# Đọc kết quả theo mục đăng ký trước (PROGRESS.md, 2026-12-27).
from math import factorial


def contrast(weights, level):
    """Tổng có trọng số T1 của nhiều cấu hình, ghép cặp theo claim_id; cùng lượt rút mẫu với paired_t1 (claim AR và DE song song luôn đi cùng nhau)."""
    per = {n: RESULTS[n]["per_claim_A"] for n in weights}
    first = next(iter(per.values()))
    ids = sorted({k[1] for k in first})
    values = {l: np.asarray([sum(w * per[n][(l, q)]["mean"] for n, w in weights.items()) if (l, q) in first else np.nan for q in ids]) for l in LANGUAGES}
    draws = np.random.default_rng(SEED).integers(0, len(ids), size=(10000, len(ids)))
    means = {l: np.nanmean(v[draws], axis=1) for l, v in values.items()}
    delta = {l: float(np.nanmean(v)) for l, v in values.items()}
    means["avg"], delta["avg"] = sum(means.values()) / len(LANGUAGES), sum(delta.values()) / len(LANGUAGES)
    tail = (100 - level) / 2
    return {"weights": weights, "level": level, "delta": delta, "ci": {l: [float(v) for v in np.percentile(m, [tail, 100 - tail])] for l, m in means.items()}}


def shapley_weights(family):
    """Trọng số của từng cấu hình trong giá trị Shapley của một họ: trung bình mức tăng khi thêm họ đó, trên mọi thứ tự thêm."""
    others, weights = [f for f in FAC_FAMILIES if f != family], defaultdict(float)
    for size in range(len(others) + 1):
        share = factorial(size) * factorial(len(others) - size) / factorial(len(FAC_FAMILIES))
        for on in combinations(others, size):
            weights[fac_name((*on, family))] += share
            weights[fac_name(on)] -= share
    return dict(weights)


got = {l: RESULTS["mlft_full"]["t1_oof_A"][l]["mean"] for l in LANGUAGES}
old = SOURCE["experiments"]["mlft_full"]["per_claim_t1_A"]
rule = VALIDATION["fac_rule"] = {"reference": {
    "t1": got, "valid": all(abs(got[l] - SOURCE_REFERENCE[l]) <= SOURCE_TOLERANCE for l in LANGUAGES),
    "claims_changed": sum(abs(m["mean"] - old[f"{k[0]}:{k[1]}"]) > 1e-4 for k, m in RESULTS["mlft_full"]["per_claim_A"].items())},
    "skipped": SKIPPED, "main": {}, "describe": {}, "shapley": {}}
print(f"MỐC mlft_full: {'KHỚP lượt gốc' if rule['reference']['valid'] else 'LỆCH lượt gốc: KHÔNG dùng kết quả này'} "
      f"{ {l: round(v, 4) for l, v in got.items()} }, {rule['reference']['claims_changed']} claim có T1 khác lượt gốc", flush=True)

for f in FAC_FAMILIES:
    alone, without = fac_name((f,)), fac_name([g for g in FAC_FAMILIES if g != f])
    if not {alone, without, "fac_none"} <= set(RESULTS):
        print(f"QUY TẮC FAC {f}: THIẾU cấu hình, không kết luận", flush=True)
        continue
    r = rule["main"][f] = contrast({alone: 1, "fac_none": -1, "mlft_full": -1, without: 1}, FAC_LEVEL)
    low, high = r["ci"]["avg"]
    r["reading"] = "TRÙNG một phần với các họ kia" if low > 0 else "có ích hơn khi có các họ kia (chỉ quan sát)" if high < 0 else "CHƯA KẾT LUẬN"
    print(f"QUY TẮC FAC {f}: {r['reading']} (O = Δ_in − Δ_out, T1 TB {r['delta']['avg']:+.4f}, CI {FAC_LEVEL:.2f}% [{low:+.4f}, {high:+.4f}])", flush=True)
    rule["describe"][f"{f}: Δ_in"] = contrast({alone: 1, "fac_none": -1}, 95)
    rule["describe"][f"{f}: Δ_out"] = contrast({"mlft_full": 1, without: -1}, 95)
if "fac_none" in RESULTS:
    rule["describe"]["mlft_full − fac_none"] = contrast({"mlft_full": 1, "fac_none": -1}, 95)
if set(FAC_SUBSETS) <= set(RESULTS):
    rule["shapley"] = {f: contrast(shapley_weights(f), 95) for f in FAC_FAMILIES}
for label, r in (*rule["describe"].items(), *((f"{f}: Shapley", r) for f, r in rule["shapley"].items())):
    print(f"MÔ TẢ {label}, CI 95%: " + " · ".join(f"{l} {r['delta'][l]:+.4f} [{r['ci'][l][0]:+.4f}, {r['ci'][l][1]:+.4f}]" for l in (*LANGUAGES, "avg")), flush=True)

top = {n: {k: r["train_rank"][k][:TOP_K] for k in r["per_claim_A"]} for n, r in RESULTS.items()}
rule["top10"] = {n: {"judged": float(np.mean([np.mean([i in judgments[k] for i in t]) for k, t in ranks.items()])),
                     "same_as_mlft_full": float(np.mean([len(set(t) & set(top["mlft_full"][k])) for k, t in ranks.items()]))} for n, ranks in top.items()}
for n in ("mlft_full", *FAC_ORDER):
    if n in RESULTS:
        print(f"MÔ TẢ {n}: T1 " + " / ".join(f"{RESULTS[n]['t1_oof_A'][l]['mean']:.4f}" for l in LANGUAGES)
              + f" · có nhãn trong top 10 {rule['top10'][n]['judged']:.1%} · trùng top 10 của mlft_full {rule['top10'][n]['same_as_mlft_full']:.2f}/10", flush=True)
