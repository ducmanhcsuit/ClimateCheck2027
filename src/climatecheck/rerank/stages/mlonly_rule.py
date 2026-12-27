# Đọc kết quả theo mục đăng ký trước (PROGRESS.md, 2026-12-27): hai phép so chính với CI 97,5%, ba phép so mô tả với CI 95%.
def paired_t1(new_name, old_name, level):
    """Δ T1 từng ngôn ngữ và trung bình, CI theo claim_id: claim AR và DE song song luôn đi cùng nhau, như ci95_t1_avg."""
    new, old = RESULTS[new_name]["per_claim_A"], RESULTS[old_name]["per_claim_A"]
    ids = sorted({k[1] for k in new if k in old})
    diff = {l: np.asarray([new[l, q]["mean"] - old[l, q]["mean"] if (l, q) in new and (l, q) in old else np.nan for q in ids]) for l in ("ar", "de")}
    draws = np.random.default_rng(SEED).integers(0, len(ids), size=(10000, len(ids)))
    means = {l: np.nanmean(d[draws], axis=1) for l, d in diff.items()}
    means["avg"] = (means["ar"] + means["de"]) / 2
    delta = {l: float(np.nanmean(d)) for l, d in diff.items()}
    delta["avg"] = (delta["ar"] + delta["de"]) / 2
    tail = (100 - level) / 2
    return {"level": level, "delta": delta, "ci": {l: [float(v) for v in np.percentile(m, [tail, 100 - tail])] for l, m in means.items()}}


ML_MAIN = {"P1": ("ml_only", "br_s10"), "P2": ("mt2_de", "ml_rest")}
ML_DESCRIBE = [("mt2_de", "br_s10"), ("ml_rest", "br_s10"), ("mt2_de", "ml_only")]
ML_READING = {(True, True): "LẶP LẠI ĐƯỢC", (True, False): "MiniLM ĐỦ tạo ra mức tăng, chưa thấy đóng góp riêng",
              (False, True): "MiniLM có đóng góp riêng, chưa thấy ĐỦ một mình", (False, False): "KHÔNG LẶP LẠI ĐƯỢC"}
rule = VALIDATION["ml_only_rule"] = {"main": {p: paired_t1(a, b, 97.5) | {"pair": [a, b]} for p, (a, b) in ML_MAIN.items()},
                                     "describe": [paired_t1(a, b, 95) | {"pair": [a, b]} for a, b in ML_DESCRIBE]}
passed = tuple(rule["main"][p]["ci"]["avg"][0] > 0 for p in ("P1", "P2"))
rule["reading"] = ML_READING[passed]
for r in [*rule["main"].values(), *rule["describe"]]:
    print(f"{r['pair'][0]} − {r['pair'][1]}, CI {r['level']}%: " + " · ".join(
        f"{l} {r['delta'][l]:+.4f} [{r['ci'][l][0]:+.4f}, {r['ci'][l][1]:+.4f}]" for l in ("ar", "de", "avg")), flush=True)
print("QUY TẮC ML_ONLY: " + rule["reading"] + " (" + "; ".join(
    f"{p} {r['pair'][0]} − {r['pair'][1]}: Δ T1 TB {r['delta']['avg']:+.4f}, CI 97.5% [{r['ci']['avg'][0]:+.4f}, {r['ci']['avg'][1]:+.4f}]"
    for p, r in rule["main"].items()) + "). Không đổi cấu hình chính.", flush=True)
