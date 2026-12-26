# Đọc kết quả theo mục đăng ký trước (PROGRESS.md, 2026-12-27). Phép so chính chỉ dùng hai seed mới, vì seed 27 đã biết kết quả.
def seed_mean(names):
    per = [RESULTS[n]["per_claim_A"] for n in names]
    return {k: {"mean": float(np.mean([p[k]["mean"] for p in per]))} for k in per[0]}


def seed_delta(names, base):
    new, old = seed_mean(names), RESULTS[base]["per_claim_A"]
    delta = {l: float(np.mean([new[k]["mean"] - old[k]["mean"] for k in sorted(new) if k[0] == l and k in old])) for l in ("ar", "de")}
    return {"delta": delta | {"avg": (delta["ar"] + delta["de"]) / 2}, "avg_ci95": ci95_t1_avg(new, old)}


new_seeds = [f"mlft_s{s}" for s in MLFT_SEEDS]
compared = {**{n: [n] for n in ["mlft", *new_seeds]}, "TB hai seed mới": new_seeds, "TB ba seed": ["mlft", *new_seeds]}
rule = VALIDATION["mlft_seed_rule"] = {"base": "mt2_de", "max_lang_drop": SEED_MAX_LANG_DROP,
                                       "against": {base: {n: seed_delta(names, base) for n, names in compared.items()} for base in ("mt2_de", "mt2")}}
main_test = rule["against"]["mt2_de"]["TB hai seed mới"]
rule["accepted"] = bool(main_test["avg_ci95"][0] > 0 and min(main_test["delta"][l] for l in ("ar", "de")) >= -SEED_MAX_LANG_DROP)
for base, table in rule["against"].items():
    for n, r in table.items():
        print(f"{n} so với {base}: Δ T1 AR {r['delta']['ar']:+.4f}, DE {r['delta']['de']:+.4f}, TB {r['delta']['avg']:+.4f}, CI 95% của TB "
              f"[{r['avg_ci95'][0]:+.4f}, {r['avg_ci95'][1]:+.4f}]")
print(f"QUY TẮC MLFT_SEED: {'LẶP LẠI ĐƯỢC' if rule['accepted'] else 'KHÔNG LẶP LẠI ĐƯỢC'} (trung bình seed {MLFT_SEEDS} so với mt2_de: Δ T1 TB "
      f"{main_test['delta']['avg']:+.4f}, CI 95% [{main_test['avg_ci95'][0]:+.4f}, {main_test['avg_ci95'][1]:+.4f}], cần cận dưới > 0, "
      f"không ngôn ngữ nào giảm quá {SEED_MAX_LANG_DROP}). Không đổi cấu hình chính.", flush=True)
