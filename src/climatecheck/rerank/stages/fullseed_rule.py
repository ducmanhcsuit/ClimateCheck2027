# Đọc kết quả theo mục đăng ký trước (PROGRESS.md, 2026-12-27). Phép so chính chỉ dùng hai seed mới, vì seed 27 đã biết kết quả.
new_full, new_base = [f"mlft_full_s{s}" for s in MLFT_SEEDS], [f"mlft_s{s}" for s in MLFT_SEEDS]
rule = VALIDATION["full_seed_rule"] = {"max_de_drop": FULL_SEED_MAX_DE_DROP, "main": paired_t1(new_full, new_base, 95), "describe": {
    "seed 27": paired_t1("mlft_full", "mlft", 95), **{f"seed {s}": paired_t1(f"mlft_full_s{s}", f"mlft_s{s}", 95) for s in MLFT_SEEDS},
    "TB ba seed": paired_t1(["mlft_full", *new_full], ["mlft", *new_base], 95), "TB hai seed mới so với mt2": paired_t1(new_full, "mt2", 95),
    **{f"seed {s} so với mt2": paired_t1(f"mlft_full_s{s}", "mt2", 95) for s in MLFT_SEEDS}}}
r = rule["main"]
rule["accepted"] = bool(r["ci"]["ar"][0] > 0 and r["delta"]["de"] >= -FULL_SEED_MAX_DE_DROP)
show_paired("TB hai seed mới, mlft_full − mlft", r)
for label, found in rule["describe"].items():
    show_paired(label, found)
print(f"QUY TẮC FULL_SEED: {'LẶP LẠI ĐƯỢC' if rule['accepted'] else 'KHÔNG LẶP LẠI ĐƯỢC'} (trung bình seed {MLFT_SEEDS}, mlft_full so với mlft: Δ T1 AR "
      f"{r['delta']['ar']:+.4f}, CI 95% [{r['ci']['ar'][0]:+.4f}, {r['ci']['ar'][1]:+.4f}], cần cận dưới > 0; Δ T1 DE {r['delta']['de']:+.4f}, "
      f"cần ≥ −{FULL_SEED_MAX_DE_DROP}). Không đổi cấu hình chính.", flush=True)
