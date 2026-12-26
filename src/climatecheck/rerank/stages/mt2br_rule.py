# Quy tắc nhận của mlft_br, đăng ký trước (PROGRESS.md, 2026-12-26), cùng dạng với mlft_full. Mốc là mlft.
rule = VALIDATION["mlft_br_rule"] = mt2_full_rule("mlft_br", "mlft")
rule["max_de_drop"], rule["accepted"] = MT2BR_MAX_DE_DROP, bool(rule["ar_ci95"][0] > 0 and rule["de_delta"] >= -MT2BR_MAX_DE_DROP)
print(f"QUY TẮC MLFT_BR: {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'} (so với mlft: Δ T1 AR {rule['ar_delta']:+.4f}, CI 95% "
      f"[{rule['ar_ci95'][0]:+.4f}, {rule['ar_ci95'][1]:+.4f}], cần cận dưới > 0; Δ T1 DE {rule['de_delta']:+.4f}, cần ≥ −{MT2BR_MAX_DE_DROP})", flush=True)
