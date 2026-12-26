# Quy tắc nhận của mlft_rel, đăng ký trước (PROGRESS.md, 2026-12-26). Mốc là mlft.
def mlft_rel_rule():
    new, base = RESULTS["mlft_rel"], RESULTS["mlft"]
    delta, ci95 = {l: new["vs_base"][l]["delta"] for l in LANGUAGES}, ci95_t1_avg(new["per_claim_A"], base["per_claim_A"])
    return {"base": "mlft", "delta": delta | {"avg": sum(delta.values()) / len(delta)}, "avg_ci95": ci95, "max_lang_drop": REL_MAX_LANG_DROP,
            "gate_passed": REL_GATE_RESULT["passed"], "accepted": bool(REL_GATE_RESULT["passed"] and ci95[0] > 0 and min(delta.values()) >= -REL_MAX_LANG_DROP)}


rule = VALIDATION["mlft_rel_rule"] = mlft_rel_rule()
print(f"QUY TẮC MLFT_REL: {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'} (so với mlft: Δ T1 TB {rule['delta']['avg']:+.4f}, CI 95% [{rule['avg_ci95'][0]:+.4f}, "
      f"{rule['avg_ci95'][1]:+.4f}], cần cận dưới > 0; AR {rule['delta']['ar']:+.4f}, DE {rule['delta']['de']:+.4f}, cần ≥ −{REL_MAX_LANG_DROP}"
      + ("" if rule["gate_passed"] else "; cổng không đạt nên không hợp lệ") + ")", flush=True)
