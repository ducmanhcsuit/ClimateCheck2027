# Cấu hình fac_*: giữ nguyên thứ tự cột của mlft_full, chỉ bỏ cột của các họ bị tắt.
family_of = lambda column: next((f for f, prefixes in FAC_FAMILIES.items() if column.startswith(prefixes)), None)  # noqa: E731
FAC_COUNTS = {f: sum(family_of(c) == f for c in FULL_COLUMNS) for f in FAC_FAMILIES}
if sum(FAC_COUNTS.values()) != sum(c.startswith(SCORERS) for c in FULL_COLUMNS) or not all(FAC_COUNTS.values()):
    raise ValueError(f"Bốn họ không phủ hết cột cross-encoder: {FAC_COUNTS}")
for name in FAC_ORDER:
    add_experiment(name, [*(c for c in FULL_COLUMNS if family_of(c) in (None, *FAC_SUBSETS[name])), "prior", "prior_mt2de"])
VALIDATION["family_columns"] = FAC_COUNTS
print("Số cột của từng họ:", FAC_COUNTS, "· nền:", len(FULL_COLUMNS) - sum(FAC_COUNTS.values()), "cột và", len(FULL_FEATURES) - len(FULL_COLUMNS), "cột prior")
