# 4 cột mỗi seed, như nhóm "mlft".
for s in MLFT_SEEDS:
    add_scored(f"mlft{s}_en", f"mlft_s{s}")
FEATURES = pd.DataFrame(frame)
print("Nhóm theo seed:", {f"mlft_s{s}": FEATURE_GROUPS[f"mlft_s{s}"] for s in MLFT_SEEDS}, flush=True)
