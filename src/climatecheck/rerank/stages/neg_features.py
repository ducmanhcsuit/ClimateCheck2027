# 4 cột mỗi seed của vùng được xét, như nhóm "mlft".
for s in NEG_SEEDS:
    add_scored(f"mlft_{NEG_FULL}{s}_en", f"mlft_{NEG_FULL}{s}")
FEATURES = pd.DataFrame(frame)
print("Nhóm mới:", {f"mlft_{NEG_FULL}{s}": FEATURE_GROUPS[f"mlft_{NEG_FULL}{s}"] for s in NEG_SEEDS}, flush=True)
