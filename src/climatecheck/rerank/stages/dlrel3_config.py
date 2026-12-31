# ---------- "dlrel3": như dlrel, điểm DeBERTa là trung bình ba seed tinh chỉnh ----------
# Đăng ký trước trong PROGRESS.md (V40, 2026-12-30). Hai ngưỡng khác nhau: DLREL_LEVEL cho luận điểm của paper, Δ > 0 cho việc nộp.
VERSION = "5.31.0"
DLREL3_SEEDS = (27, 127, 227)  # 27: notebook 25 của V37
DLREL3_REFERENCE = {"ar": .4469, "de": .4828}  # T1 OOF của dlrel ở v5.28.0
