# ---------- "dl4": thêm 8 cột từ xác suất bốn lớp của notebook 33 vào ranker của dlrel3; chỉ xét thứ hạng DE ----------
# Đăng ký trước trong PROGRESS.md (V47, 2026-12-31).
VERSION = "5.43.0"
DL4_SEEDS = (27, 127)
DL4_BASE, DL4_LANG, DL4_REFERENCE, DL4_TOLERANCE = "dlrel3", "de", .4831, .0005
DL4_MIN_GAIN, DL4_LEVEL = .003, 95.
