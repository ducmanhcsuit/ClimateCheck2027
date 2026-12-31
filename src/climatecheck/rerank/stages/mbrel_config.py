# ---------- "mbrel": thêm điểm ModernBERT-large tinh chỉnh (notebook 29) vào nền ----------
# Đăng ký trước trong PROGRESS.md (V41, 2026-12-30). Nền là dlrel3 nếu V40 qua mức để nộp, nếu không thì dlrel.
VERSION = "5.33.0"
MBREL_BASE = "dlrel3"  # V40 qua mức để nộp; đặt trước khi có điểm của notebook 29
MBREL_BASE_REFERENCE = {"ar": .4503, "de": .4831}  # T1 OOF của dlrel3 ở v5.31.0
MBREL_MIN_GAIN = .003
NEW_NAME = "mbrel"  # tên bốn cột và tên file điểm; dlhard dùng lại cùng bảng và quy tắc
