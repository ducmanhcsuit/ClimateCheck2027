# ---------- "bi": mỗi dòng (claim, bài) có thêm điểm của cùng bài ở dòng ngôn ngữ kia; một thứ hạng cho mỗi claim_id ----------
# Đăng ký trước trong PROGRESS.md (V46, 2026-12-31).
VERSION = "5.41.0"
BI_BASE, BI_BASE_LANG, BI_REFERENCE, BI_TOLERANCE = "dlrel3", "de", .4831, .0005  # mốc: thứ hạng DE của dlrel3, đang nộp cho cả hai ngôn ngữ
BI_BASE_RANKING = ""   # đường dẫn rel27_ranking.json của v5.31.0
BI_MIN_GAIN, BI_LEVEL = .003, 95.
