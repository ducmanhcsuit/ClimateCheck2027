# ---------- "rel27", "rel27_mix": xếp lại top 20 của mlft_full bằng điểm mức bằng chứng 0-9 của Qwen3.6-27B ----------
# Đăng ký trước trong PROGRESS.md (V36, 2026-12-28).
VERSION = "5.24.1"
REL27_POOL = 20
REL27_LEVEL = 97.5         # hai ứng viên, mỗi bản một CI 97,5%
REL27_MAX_LANG_DROP = .003
REL27_REQUIRE_ALL = True   # False chỉ để thử mã: chấp nhận manifest chấm chưa đủ
SOURCE_ORDER, SOURCE_MAIN, SOURCE_DROPS = [], [], {}  # source_table chỉ dựng mlft_full
