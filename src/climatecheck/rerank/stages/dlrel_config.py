# ---------- "dlrel": rel27 + điểm bằng chứng của DeBERTa-v3-large tinh chỉnh ----------
# Đăng ký trước trong PROGRESS.md (V37, 2026-12-29).
VERSION = "5.28.0"
DLREL_LEVEL = 95.
DLREL_REFERENCE = {"ar": .4397, "de": .4749}  # T1 OOF của rel27 ở v5.24.1
DLREL_REQUIRE_ALL = True  # False chỉ để thử mã
