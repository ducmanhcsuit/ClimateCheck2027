# ---------- "fac_*": giai thừa 2^4 trên bốn họ cross-encoder của mlft_full ----------
# Đăng ký trước trong PROGRESS.md (2026-12-27). Chỉ để viết paper, không dùng để chọn cấu hình.
from itertools import combinations

VERSION = "5.18.0"
FAC_FAMILIES = {"minilm": ("minilm_", "mlft_"), "bge": ("bge0_", "bgeft_"), "nli": ("nli0_", "nliFT_"), "qwen": ("qwen4_",)}  # họ: tiền tố cột, chia như ab_*
FAC_LEVEL = 100 - 5 / len(FAC_FAMILIES)


def fac_name(families):
    """Tên cấu hình bật đúng các họ này."""
    on = [f for f in FAC_FAMILIES if f in families]
    return "mlft_full" if len(on) == len(FAC_FAMILIES) else "fac_" + ("_".join(on) or "none")


# Tắt cả, bật một, bật ba (đủ cho bốn phép so chính), rồi mới tới bật hai; hết giờ thì bỏ từ cuối.
FAC_SUBSETS = {fac_name(on): on for size in (0, 1, 3, 2) for on in combinations(FAC_FAMILIES, size)}
FAC_ORDER = list(FAC_SUBSETS)
SOURCE_ORDER, SOURCE_MAIN = [], []  # source_table chỉ dựng mlft_full, các cấu hình fac_* do fac_table thêm
SOURCE_DROPS = {n: " ".join(f for f in FAC_FAMILIES if f not in on) for n, on in FAC_SUBSETS.items()}  # ghi vào manifest: họ bị tắt
