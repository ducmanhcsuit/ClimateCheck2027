"""Notebook 16 · factorial: 16 tập con của bốn họ cross-encoder trong thứ hạng của cấu hình chính (mlft_full).

Chỉ dùng CPU, đọc cùng bảng feature như notebook 15. Chỉ đọc kết quả, không chọn cấu hình."""
from .extra import main

STAGES = ("config", "source_config", "fac_config", "source_inputs", "data", "source_table", "fac_table", "source_experiments", "fac_rule", "source_export")
BORROWED = ("checks", "experiments", "imports", "mt2", "pool", "views")  # stage chỉ lấy hàm (source_inputs.borrow), không chạy phần thân
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json")


def summary(work):
    """Ô kết quả: mốc mlft_full có khớp lượt đã ghi bảng feature không, rồi các dòng quy tắc."""
    from pathlib import Path
    log = Path(work) / "logs" / "rerank-run_factorial.log"
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.startswith(("MỐC ", "QUY TẮC ", "MÔ TẢ ")):
            print(line)


if __name__ == "__main__":
    main(STAGES)
