"""Notebook 15 · source_ablation: bỏ lần lượt tín hiệu từ vựng, dense, claim gốc và bản dịch khỏi thứ hạng của cấu hình chính (mlft_full).

Chỉ dùng CPU: đọc bảng feature mà notebook 08 đã xuất (v5_store/features.parquet) rồi học lại ranker. Chỉ đọc kết quả, không chọn cấu hình."""
from .extra import main

STAGES = ("config", "source_config", "source_inputs", "data", "source_table", "source_experiments", "paired_t1", "source_rule", "source_export")
BORROWED = ("checks", "experiments", "imports", "mt2", "pool", "views")  # stage chỉ lấy hàm (source_inputs.borrow), không chạy phần thân
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json")


def summary(work):
    """Ô kết quả: mốc mlft_full có khớp lượt đã ghi bảng feature không, rồi các dòng quy tắc."""
    from pathlib import Path
    log = Path(work) / "logs" / "rerank-run_source_ablation.log"
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.startswith(("MỐC ", "QUY TẮC ", "MÔ TẢ ")):
            print(line)


if __name__ == "__main__":
    main(STAGES)
