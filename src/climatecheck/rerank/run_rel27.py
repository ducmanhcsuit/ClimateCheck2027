"""Notebook 22 · rel27, chỉ dùng CPU: dựng lại thứ hạng mlft_full từ bảng feature của notebook 08 phiên D.

Chưa gắn điểm của notebook 23: xuất danh sách top 20 cần chấm. Đã gắn: xếp lại bằng điểm đó và áp quy tắc nhận."""
from ..labeling.rel_blend import read_pairs  # noqa: F401  để notebook mang theo module mà các stage rel27_* dùng
from .extra import main

STAGES = ("config", "source_config", "rel27_config", "source_inputs", "data", "source_table", "rel27_table", "source_experiments", "rel27_rule", "source_export")
BORROWED = ("checks", "experiments", "imports", "mt2", "pool", "scorers", "views")  # stage chỉ lấy hàm (source_inputs.borrow), không chạy phần thân
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json")


def summary(work):
    """Ô kết quả: mốc mlft_full có khớp lượt đã ghi bảng feature không, rồi các dòng quy tắc."""
    from pathlib import Path
    for log in sorted((Path(work) / "logs").glob("rerank-run_*.log")):
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.startswith(("MỐC ", "QUY TẮC ", "MÔ TẢ ", "XONG")):
                print(line)


if __name__ == "__main__":
    main(STAGES)
