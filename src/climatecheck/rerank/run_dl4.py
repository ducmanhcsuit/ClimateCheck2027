"""V47 `dl4`, phần Task 1: thêm xác suất bốn lớp (notebook 33) vào ranker của dlrel3, chỉ dùng CPU. Đăng ký trước: PROGRESS.md, 2026-12-31."""
from ..labeling.rel_blend import read_pairs  # noqa: F401
from .extra import main
from .run_mbrel import BORROWED, DATA_FILES, summary  # noqa: F401

STAGES = ("config", "source_config", "rel27_config", "dlrel_config", "dlrel3_config", "dl4_config", "source_inputs", "data", "source_table", "rel27_table", "dlrel3_table",
          "dl4_table", "source_experiments", "dl4_rule", "source_export")

if __name__ == "__main__":
    main(STAGES)
