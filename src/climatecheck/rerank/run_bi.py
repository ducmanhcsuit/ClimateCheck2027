"""V46 `bi`: ranker của dlrel3 thấy thêm điểm của cùng bài tính từ claim ở ngôn ngữ kia; một thứ hạng cho mỗi claim_id, chỉ dùng CPU. Đăng ký trước: PROGRESS.md, 2026-12-31."""
from ..labeling.rel_blend import read_pairs  # noqa: F401
from .extra import main
from .run_mbrel import BORROWED, DATA_FILES, summary  # noqa: F401

STAGES = ("config", "source_config", "rel27_config", "dlrel_config", "dlrel3_config", "bi_config", "source_inputs", "data", "source_table", "rel27_table", "dlrel3_table",
          "bi_table", "source_experiments", "bi_rule", "source_export")

if __name__ == "__main__":
    main(STAGES)
