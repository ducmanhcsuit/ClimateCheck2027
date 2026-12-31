"""V40 `dlrel3`: trung bình điểm DeBERTa-v3-large của ba seed trong ranker của dlrel, chỉ dùng CPU. Đăng ký trước: PROGRESS.md, 2026-12-30."""
from ..labeling.rel_blend import read_pairs  # noqa: F401  để notebook mang theo module mà các stage rel27_* và dlrel_* dùng
from .extra import main
from .run_rel27 import summary  # noqa: F401

STAGES = ("config", "source_config", "rel27_config", "dlrel_config", "dlrel3_config", "source_inputs", "data", "source_table", "rel27_table", "dlrel3_table",
          "source_experiments", "dlrel3_rule", "source_export")
BORROWED = ("checks", "experiments", "imports", "mt2", "pool", "scorers", "views")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json")

if __name__ == "__main__":
    main(STAGES)
