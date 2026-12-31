"""V41 `mbrel`: thêm điểm ModernBERT-large tinh chỉnh (notebook 29) vào ranker của dlrel hoặc dlrel3, chỉ dùng CPU. Đăng ký trước: PROGRESS.md, 2026-12-30."""
from ..labeling.rel_blend import read_pairs  # noqa: F401
from .extra import main
from .run_rel27 import summary  # noqa: F401

STAGES = ("config", "source_config", "rel27_config", "dlrel_config", "dlrel3_config", "mbrel_config", "source_inputs", "data", "source_table", "rel27_table", "dlrel3_table",
          "mbrel_table", "source_experiments", "mbrel_rule", "source_export")
BORROWED = ("checks", "experiments", "imports", "mt2", "pool", "scorers", "views")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json")

if __name__ == "__main__":
    main(STAGES)
