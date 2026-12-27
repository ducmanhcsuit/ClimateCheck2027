"""Notebook 13 · ablate: bỏ lần lượt từng nguồn feature khỏi thứ hạng của cấu hình chính (mlft_full). Chỉ đọc kết quả, không chọn cấu hình."""
from .extra import main

STAGES = ("config", "ablate_config", "checks", "mlft_checks", "imports", "data", "views", "retrieval", "pool", "branches", "scorers", "finetune",
          "mt2", "features", "ablate_features", "twopass", "experiments", "paired_t1", "ablate_rule", "task2", "export")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json")

if __name__ == "__main__":
    main(STAGES)
