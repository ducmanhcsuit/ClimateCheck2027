"""Notebook 11 · mlft_seed: lặp lại "mlft" với hai seed tinh chỉnh khác, so với "mt2_de". Kiểm tra độ ổn định, không chọn cấu hình."""
from .extra import main

STAGES = ("config", "seed_config", "checks", "mlft_checks", "imports", "data", "views", "retrieval", "pool", "branches", "scorers", "finetune", "seed_scores",
          "mt2", "features", "seed_features", "twopass", "experiments", "seed_rule", "task2", "export")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json")

if __name__ == "__main__":
    main(STAGES)
