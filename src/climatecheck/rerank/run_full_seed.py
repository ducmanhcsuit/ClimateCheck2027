"""Notebook 14 · full_seed: lặp lại mức tăng của "mlft_full" so với "mlft" với hai seed tinh chỉnh khác. Kiểm tra độ ổn định, không chọn cấu hình."""
from .extra import main

STAGES = ("config", "seed_config", "fullseed_config", "checks", "mlft_checks", "imports", "data", "views", "retrieval", "pool", "branches", "scorers",
          "finetune", "seed_scores", "mt2", "features", "seed_features", "twopass", "experiments", "seed_rule", "paired_t1", "fullseed_rule", "task2", "export")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json")

if __name__ == "__main__":
    main(STAGES)
