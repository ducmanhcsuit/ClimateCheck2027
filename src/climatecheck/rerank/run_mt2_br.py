"""Notebook 10 · mt2_br: thêm hạng và điểm của 5 nhánh truy hồi chạy trên bản dịch AR thứ hai (retrieval/mt2_branches.py); so với "mlft"."""
from .extra import main

STAGES = ("config", "mt2br_config", "checks", "mlft_checks", "mt2br_checks", "imports", "data", "views", "retrieval", "pool", "branches", "scorers", "finetune",
          "mt2", "features", "mt2br_features", "twopass", "experiments", "mt2br_rule", "task2", "export")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json")

if __name__ == "__main__":
    main(STAGES)
