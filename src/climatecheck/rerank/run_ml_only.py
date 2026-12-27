"""Notebook 12 · ml_only: lặp lại trên E4 ablation 4 cột MiniLM của bản dịch thứ hai (L29). Chỉ đọc kết quả, không chọn cấu hình."""
from .extra import main

STAGES = ("config", "mlonly_config", "checks", "mlft_checks", "imports", "data", "views", "retrieval", "pool", "branches", "scorers", "finetune",
          "mt2", "features", "twopass", "experiments", "mlonly_rule", "task2", "export")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json")

if __name__ == "__main__":
    main(STAGES)
