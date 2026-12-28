"""Notebook 19 · mlft_neg: tinh chỉnh MiniLM với negative lấy ở vùng hạng khác (deep, top), mỗi vùng hai seed. Đăng ký trước: PROGRESS.md, 2026-12-28."""
from .extra import main

STAGES = ("config", "neg_config", "checks", "mlft_checks", "imports", "data", "views", "retrieval", "pool", "branches", "scorers", "finetune", "neg_scores",
          "mt2", "features", "neg_features", "twopass", "experiments", "paired_t1", "neg_rule", "task2", "export")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json")

if __name__ == "__main__":
    main(STAGES)
