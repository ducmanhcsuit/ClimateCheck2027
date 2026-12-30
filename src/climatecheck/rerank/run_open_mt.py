"""Notebook 20 · open_mt: ml_only với bản dịch của mô hình mở (Index-Translate-9B) thay cho bản dịch Claude. Đăng ký trước: PROGRESS.md, 2026-12-28."""
from .extra import main

STAGES = ("config", "open_config", "checks", "mlft_checks", "imports", "data", "views", "retrieval", "pool", "branches", "scorers", "finetune",
          "mt2", "features", "open_scores", "twopass", "experiments", "paired_t1", "open_rule", "task2", "export")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json", "claims_ar_open.json", "claims_de_open.json")

if __name__ == "__main__":
    main(STAGES)
