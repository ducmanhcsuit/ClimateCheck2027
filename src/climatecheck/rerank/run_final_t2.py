"""Notebook 21 · final_t2: thứ hạng của final_full, nhãn Task 2 từ stack dùng q27c (Qwen3.6-27B) và dlft (DeBERTa-v3-large). Đăng ký trước: PROGRESS.md, 2026-12-28."""
from .extra import main

STAGES = ("config", "t2new_config", "checks", "mlft_checks", "t2new_inputs", "imports", "data", "views", "retrieval", "pool", "branches", "scorers", "finetune",
          "mt2", "features", "twopass", "experiments", "task2", "t2new_labels", "export")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json", "t2_q9.json")

if __name__ == "__main__":
    main(STAGES)
