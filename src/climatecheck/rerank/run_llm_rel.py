"""Notebook 09 · llm_rel: LLM chấm mức bằng chứng 0-9 cho top 30, dùng làm feature cho ranker; so với "mlft".

Mô hình chấm phải đạt cổng 400 cặp (stage rel_gate) trước khi chấm bản đủ; không đạt thì dừng ngay ở đầu phiên."""
from .extra import main

STAGES = ("config", "rel_config", "checks", "mlft_checks", "rel_checks", "imports", "data", "views", "rel_gate", "retrieval", "pool", "branches", "scorers", "finetune",
          "mt2", "rel_scores", "features", "rel_features", "twopass", "experiments", "rel_rule", "task2", "export")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json", "llm_gate_pairs.json")

if __name__ == "__main__":
    main(STAGES)
