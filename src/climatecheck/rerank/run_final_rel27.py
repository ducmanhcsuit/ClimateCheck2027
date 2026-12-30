"""Notebook 24 · final_rel27: thứ hạng do notebook 22 chọn (V36), nhãn Task 2 từ stack dùng q27c. Đăng ký trước: PROGRESS.md, 2026-12-28."""
from ..labeling.rel_blend import read_pairs  # noqa: F401  để notebook mang theo module mà stage rel27_final_inputs dùng
from .extra import main

STAGES = ("config", "t2new_config", "rel27_final_config", "checks", "mlft_checks", "t2new_inputs", "rel27_final_inputs", "imports", "data", "views", "retrieval", "pool", "branches",
          "scorers", "finetune", "mt2", "features", "twopass", "experiments", "task2", "t2new_labels", "rel27_final", "export")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json", "t2_q9.json")

if __name__ == "__main__":
    main(STAGES)
