# Notebook các phiên bản trước

Các tệp này được chuyển nguyên vẹn từ `notebooks/` ngày 20-12-2026 (đã đối chiếu sha256 trước và sau khi chuyển). Không sửa notebook ở đây: chúng là mã đúng như đã chạy và là mốc đối chứng. Các liên kết `../docs/...` nằm **bên trong** notebook vẫn tính theo vị trí cũ.

| Tệp | Phiên bản | Ghi chú |
|---|---|---|
| `climatecheck-2027.ipynb` | v2.1.0 | **Mốc đối chứng** V2.1.0-baseline, submission 1094812, điểm 0.3742 |
| `climatecheck-2027-ablation.ipynb` | v2.2.0 | Ablation quanh v2.1 |
| `ClimateCheck2027_V3_1_LAERV.ipynb` | — | Rescore lại top 10 của V2, submission 1094139 |
| `climatecheck-2027-eda.ipynb` | — | Khám phá dữ liệu |
| `climatecheck-2027-v3.ipynb` | v3.0.0 | Build từ `v3_src/` |
| `climatecheck-2027-v4.ipynb` | v4.0.0 | Phiên A–D |
| `climatecheck-2027-v4-1.ipynb` | v4.1.0 | Thêm LLM gán nhãn Task 2 |
| `climatecheck-2027-v4-2.ipynb` | v4.2.1 | Thêm `qwenft` |
| `climatecheck-2027-v4-3.ipynb` | v4.3.0 | Ablation bỏ prior |
| `climatecheck-2027-v4-4.ipynb` | v4.4.0 | **Mốc của V5**: pool jina, đã chạy Kaggle |
| `climatecheck-2027-v4-4-1.ipynb` | v4.4.1 | v4.4.0 + sửa lỗi nạp model + `v4_ens_llm`, `qwenft`. Build từ `v4_src/`. Chưa chạy Kaggle |
| `v3_src/`, `v4_src/` | | Mã nguồn từng stage và mock-test. `v4_src/offline/` vẫn được các script trong `scripts/paper/` và `scripts/dense_trial/` dùng |

Phần rerank của V5 (`src/climatecheck/rerank/stages/`) tách từ `v4_src/` bản v4.4.1.
