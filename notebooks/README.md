# Notebook V5

Mười bảy notebook độc lập (chín của pipeline, tám thí nghiệm riêng 09–16), mỗi cái là một tệp `.ipynb` tự chứa mã: tải lên Kaggle, gắn Input, **Save & Run All**.

| Notebook | Việc | Input cần gắn | Máy |
|---|---|---|---|
| [`00_shared_preprocessing`](00_shared_preprocessing.ipynb) | Chuẩn hóa dữ liệu, bản dịch, 5 fold | Dữ liệu cuộc thi, output V4.4 | CPU nếu có sẵn bản dịch |
| [`01_sparse_retrieval`](01_sparse_retrieval.ipynb) | BM25, BM25 từ hiếm, BM25-PRF, SPLADE | 00 | GPU |
| [`02_dense_retrieval`](02_dense_retrieval.ipynb) | e5, jina-v5, Qwen3-Embedding | 00, Dataset vector (nếu có) | GPU |
| [`03_graph_retrieval`](03_graph_retrieval.ipynb) | PageRank trên đồ thị abstract – thực thể | 00, và 01 nếu có | CPU |
| [`04_colbert_retrieval`](04_colbert_retrieval.ipynb) | ColBERTv2, MaxSim toàn corpus | 00 | GPU |
| [`05_generative_retrieval`](05_generative_retrieval.ipynb) | HyDE, nhiều truy vấn, tách mệnh đề | 00, 02 | GPU |
| [`06_candidate_fusion`](06_candidate_fusion.ipynb) | So các nhánh, dựng pool E0–E4 | 00, 01, 02, và 03–05 nếu có | CPU |
| [`07_adaptive_agent`](07_adaptive_agent.ipynb) | LLM quyết định đủ bằng chứng hay tìm thêm (E5) | 00, 01–05, 06 | GPU |
| [`08_rerank_verify_submit`](08_rerank_verify_submit.ipynb) | Rerank, gán nhãn, xuất ZIP | 00, 01–05, 06 (thêm 07 với pool E5), output `08` lần trước hoặc V4.4 | GPU |
| [`09_exp_llm_rel`](09_exp_llm_rel.ipynb) | Thí nghiệm `mlft_rel`: thêm vào `mlft` điểm mức bằng chứng do LLM chấm cho top 30 | 00–06, một output `08` của phiên D hoặc A | GPU |
| [`10_exp_mt2_br`](10_exp_mt2_br.ipynb) | Thí nghiệm `mlft_br`: thêm vào `mlft` 5 nhánh chạy trên bản dịch AR thứ hai | 00–06, một output `08` của phiên D hoặc A | GPU |
| [`11_exp_mlft_seed`](11_exp_mlft_seed.ipynb) | Thí nghiệm `mlft_seed`: lặp lại `mlft` với hai seed tinh chỉnh khác, chỉ kiểm tra độ ổn định | 00–06, một output `08` của phiên D hoặc A | GPU |
| [`12_exp_ml_only`](12_exp_ml_only.ipynb) | Thí nghiệm `ml_only`: lặp lại trên `E4` ablation 4 cột MiniLM của bản dịch thứ hai, chỉ để viết paper | 00–06, một output `08` của phiên D hoặc A | GPU |
| [`13_exp_ablate`](13_exp_ablate.ipynb) | Thí nghiệm `ab_*`: bỏ lần lượt sáu nguồn feature khỏi thứ hạng `mlft_full`, để có bảng ablation cho paper | 00–06, một output `08` của phiên D | GPU |
| [`14_exp_full_seed`](14_exp_full_seed.ipynb) | Thí nghiệm `full_seed`: lặp lại mức tăng của `mlft_full` với hai seed tinh chỉnh khác, chỉ kiểm tra độ ổn định | 00–06, một output `08` của phiên D | GPU |
| [`15_exp_source_ablation`](15_exp_source_ablation.ipynb) | Thí nghiệm `src_*`: bỏ tín hiệu từ vựng, dense, claim gốc hoặc bản dịch khỏi `mlft_full`, chỉ để viết paper | 00, output `08` của phiên D | CPU |
| [`16_exp_factorial`](16_exp_factorial.ipynb) | Thí nghiệm `fac_*`: 16 tổ hợp bật tắt bốn họ cross-encoder trong `mlft_full`, chỉ để viết paper | 00, output `08` của phiên D | CPU |

Hướng dẫn chạy từng bước: [`docs/experiments/v5_notebooks.md`](../docs/experiments/v5_notebooks.md).

**Không sửa mã trong notebook.** Sửa ở `src/climatecheck/`, rồi sinh lại:

```bash
python scripts/build_notebooks.py          # ghi lại cả 17 notebook
python scripts/build_notebooks.py --check  # chỉ kiểm tra notebook có khớp mã nguồn
```

Notebook các phiên bản trước nằm ở [`archive/`](archive/README.md).
