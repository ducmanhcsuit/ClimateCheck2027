# Notebook V5

Hai mươi tám notebook độc lập (chín của pipeline, mười chín lượt riêng 09–27), mỗi cái là một tệp `.ipynb` tự chứa mã: tải lên Kaggle, gắn Input, **Save & Run All**.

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
| [`17_exp_t2_llm_large`](17_exp_t2_llm_large.ipynb) | Thí nghiệm `q27c`: Qwen3.6-27B chấm lại các cặp của bộ gán nhãn Task 2, chỉ xuất xác suất | 00 | GPU |
| [`18_exp_t2_nli_large`](18_exp_t2_nli_large.ipynb) | Thí nghiệm `dlft`: tinh chỉnh DeBERTa-v3-large theo 5 fold làm feature cho Task 2, chỉ xuất xác suất | 00 | GPU |
| [`19_exp_mlft_neg`](19_exp_mlft_neg.ipynb) | Thí nghiệm `mlft_neg`: tinh chỉnh MiniLM với negative lấy ở vùng hạng sâu hoặc ở đầu danh sách | 00–06, 08 (phiên D) | GPU |
| [`20_exp_open_mt`](20_exp_open_mt.ipynb) | Thí nghiệm `open_mt`: 4 cột MiniLM chấm trên bản dịch của mô hình mở Index-Translate-9B | 00–06, 08 (phiên D) | GPU |
| [`21_exp_final_t2`](21_exp_final_t2.ipynb) | Lượt `final_t2`: thứ hạng `final_full`, nhãn Task 2 dùng Qwen3.6-27B và DeBERTa-v3-large | 00–06, 08 (phiên D), 17, 18 | GPU |
| [`22_exp_rel27_rank`](22_exp_rel27_rank.ipynb) | Thí nghiệm `rel27`: lượt một xuất danh sách top 20 của `mlft_full`, lượt hai xếp lại bằng điểm của notebook 23 và áp quy tắc nhận | 00, output `08` của phiên D; lượt hai thêm 22 (lượt một), 23 | CPU |
| [`23_exp_rel27_score`](23_exp_rel27_score.ipynb) | Thí nghiệm `rel27`: Qwen3.6-27B chấm mức bằng chứng 0–9 cho danh sách đó, có điểm dừng giữa kỳ | 00, 17, 22 (lượt một) | GPU |
| [`24_exp_final_rel27`](24_exp_final_rel27.ipynb) | Lượt `final_rel27`: thứ hạng do notebook 22 chọn, nhãn Task 2 dùng Qwen3.6-27B | 00–06, 08 (phiên D), 17, 18, 22 (lượt hai), 23 (nửa B) | GPU |
| [`25_exp_dlrel_score`](25_exp_dlrel_score.ipynb) | Thí nghiệm `dlrel`: tinh chỉnh DeBERTa-v3-large để chấm mức liên quan cho top 20 (Task 1) | 00, 08 (phiên D), 22 (lượt một) | GPU |
| [`26_exp_dlrel_rule`](26_exp_dlrel_rule.ipynb) | Thí nghiệm `dlrel`: thêm điểm đó vào ranker của `rel27` và áp quy tắc nhận | 00, 08 (phiên D), 22 (lượt một), 23, 25 | CPU |
| [`27_exp_srn27_score`](27_exp_srn27_score.ipynb) | Thí nghiệm `srn27`: xác suất S/R/NEI của Qwen3.6-27B cho top 15 của claim train (Task 1) | 00, 17, 22 (lượt một) | GPU |
| [`28_exp_final_cpu`](28_exp_final_cpu.ipynb) | Gói nộp cho thứ hạng của notebook 26 (`final_dlrel`), không cần GPU: truy hồi dựng lại từ bảng feature, điểm lấy từ cache | 00–06, 17, 18, 23 (nửa B), 24, 26 | CPU |
| [`29_exp_mbrel_score`](29_exp_mbrel_score.ipynb) | Như notebook 25 nhưng tinh chỉnh ModernBERT-large, chấm top 20 cho Task 1 (V41) | 00, 08 (phiên D), 22 | T4 x2, ≈ 4 giờ (ước lượng) |
| [`30_exp_dlhard_score`](30_exp_dlhard_score.ipynb) | Như notebook 25 nhưng negative chưa nhãn lấy trong top 20 của claim (V42) | 00, 08 (phiên D), 22 | T4 x2, ≈ 4 giờ (ước lượng) |
| [`31_exp_lw27_score`](31_exp_lw27_score.ipynb) | Qwen3.6-27B xếp cả 20 bài của một claim trong một lượt (V43), hai phần A và B; đã dừng sau phần A | 00, 17, 22 | T4 x2, ≈ 13,5 giờ (ước lượng) |
| [`32_exp_dl50_score`](32_exp_dl50_score.ipynb) | Như notebook 25 nhưng DeBERTa chấm top 50 của mọi claim (V45) | 00, 08 (phiên D), `dl50_pairs.json` | T4 x2, ≈ 4,5 giờ (ước lượng) |
| [`33_exp_dl4_score`](33_exp_dl4_score.ipynb) | DeBERTa học bốn lớp (S, R, NEI, chưa chấm) cho cả hai task, hai seed (V47) | 00, 08 (phiên D), 22 | T4 x2, 3,6 giờ (seed 27); seed 127 phải chạy lại một fold |
| [`34_exp_gm31_score`](34_exp_gm31_score.ipynb) | Gemma 4 31B chấm mức bằng chứng 0–9 cho top 20 của claim DE (V51), hai nửa A và B; không đạt | 00, 22 | T4 x2, 4,5 giờ mỗi nửa |

Hướng dẫn chạy từng bước: [`docs/experiments/v5_notebooks.md`](../docs/experiments/v5_notebooks.md).

**Không sửa mã trong notebook.** Sửa ở `src/climatecheck/`, rồi sinh lại:

```bash
python scripts/build_notebooks.py          # ghi lại mọi notebook
python scripts/build_notebooks.py --check  # chỉ kiểm tra notebook có khớp mã nguồn
```

Notebook các phiên bản trước nằm ở [`archive/`](archive/README.md).
