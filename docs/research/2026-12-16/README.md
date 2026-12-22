# Tổng hợp nghiên cứu 2026-12-16: kiến trúc mạnh nhất để cải tiến v3

- **Ngày:** 2026-12-16. Còn khoảng 19 ngày đến hạn nộp 2027-01-04 (hạn ghi theo đợt 12-11, chưa kiểm lại).
- **Nguồn:** bốn subagent chạy song song. Mỗi agent đọc paper, model card và leaderboard gốc. Ba agent còn chạy thêm probe trên CPU với dữ liệu thật của phiên 4 (script nằm trong scratchpad, không nằm trong repo).
- **Trạng thái:** mọi mục dưới đây đều ở mức **đề xuất**. Các số có nhãn "probe" đã được đo trên OOF train bằng script ngoài notebook. Chưa mục nào được cài vào `notebooks/archive/v3_src/`.
- **Đợt trước:** [../2026-12-11/README.md](../2026-12-11/README.md). Đợt này không lặp lại nội dung cũ, chỉ ghi các điểm cần sửa (mục 5).

| File | Nội dung |
|---|---|
| [01_first_stage_retrieval.md](01_first_stage_retrieval.md) | Recall của pool: chẩn đoán từng nhánh, embedding mới, query expansion, fusion, fine-tune bi-encoder |
| [02_reranking_architectures.md](02_reranking_architectures.md) | Reranker 2025–2026, tối ưu suy luận trên T4 (vLLM, batch, prefix KV, cache theo cặp), fine-tune và distill |
| [03_ltr_fusion_metric.md](03_ltr_fusion_metric.md) | LTR/stacking với ít query, xử lý unjudged, tối ưu Recall@K + B-pref, giao thức thống kê |
| [04_claim_verification.md](04_claim_verification.md) | Task 2: verifier, hiệu chỉnh macro-F1 e2e, xuyên ngữ, chi phí |

## 1. Mốc so sánh mới: phiên 4 (chưa có trong `PROGRESS.md`)

Mình đã đọc trực tiếp manifest `outputs/manifests/manifest-cc27-v3.0.0-20261215T114613098033Z.json` (view `nllb13`, OOF 5-fold, scheme A, 658 claim có S/R mỗi ngôn ngữ):

| Thí nghiệm | T1 AR | T1 DE | T2 e2e AR | T2 e2e DE |
|---|---:|---:|---:|---:|
| `rrf_v2_qwen` | 0.3119 | 0.3193 | 0.3744 | 0.3889 |
| `ltr_all` | 0.3611 | 0.3880 | 0.4017 | 0.4314 |
| `logreg_all` | 0.3629 | 0.3872 | 0.4054 | 0.4321 |
| `ltr_ft` | 0.3656 | 0.3914 | 0.4045 | 0.4371 |
| `ltr_ft_nliFT` | **0.3658** | **0.3952** | **0.4577** | **0.4926** |

- `nliFT` làm Task 2 OOF tăng khoảng +0.05 ở cả hai ngôn ngữ. Task 1 gần như không đổi.
- Các đề xuất bên dưới đều lấy `ltr_ft_nliFT` làm mốc.
- Điểm Codabench của 12 ZIP phiên 4: chưa biết.

## 2. Những phát hiện quan trọng nhất

1. **Trần recall của pool vẫn là giới hạn lớn nhất, và một phần là do chính cấu hình fusion** (agent 1, probe).
   - `POOL_WEIGHTS` trong `01_config.py` cho `dense_orig` (mE5-base trên claim gốc) trọng số 0.33, cao nhất (mình đã kiểm).
   - Nhánh này chiếm 13.8% slot của pool AR (7.0% ở DE) nhưng chỉ đưa vào 1 cặp gold mỗi ngôn ngữ.
   - `bm25rare` không đưa vào cặp gold nào.
2. **Abstract đã gán nhãn trong train là nguồn ứng viên rẻ** (agent 1, probe).
   - 26–29% cặp gold bị pool@280 bỏ sót nằm trong khoảng 1.9k abstract đã gán nhãn cho claim train khác.
   - Một nhánh BM25 trên tập này làm recall@280 tăng từ 0.649 lên 0.664 (AR) và từ 0.710 lên 0.732 (DE).
   - Đây là khai thác bias pooling của gold. Cách này chỉ dùng dữ liệu train nên hợp lệ, nhưng phải dựng OOF theo fold và nêu rõ trong system paper.
3. **LTR chủ yếu đang học bias của pool gold** (agent 3).
   - `minilm_en__rk` áp đảo feature importance.
   - Một tổ hợp tuyến tính tối ưu trực tiếp T1 gần như chỉ dựa vào MiniLM, mà MiniLM chính là mô hình đã tạo pool gold năm 2025.
   - Hệ quả: feature "khớp pool" có giá trị hơn feature "mạnh trên BEIR". Agent 2 và agent 3 cùng đi đến kết luận này từ hai hướng khác nhau.
4. **Tầng LTR đã gần bão hòa** (agent 3, probe).
   - Neural LTR, regularization, đổi nhãn, đổi loss, feature QPP đều chỉ hòa hoặc giảm.
   - Hai thứ còn dương là ghép LGBM với logreg (+0.0044, có thể là dương giả) và fusion giữa AR và DE của cùng claim (+0.0088, vướng luật, xem mục 4).
5. **Task 2: hiệu chỉnh hiện tại tối ưu sai metric** (agent 4, probe).
   - `11_task2.py` chọn `neutral_bias` trên mọi cặp judged, tối đa macro + weighted, dùng chung cho AR và DE.
   - Khi tối ưu đúng metric e2e (gold ngoài top-10 bị tính là NEI), bias nên đẩy mạnh về phía S/R: +0.015 (AR) và +0.010 (DE) với `nliFT`, không tốn GPU.
   - Ngay cả khi mọi cặp đã truy hồi đều được gán nhãn đúng, e2e cũng chỉ đạt khoảng 0.61 do retrieval giới hạn.
6. **Phần lớn của 8 giờ chấm scorer là lãng phí** (agent 2; số là ước lượng, chưa đo riêng từng scorer).
   - Cache theo shard 32 claim nên mỗi lần đổi pool là phải chấm lại toàn bộ.
   - `QWEN_BATCH=2`, `RANK_BATCH=8` là quá nhỏ (bộ nhớ đỉnh mới 8/15 GB).
   - NLI chạy FP32 khi suy luận (mình đã kiểm `04_views.py`).
   - `bge0_orig` tốn khoảng 1/6 thời gian nhưng gần như không được LTR dùng.
7. **Không cần đổi kiến trúc tổng thể.** Cả bốn agent đều kết luận giữ khung "pool → scorer → LTR → verifier". Các hướng "mạnh nhất trên giấy" bị loại vì không có lợi ở cỡ ≤ 8B hoặc không vừa thời gian còn lại:
   - Reasoning reranker (Rank1, ReasonRank): thua hoặc chỉ ngang bản không reasoning trên BEIR.
   - Neural LTR: không thắng GBDT ở cỡ dữ liệu này.
   - QLoRA LLM verifier: ước lượng 7–25 giờ trên T4.
   - Embedding từ 4B trở lên: ước lượng 12–16 giờ để encode corpus.

## 3. Kế hoạch thống nhất (chạy tuần tự trên một tài khoản)

Nguyên tắc chung:
- Đổi pool là đổi mọi thứ phía sau. Vì vậy **làm cache theo cặp trước**, rồi gộp mọi thay đổi first-stage vào **một bản pool v2**, và chỉ chạy **một phiên chấm đầy đủ**.
- Chọn bằng OOF với paired bootstrap theo `claim_id`, tách AR và DE. Không dùng điểm Codabench để chọn.

### Bước A — CPU, trên cache phiên 4 (1–2 ngày, không tốn GPU)

| # | Việc | Nguồn | Kỳ vọng | File |
|---|---|---|---|---|
| A1 | Hiệu chỉnh Task 2 theo metric e2e: bias S/R riêng, nested CV, riêng từng ngôn ngữ; cho chọn verifier Task 2 độc lập với ranker | 04 ĐX1 | T2 +0.010–0.020 | `11_task2.py`, `01_config.py`, `12_export.py` |
| A2 | Ranker `blend` (LGBM + logreg, cộng z-score trong claim); xác nhận lại với 3 seed | 03 Đ1 | T1 +0.002–0.005 | `10_experiments.py`, `01_config.py` |
| A3 | Ablation scorer từ cache: bỏ `bge0_orig`, giả lập Qwen chỉ chấm top-30/45 | 02 Đ1 | Cắt 1.5–3 giờ GPU mỗi lần chấm | `09_features.py`, `01_config.py` |
| A4 | Lưu ranking top-1000 của từng nhánh; chỉnh lại `POOL_WEIGHTS`/quota theo ngôn ngữ; thêm nhánh abstract train (OOF, kèm unit-test chống rò rỉ giữa các fold) | 01 R1, R2 | recall@280 +0.03–0.04 nếu cộng dồn (chưa đo chung) | `05_retrieval.py`, `06_pool.py` |
| A5 | Hạ tầng: cache theo cặp (claim, doc), ghi thời gian từng scorer, batch theo ngân sách token, NLI fp16, cờ dừng sau `06_pool`; mock-test | 02 Đ2, Đ3 | Phiên chấm đầy đủ ước lượng từ 8 giờ xuống 4.5–5.5 giờ | `07_scorers.py`, `04_views.py`, `08_finetune_oof.py` |
| A6 | Giao thức thống kê cố định; gỡ các biến thể đã hòa hoặc âm (SR/B, `ltr_no_ret`, `extra_trees`, QPP) khỏi hàng đợi | 03 Đ3 | Tránh chọn nhầm | `10_experiments.py` |

### Bước B — GPU ngắn (khoảng 2–3 giờ): chọn pool v2

- Chạy `04`–`06` với nhánh dense mới ở độ dài 512 (jina-embeddings-v5-nano trước, khoảng 0.5 giờ; hoặc Qwen3-Embedding-0.6B trên view EN) và các bản dịch n-best cho BM25. Dừng sau `06_pool`.
- Đo throughput của cách chấm mới ở A5 trên khoảng 200 cặp mỗi scorer.
- Chọn pool v2 trên CPU. Chỉ giữ một nhánh nếu số gold độc quyền trên mỗi slot nó chiếm lớn hơn mật độ gold ở đuôi pool (bài học e5-large: điểm benchmark cao không chắc giúp).

### Bước C — GPU đầy đủ (khoảng 10–11 giờ): pool v2 + scorer mới

- Pool v2 → các scorer hiện có, bỏ những gì A3 cho là thừa, cộng thêm `qwen4_en` (Qwen3-Reranker-4B trên view EN, top-60; 02 Đ4, kỳ vọng T1 +0.003–0.010).
- `bgeft` → `nliL`: DeBERTa-v3-large-mnli-fever-anli-ling-wanli (MIT), fine-tune toàn bộ 5 fold, chỉ chấm cặp judged + top-15 test (04 ĐX2, kỳ vọng T2 +0.015–0.04, khoảng 1–1.5 giờ). Nếu muốn tách rủi ro, `nliL` có thể chạy trong một phiên riêng với `CACHE_IMPORT` trỏ vào phiên 4.
- LTR + hiệu chỉnh A1 → so OOF với `ltr_ft_nliFT` bằng paired bootstrap.

### Bước D — chỉ khi còn quota

- `bgeft` có loss distill phụ từ điểm Qwen đã cache, kèm lọc false negative (02 Đ6).
- Một cross-encoder rẻ "khớp pool" (MiniLM-L6 hoặc mô phỏng BM25 → MiniLM; 02 Đ5, 03 Đ5).
- Một reranker khác kiến trúc làm feature: Querit-Reranker-4B hoặc jina-reranker-v3.5 (02 Đ7).
- mDeBERTa trên claim gốc làm thành viên phụ cho AR (04 ĐX3).
- Fine-tune bi-encoder theo OOF (01 R5).

**Về submission cuối:** đợt 12-11 ghi nhận leaderboard chỉ hiển thị lần nộp cuối (chưa xác minh lại). Vì vậy lần nộp cuối trước hạn phải là cấu hình tốt nhất theo OOF.

Các mức kỳ vọng trong bảng là của từng việc riêng lẻ, **không cộng dồn được**: tăng recall của pool sẽ làm thay đổi lợi ích của mọi tầng phía sau.

## 4. Cần hỏi ban tổ chức trước khi nộp

| Câu hỏi | Liên quan | Mặc định nếu chưa có trả lời |
|---|---|---|
| Có được dùng claim của ngôn ngữ kia (cùng `claim_id`) khi xếp hạng cho một ngôn ngữ không? Trang task chỉ ghi "use only the Arabic or German claims as input" và "scored and ranked separately" | 03 Đ2 (+0.0088 OOF) | **Không dùng** |
| Model giấy phép CC BY-NC (jina-embeddings-v5, jina-reranker-v3.5, Bespoke-MiniCheck) có được phép không | 01 R3, 02 Đ7 | Ưu tiên Qwen3-Embedding-0.6B (Apache-2.0) |
| Định nghĩa relevance, chuẩn hóa min(R, K) và quy tắc "gold ngoài top-10 → NEI" của Task 2 trên trang Evaluation | 04 ĐX1, 03 mục 4 | Giữ giả định hiện tại; đọc lại trang Evaluation trước khi chốt bias |

Dùng abstract đã gán nhãn trong train làm nhánh ứng viên (A4) chỉ dùng dữ liệu train nên không cần hỏi, nhưng phải nêu rõ trong system paper.

## 5. Sửa các kết luận của đợt 2026-12-11

- **MLQA bị đọc ngược chiều.** Cặp `ara-eng` là truy vấn tiếng Anh → tài liệu tiếng Ả Rập. Ở chiều đúng `eng-ara`, mE5-base đạt 49.9, không phải 54.2 (01 mục 1.6).
- **Qwen3-Reranker-8B có lợi thật so với 4B:** +1.5 Climate-FEVER, +2.0 SCIDOCS, +2.3 MIRACL-AR trên bảng của paper Querit. Vẫn xếp P3 vì chi phí trên T4 (02 mục 7).
- **Cắt abstract ở 320 token** làm mất phần cuối của khoảng 60% abstract (trung vị 376 token). Nên dùng 512 cho các nhánh mới (01 mục 1.4).
- **Đề xuất "đặt NEI dưới unjudged" hay tối ưu trực tiếp B-pref** đều cho kết quả kém hơn scheme A trong probe. NEI mang tín hiệu "nằm trong pool gold" (03 mục 7).

## 6. Không nên làm (tổng hợp)

- Reasoning reranker (Rank1, ReasonRank, ERank). AWQ/GPTQ để tăng tốc rerank: không nhanh hơn, vì T4 không có kernel Marlin.
- Neural LTR (allRank, SetRank, DASALC). Feature QPP. Early stopping theo T1.
- Embedding từ 4B trở lên để encode toàn corpus. EmbeddingGemma (không hỗ trợ fp16). Query expansion cho nhánh dense.
- QLoRA LLM verifier qua 5 fold. LLM bật thinking. MultiVerS. ModernBERT hay mmBERT thay DeBERTa. Model fact-check nhị phân làm verifier chính.
- Checkpoint `xplainlp/*-climatecheck`, `rausch/*`: vùng xám so với quy tắc.
