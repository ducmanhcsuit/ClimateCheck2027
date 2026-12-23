# Nghiên cứu 2026-12-16: First-stage retrieval xuyên ngữ, nâng trần recall của pool

- **Ngày:** 2026-12-16.
- **Phạm vi:** tầng truy hồi đầu (`notebooks/archive/v3_src/04_views.py`, `05_retrieval.py`, `06_pool.py`) cho claim DE / AR-Levantine → 394,269 abstract tiếng Anh.
- **Quan hệ với đợt trước:** đọc tiếp [2026-12-11/02_crosslingual_first_stage_retrieval.md](../2026-12-11/02_crosslingual_first_stage_retrieval.md). File này không lặp lại XOR-TyDi, MKQA, NLLB FLORES, TARJAMAT, HyDE/Query2doc gốc, Bruch et al.; chỉ nhắc lại khi cần so sánh. Mục 1.5 **sửa một kết luận** của đợt trước.
- **Trạng thái mọi đề xuất:** **đề xuất**. Riêng các phân tích ở mục 1 là **đã chạy local trên CPU** với dữ liệu train và output phiên Kaggle ngày 15-12 (`outputs/results (1)/`). Đây là mô phỏng trên train theo fold, chưa phải kết quả end-to-end, chưa nộp.
- **Ký hiệu nguồn số liệu:**
  - **[Đ]** mình đọc trực tiếp từ nguồn gốc (paper, model card, file JSON kết quả MTEB, mã nguồn).
  - **[G]** lấy gián tiếp (bản tóm tắt của công cụ tìm kiếm, abstract), chưa đọc bảng gốc.
  - **[ĐO]** mình tự tính trên dữ liệu trong repo.
  - **[ƯL]** ước lượng, chưa đo.

---

## 0. Tóm tắt

1. **Phần lớn thất thoát nằm ở cách gộp, không chỉ ở model.** Trong pool@280 hiện tại, nhánh `dense_orig` (mE5-base trên claim gốc) chiếm riêng 13.8% số slot của AR và 7.0% của DE, nhưng chỉ đóng góp **1 cặp gold duy nhất** cho mỗi ngôn ngữ trên toàn bộ train [ĐO]. Nhánh `bm25rare` chiếm 1.7–1.9% slot và không đóng góp cặp gold riêng nào. Thế nhưng `dense_orig` lại đang có trọng số RRF cao nhất (0.33).
2. **Có một nguồn recall rẻ chưa được dùng: các abstract đã được gán nhãn trong train.** 31% cặp Supports/Refutes của một claim nằm trong tập khoảng 1.9k abstract được gán nhãn cho claim ở các fold khác. Tập này chỉ bằng 0.5% corpus. Trong số gold mà pool@280 bỏ sót, 26% (AR) và 29% (DE) nằm trong tập đó [ĐO]. Mô phỏng một nhánh BM25 chỉ chạy trên tập này, lấy top-20 thay cho đuôi pool và giữ cỡ pool 280: recall@280 tăng **+0.016 (AR) / +0.022 (DE)** [ĐO].
3. **Sửa kết luận của đợt trước về MLQA:** cặp `ara-eng` trong MTEB là context tiếng Ả Rập với câu hỏi tiếng Anh, tức **ngược chiều** với bài toán của ta. Chiều đúng là `eng-ara`. Ở chiều này mE5-base chỉ đạt 49.9 (đợt trước ghi 54.2) [Đ, mã nguồn MTEB và loader MLQA].
4. **Model mới đáng chú ý nhất cho nhánh claim gốc là `jina-embeddings-v5-text` (tháng 2-2026).** Trên Belebele, chiều truy vấn Levantine (`apc_Arab`) → đoạn văn tiếng Anh:

   | Model | nDCG@10 |
   |---|---:|
   | mE5-base | 70.7 |
   | Qwen3-Embedding-0.6B | 79.9 |
   | jina-v5-nano (239M) | 89.3 |
   | jina-v5-small | 90.0 |
   | Qwen3-Embedding-4B | 91.3 |

   Trên ClimateFEVER, jina-v5-small đạt 41.5 và nano 39.6, gần Qwen3-0.6B (42.1) [Đ, MTEB results]. Nhược điểm: giấy phép CC-BY-NC-4.0, và chưa ai kiểm tra fp16 trên T4.
5. **EmbeddingGemma-300M không hợp với T4 và miền này.** Model card ghi "activations do not support float16", nên trên T4 phải chạy fp32. ClimateFEVER chỉ đạt 26.7 [Đ].
6. **Harrier-OSS-v1 (Microsoft, MIT, tháng 4-2026):** bản 0.6B cho MMTEB 69.0, nhưng ClimateFEVER-HN chỉ 31.5 và AR xuyên ngữ ngang Qwen3-0.6B [Đ]. Không hơn Qwen3-0.6B/jina-v5 ở bài toán của ta.
7. **Model 4B trở lên không encode nổi toàn corpus trong ngân sách.** Mình hiệu chỉnh thời gian theo log thật của pipeline. Qwen3-Embedding-0.6B cần khoảng 1.2–2 giờ trên 2×T4. Qwen3-Embedding-4B cần khoảng 12–16 giờ [ƯL]. Bản 4B/8B, KaLM-12B, Harrier-27B và nemotron-8B đều loại.
8. **Query expansion bằng LLM có bằng chứng 2026 về recall sâu, nhưng chỉ khi dùng đúng cách.** Expandorini (SIGIR-AP 2026) với BM25 trên 7 tập BEIR: R@1k trung bình tăng từ 0.693 lên 0.767–0.779 với Qwen2.5-7B (MuGI, LameR, ThinkQE, ADORE) [Đ].
   - Viết thành đoạn văn tốt hơn hẳn liệt kê từ khóa, mà view `llm_kw` hiện tại lại dùng dạng từ khóa.
   - Đưa top-5 kết quả BM25 vào làm ngữ cảnh giúp nhiều.
   - Với model 0.5B, 63% số tổ hợp không vượt BM25.
   - Cảnh báo "knowledge leakage" (ACL Findings 2025): QE chỉ giúp khi văn bản sinh chứa đúng bằng chứng gold.
9. **Fine-tune bi-encoder có bằng chứng tốt trong bài toán gần nhất.** Đó là CheckThat! 2025 Task 4b: tweet → bài khoa học, khoảng 12.9k cặp. Với e5-large, MRR@5 tăng 0.518 → 0.602, thêm một hard negative từ BM25 lên 0.617 [Đ]. Với base 7B đã mạnh, LoRA chỉ thêm khoảng 1–2 điểm. Ở dự án này có một bẫy riêng: **AR, DE và bản dịch EN là cùng một claim**. Nếu chúng nằm chung batch thì sinh in-batch false negative. Ngoài ra pool train phải dựng OOF, tức 5 model và 5 lần encode lại corpus.
10. **Mọi thay đổi pool đều buộc chấm lại toàn bộ scorer** (`07_scorers` mất khoảng 7.8 giờ). Vì vậy nên gộp mọi thay đổi first-stage thành **một bản pool v2**, chọn trên OOF train bằng CPU/GPU rẻ trước, rồi mới chạy một phiên chấm đầy đủ.

**Top-3 đề xuất** (chi tiết ở mục 7):
- (R1) Lưu ranking các nhánh và chỉnh lại fusion theo ngôn ngữ: bỏ hoặc hạ `dense_orig` và `bm25rare` trong pool, nhưng vẫn giữ chúng làm feature.
- (R2) Thêm nhánh "abstract đã gán nhãn trong train", dựng OOF theo fold.
- (R3) Thêm nhánh dense đời mới: jina-v5-nano/small trên claim gốc và bản EN, hoặc Qwen3-Embedding-0.6B trên bản EN, với độ dài 512 token.

---

## 1. Chẩn đoán mới từ dữ liệu của dự án

Nguồn dữ liệu:
- Manifest `outputs/results (1)/submissions/manifest-cc27-v3.0.0-20261215T114613098033Z.json`.
- `v3_store/features.parquet` (535,360 cặp claim–abstract của pool).
- `data/raw/claims/{ar,de}/train.parquet`, corpus `data/raw/publications`, bản dịch `nllb13` trong `cc27-cache`.

Kiểm tra ánh xạ: 2,468/2,468 dòng `y_A==2` khớp nhãn S/R của train, và fold mình tái tạo bằng `random.Random(27)` khớp cột `fold`. Recall pool tính lại được 0.6489 / 0.7101, khớp đúng manifest.

### 1.1 Recall@600 của từng nhánh (scheme A, train) [Đ, manifest]

| Nhánh | AR | DE |
|---|---:|---:|
| `bm25_nllb13` | 0.689 | 0.740 |
| `dense_nllb13` (mE5-base, bản dịch) | 0.674 | 0.688 |
| `dense_orig` (mE5-base, claim gốc) | **0.277** | 0.492 |
| `bm25rare_nllb13` | 0.393 | 0.419 |
| Pool sau RRF @280 / @600 | 0.649 / 0.738 | 0.710 / 0.795 |

- Riêng BM25 ở độ sâu 600 đã cao hơn pool@280. Như vậy recall vẫn nằm ở hạng sâu của hai nhánh mạnh.
- Ở AR, `dense_orig` thấp hơn bản dịch 2.4 lần. Mức này lớn hơn nhiều so với các benchmark sạch (mục 2.2).

### 1.2 Slot "độc quyền" của từng nhánh trong pool@280 [ĐO]

"Slot độc quyền" là abstract trong pool chỉ xuất hiện ở top-600 của đúng một nhánh. "Gold độc quyền" là cặp S/R sẽ mất khỏi pool nếu bỏ nhánh đó.

| Nhánh | AR: slot độc quyền | AR: gold độc quyền | DE: slot độc quyền | DE: gold độc quyền |
|---|---:|---:|---:|---:|
| `bm25_nllb13` | 19,755 (9.0%) | 55 | 19,159 (8.8%) | 67 |
| `dense_nllb13` | 14,072 (6.4%) | 46 | 6,731 (3.1%) | 15 |
| `dense_orig` | **30,070 (13.8%)** | **1** | 15,282 (7.0%) | **1** |
| `bm25rare_nllb13` | 4,198 (1.9%) | 0 | 3,716 (1.7%) | 0 |

Để so sánh: mật độ gold ở đuôi pool (từ hạng 280 đến 400 của fusion) khoảng 0.0008 gold/slot với AR và 0.0006 với DE. Con số này suy từ đường cong recall: AR +0.042 trên 120 slot, nhân 1,850 cặp gold, chia 780 × 120 slot. Slot độc quyền của `dense_orig` chỉ đạt khoảng 0.00003 gold/slot, kém đuôi pool khoảng 25 lần.

**Hàm ý:** đưa khoảng 38 slot/claim (AR) và 20 slot/claim (DE) từ `dense_orig` sang hạng sâu của BM25/dense-EN sẽ tăng recall@280 khoảng +0.013 (AR) và +0.006 (DE) [ƯL, tính theo mật độ đuôi]. Thay đổi này chỉ tốn CPU, và điểm `dense_orig` vẫn tính được làm feature cho ranker.

### 1.3 Abstract đã gán nhãn trong train là nguồn recall rẻ [ĐO]

- Train có 780 claim, 3,023 cặp được gán nhãn, nhưng chỉ 2,382 abstract duy nhất; 1,548 abstract có nhãn S/R. AR và DE là cùng một tập claim (EDA: `parallel_train: true`).
- Chia 5 fold theo `claim_id` giống pipeline. Với claim ở fold f, xét tập abstract đã được gán nhãn cho claim ở các fold khác, khoảng 1.9k abstract:
  - 31% cặp S/R của claim ở fold f nằm trong tập này. 52% claim có ít nhất một cặp như vậy.
  - Trong số gold bị pool@280 bỏ sót, 173/668 (AR, 25.9%) và 161/564 (DE, 28.5%) nằm trong tập này.
- **Mô phỏng:** BM25 đơn giản (k1 = 1.2, b = 0.75, title nhân đôi) trên bản dịch `nllb13`, chỉ tìm trong tập abstract đã gán nhãn của các fold khác. Lấy top-k thay cho phần đuôi pool, giữ cỡ pool đúng 280:

| k | AR: gold mới / slot mới | AR recall@280 | DE: gold mới / slot mới | DE recall@280 |
|---|---|---:|---|---:|
| 0 (hiện tại) | – | 0.6489 | – | 0.7101 |
| 10 | 22 / 3,292 | 0.6584 | 23 / 3,283 | 0.7199 |
| 20 | 46 / 8,369 | 0.6644 | 52 / 8,412 | 0.7321 |
| 30 | 59 / 14,010 | 0.6658 | 65 / 14,016 | 0.7369 |
| 50 | 81 / 25,884 | 0.6680 | 82 / 25,870 | 0.7346 |

- Mật độ gold của nhánh này ở top-20 đạt 0.0055–0.0062 gold/slot, gấp khoảng 7 lần đuôi pool.
- Đây mới là BM25 thô. Dense trên tập con này nhiều khả năng còn tốt hơn (chưa đo).
- **Giới hạn:**
  - Chưa biết test có cùng phân bố hay không. Nếu claim test được lấy mẫu cùng nguồn với train (cùng corpus, cùng cách dựng pool đánh giá), mức chồng lấn có lẽ tương tự. Nếu không, lợi ích nhỏ hơn.
  - Với claim test, tập con là toàn bộ 2,382 abstract của train, nên lớn hơn một chút so với lúc mô phỏng.
  - Cách làm hợp lệ: chỉ dùng nhãn train như một prior. Không dùng claim tiếng Anh gốc.

### 1.4 Độ dài tài liệu và cắt 320 token [Đ, EDA `outputs/eda/20261210T113848Z/summary.json`]

- Với tokenizer của mE5: trung vị 376 token, p90 562.
- 83% abstract dài hơn 256 token, 47% dài hơn 384, 16% dài hơn 512.
- `DENSE_LENGTH = 320` cắt mất phần cuối, thường là kết luận, của khoảng 60% abstract (nội suy, chưa đếm đúng ở mốc 320).
- AIRwaves (CheckThat! 2025) chia đoạn 510 token có chồng lấn, rồi gộp mean/max (mục 6.1).
- Với nhánh dense mới, nên dùng tối đa 512 token.

### 1.5 BM25 hiện tại chậm

- Log phiên 15-12 ghi `BM25 nllb13: 1912/1912 [20:38]`, tức khoảng 0.65 giây/truy vấn. SQLite FTS5 xử lý biểu thức OR tối đa 64 từ, LIMIT 600.
- Mỗi biến thể truy vấn mới (đa bản dịch, QE) sẽ tốn thêm khoảng 20 phút CPU.
- Thư viện `bm25s` (MIT) báo khoảng 86 truy vấn/giây đơn luồng trên TREC-COVID (171k tài liệu) [Đ, README bm25s].
- Nên dùng bm25s cho các nhánh mới, và giữ FTS5 cho nhánh cũ để không đổi ranking hiện có.

### 1.6 Sửa kết luận đợt 2026-12-11 về MLQA

- Đợt trước ghi "`ara-eng` = nhánh dense trên truy vấn AR gốc, mE5-base 0.542; chiều chưa xác minh".
- Mình đã kiểm:
  - Loader `facebook/mlqa` mở file `test-context-{l1}-question-{l2}.json` cho config `mlqa.{l1}.{l2}`.
  - MTEB đặt tên cặp theo thứ tự (l1, l2).
  - Vậy **`ara-eng` = context tiếng Ả Rập, câu hỏi tiếng Anh**. Chiều của ta (câu hỏi AR → tài liệu EN) là **`eng-ara`**.
- Tương tự với Belebele trong MTEB: subset `X-Y` có corpus ở ngôn ngữ X và câu hỏi ở ngôn ngữ Y. Chiều của ta là `eng_Latn-apc_Arab` [Đ, `mteb/tasks/retrieval/multilingual/belebele_retrieval.py`].
- Bảng ở mục 2.2 dùng đúng chiều này. Kết luận định tính của đợt trước không đổi: AR yếu hơn DE nhiều. Nhưng số của mE5-base thấp hơn đã ghi.

---

## 2. Câu hỏi 1: embedding/retriever mạnh nhất chạy được trên T4

### 2.1 Miền khoa học và claim (nDCG@10, split test) [Đ, file JSON trong `embeddings-benchmark/results`, trích ngày 2026-12-16]

CF = ClimateFEVER; CF-HN = ClimateFEVER HardNegatives. "fp16 T4" là khả năng chạy fp16 trên T4.

| Model | Tham số | Giấy phép | fp16 T4 | SciFact | CF | CF-HN | SCIDOCS | TREC-COVID | NFCorpus |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| multilingual-e5-base (đang dùng) | 278M | MIT | có (đang chạy) | 69.7 | 23.9 | 24.2 | 17.2 | 69.5 | 32.5 |
| Qwen3-Embedding-0.6B | 0.6B | Apache-2.0 | khả năng cao (*) | 69.7 | 42.1 | 43.6 | 24.4 | 90.5 | 36.7 |
| **jina-embeddings-v5-text-small** (02-2026) | 677M | CC-BY-NC-4.0 | chưa kiểm (weight bf16) | 76.5 | 41.5 | 41.8 | 23.0 | 78.5 | 39.8 |
| **jina-embeddings-v5-text-nano** (02-2026) | 239M | CC-BY-NC-4.0 | chưa kiểm | 75.8 | 39.6 | 40.0 | 22.6 | 77.6 | 38.7 |
| harrier-oss-v1-0.6b (04-2026) | 0.6B | MIT | chưa kiểm (Qwen3) | 76.3 | – | 31.5 | 23.4 | 87.0 | 37.2 |
| harrier-oss-v1-270m | 270M | MIT | chưa kiểm | 75.4 | 35.6 | 24.4 | 21.5 | 82.1 | 36.1 |
| EmbeddingGemma-300M | 308M | Gemma (gated) | **không** (card: không hỗ trợ fp16) | 78.7 | 26.7 | 26.7 | 18.4 | 80.3 | 39.2 |
| snowflake-arctic-embed-l-v2.0 | 568M | Apache-2.0 | có | 70.9 | 41.8 | 42.8 | 20.3 | 83.6 | 35.1 |
| gte-multilingual-base | 305M | Apache-2.0 | có | 73.4 | 34.8 | 36.0 | 18.3 | 57.7 | 36.4 |
| granite-embedding-278m-multilingual | 278M | Apache-2.0 | có | 65.8 | 29.5 | 30.4 | 17.7 | 68.6 | 28.9 |
| jina-embeddings-v4 | 3.8B | NC | nặng | 76.1 | 35.1 | 34.6 | 21.5 | 80.4 | 34.4 |
| Qwen3-Embedding-4B | 4B | Apache-2.0 | có, nhưng chậm | 78.3 | 47.4 | 48.5 | 31.4 | 92.9 | 41.1 |
| Qwen3-Embedding-8B | 8B | Apache-2.0 | không vừa thời gian | 78.5 | 47.4 | 49.0 | 32.7 | 95.0 | 41.4 |
| llama-embed-nemotron-8b | 8B | NVIDIA | không vừa | – | – | – | 28.2 | 88.2 | – |
| KaLM-Embedding-Gemma3-12B-2511 | 12B | Tencent/Gemma | không vừa | – | – | – | 24.0 | 84.6 | – |
| opensearch-neural-sparse-doc-v3-gte (sparse) | 133M | Apache-2.0 | có | 72.5 | 31.2 | – | 16.7 | 73.4 | 36.0 |

(*) Pipeline đã chạy Qwen3-Reranker-4B ở fp16 trên chính T4 này mà không lỗi (`qwen4`), nên kiến trúc Qwen3 ở fp16 có tiền lệ trong repo. Với bản embedding vẫn cần kiểm NaN.

Ghi chú:
- Số của sparse lấy từ model card [Đ]. Các số khác lấy từ file kết quả MTEB. Một số file do nhà phát hành tự nộp, nhất là jina-v5 và Harrier.
- Số CF của Harrier-270m (35.6) và CF-HN (24.4) lệch nhau bất thường. Có thể do instruction hoặc revision khác nhau; mình chưa kiểm.
- Bảng tổng hợp truy hồi trong báo cáo jina-v5 [Đ, Table 4], theo thứ tự MTEB-M / MTEB-E / BEIR:

  | Model | MTEB-M | MTEB-E | BEIR |
  |---|---:|---:|---:|
  | Qwen3-0.6B | 64.65 | 61.83 | 55.52 |
  | jina-v5-small | 64.88 | 60.07 | 56.67 |
  | jina-v5-nano | 63.26 | 58.80 | 56.06 |
  | Gemma-300M | 62.49 | 55.69 | 53.69 |
  | Qwen3-4B | 69.60 | 68.46 | 61.58 |

**Đọc bảng cho nhánh EN (bản dịch → abstract):**
- ClimateFEVER là tín hiệu gần nhất. Nhóm Qwen3-0.6B, jina-v5, Arctic-l nằm ở khoảng 40–42, gần gấp đôi mE5-base (24).
- Trên SciFact, jina-v5 và Harrier hơn Qwen3-0.6B khoảng 6–7 điểm.
- Trên TREC-COVID, Qwen3-0.6B vượt hẳn (90.5).
- Chưa có model dưới 1B nào trội trên mọi tập. **Ứng viên thực tế: Qwen3-Embedding-0.6B và jina-v5-small/nano.**

### 2.2 Xuyên ngữ đúng chiều (truy vấn ngôn ngữ X → tài liệu tiếng Anh, nDCG@10) [Đ, MTEB results; chiều đã kiểm ở mục 1.6]

| Model | Belebele eng←eng | eng←**apc** (Levantine Bắc) | eng←arb (MSA) | eng←deu | MLQA eng-eng | eng←ara | eng←deu |
|---|---:|---:|---:|---:|---:|---:|---:|
| mE5-base | 95.8 | **70.7** (−25.1) | 77.7 | 90.8 (−5.0) | 72.9 | **49.9** | 70.2 |
| Qwen3-Embedding-0.6B | 95.9 | 79.9 (−16.0) | 85.3 | 92.0 | 70.6 | 54.1 | 70.7 |
| harrier-oss-v1-0.6b | 96.3 | 79.7 | 84.0 | 92.2 | 70.7 | 54.1 | 71.1 |
| arctic-embed-l-v2.0 | 94.5 | 79.6 | 82.0 | 92.7 | 70.4 | 52.8 | 72.4 |
| BGE-M3 (dense) | 95.6 | 85.1 | 87.8 | 92.8 | 70.7 | 59.5 | 73.9 |
| EmbeddingGemma-300M | 96.4 | 88.7 | 90.5 | 94.2 | 72.8 | 64.7 | 75.6 |
| **jina-v5-nano** | 95.7 | **89.3** (−6.4) | 90.7 | 94.4 | 71.7 | 64.5 | 74.5 |
| **jina-v5-small** | 96.1 | **90.0** (−6.1) | 92.1 | 94.8 (−1.3) | 72.5 | 65.3 | 75.1 |
| Qwen3-Embedding-4B | 96.5 | 91.3 | 92.4 | 95.3 | 75.8 | 69.4 | 78.2 |
| Qwen3-Embedding-8B | 99.4 | 97.1 | 98.1 | 98.9 | 77.3 | 72.2 | 79.2 |

Số trong ngoặc là mức tụt so với eng←eng của cùng model.

Recall@100 trên MLQA eng←ara: mE5-base 85.5; Qwen3-0.6B 86.4; jina-v5-small 92.9; jina-v5-nano 92.2; Qwen3-4B 93.8 [Đ].

**Trả lời "dùng truy vấn gốc hay bản dịch EN":**
- **DE:** model đời mới gần như không mất gì khi dùng truy vấn gốc (jina-v5 chỉ tụt 1.3 điểm). Bản gốc và bản dịch đều dùng được, nên giữ cả hai rồi fuse.
- **AR:** benchmark sạch (Belebele là câu hỏi dịch chuẩn, đoạn văn FLORES) cho thấy model mới thu hẹp mức tụt từ khoảng 25 xuống khoảng 6 điểm. Nhưng trên dữ liệu thật của ta, mE5-base trên AR gốc chỉ đạt recall@600 0.277 so với 0.674 của bản dịch. Mức tụt này lớn hơn nhiều so với dự đoán từ Belebele, do claim mạng xã hội và phương ngữ thật.
- **Kết luận:** bản dịch EN vẫn là trục chính cho AR. Một nhánh AR gốc chỉ đáng giữ nếu đổi sang model xuyên ngữ mạnh (jina-v5 hoặc Qwen3-4B), và phải được chấm bằng thước đo "gold độc quyền / slot" ở mục 1.2 chứ không phải recall của riêng nhánh đó.
- Các nghiên cứu CLIR 2025 cũng không thống nhất. Goworek et al. (2511.19324) khuyên ưu tiên embedding đa ngữ hơn pipeline dịch [G, abstract]. Trên CLEF 2003, BM25 với dịch truy vấn (QT) cho MAP 0.297, BM25 với dịch tài liệu (DT) 0.308, NV-Embed-v2 0.323, mE5-large chỉ 0.181. Tác giả kết luận "the best first-stage retriever depends on the dataset" [Đ, arXiv 2509.14749, Table 2].

### 2.3 Model đã cân nhắc và loại

| Model | Lý do loại |
|---|---|
| EmbeddingGemma-300M | Không chạy fp16. Trên T4 fp32 chậm hơn khoảng 3–5 lần [ƯL]. ClimateFEVER 26.7. Model gated |
| EmbeddingGemma 2 (arXiv 2610.37364, 439M, đa phương thức) | Chỉ đọc qua kết quả tìm kiếm [G]: tăng ở đa ngữ nhưng giảm nhẹ ở tiếng Anh. Kiến trúc Gemma, nhiều khả năng cùng vấn đề fp16. Chưa kiểm |
| Harrier-0.6B/270m | Không hơn Qwen3-0.6B trên ClimateFEVER và AR. Giấy phép MIT là ưu điểm duy nhất |
| NV-Embed-v2, nemotron-8B, KaLM-12B, Harrier-27B, Qwen3-8B | Tham số 7–27B, không encode nổi 394k abstract trong ngân sách (mục 3) |
| jina-v4 | 3.8B, không hơn jina-v5-small trên các tập liên quan |
| F2LLM-1.7B/4B | CF-HN 40.6/43.4, TREC-COVID khoảng 61; không hơn Qwen3-0.6B |

---

## 3. Câu hỏi 2: thời gian encode, dung lượng index và cách giảm

### 3.1 Hiệu chỉnh theo log thật của pipeline

- **Phiên 15-12, chạy từ đầu:** `05_retrieval` mất 2,364 giây. Trong đó BM25 truy vấn chiếm 1,238 giây (từ log tqdm), phần còn lại gồm dựng chỉ mục BM25, encode corpus mE5-base (độ dài 320, batch 24, 2×T4) và tìm FAISS.
- **Phiên 16-12, có cache:** `05_retrieval` mất 1,281 giây, gần như toàn bộ là BM25.
- ⇒ **encode corpus mE5-base trên 2×T4 ≤ khoảng 18 phút** [ĐO gián tiếp]. Con số này đã gồm cả thời gian dựng chỉ mục BM25, nên thời gian encode thật còn ngắn hơn.
- Quy ra chi phí: khoảng 85M tham số non-embedding × khoảng 118M token, tương đương hiệu suất hiệu dụng khoảng 13 TFLOPs trên mỗi T4.

### 3.2 Ước lượng cho từng model (2×T4, fp16 nếu được) [ƯL; nhân theo tham số non-embedding × số token]

| Model | Non-embedding (ước lượng) | Độ dài 320 | Độ dài 512 | Index 394k (fp16) |
|---|---|---|---|---|
| mE5-base (đang dùng) | khoảng 85M | ≤ 18 phút (đo) | khoảng 25 phút | 0.6 GB (768 chiều) |
| jina-v5-nano (EuroBERT-210m) | khoảng 110M | khoảng 20–25 phút | khoảng 30–35 phút; ×3–4 nếu buộc fp32 | 0.6 GB |
| EmbeddingGemma-300M | khoảng 100M, **fp32** | khoảng 1 giờ | khoảng 1.3–1.5 giờ | 0.6 GB |
| Qwen3-Embedding-0.6B / jina-v5-small / Harrier-0.6B | khoảng 440M (28 layer, hidden 1024; 596M − 155M embedding) | khoảng 1.2 giờ | khoảng 1.6–2 giờ | 0.8 GB (1024 chiều) |
| Qwen3-Embedding-4B | khoảng 3.6B (36 layer, hidden 2560) | khoảng 10–12 giờ | khoảng 13–16 giờ | 2 GB (2560 chiều) |

- Thời gian truy vấn không đáng kể: 1,912 truy vấn × 394k bằng một phép nhân ma trận trên GPU hoặc FAISS flat trên CPU.
- Cần đo thật trên một shard 8k abstract trước khi chạy toàn bộ, đúng như đợt trước đã khuyên.
- Ngân sách GPU: Kaggle thường được báo là khoảng 30 giờ/tuần và tối đa 12 giờ/phiên. Mức quota không được Kaggle công bố cố định [G]; người dùng nên xem trang cài đặt tài khoản. Còn khoảng 19 ngày, tức khoảng 2.5 tuần quota, trong khi một lần chấm lại đầy đủ đã tốn khoảng 9–10 giờ. Do đó **Qwen3-Embedding-4B cho toàn corpus không đáng tiền**.

### 3.3 Cách giảm chi phí

- **Index không phải nút thắt:** 394k × 1024 × fp16 chỉ khoảng 0.8 GB. Không cần int8 hay binary.
- **Bằng chứng về nén:**
  - jina-v5: lượng tử nhị phân làm MTEB giảm 1.9 điểm và RTEB giảm 2.5 điểm. Chất lượng "sizable decline" khi cắt dưới 256 chiều [Đ, arXiv 2602.15547, Table 6 và §5.4].
  - EmbeddingGemma: 768 → 256 chiều làm MMTEB giảm từ 61.15 xuống 59.68 [Đ, model card].
  - ⇒ Nếu cần thì dùng MRL 512 chiều. Không xuống dưới 256.
- **Thứ thực sự tốn là số token × số layer.** Có ba nút điều chỉnh:
  1. Độ dài 512 thay cho 320: đắt hơn khoảng 1.3 lần nhưng giữ được phần kết luận (mục 1.4).
  2. Sắp batch theo độ dài, như `encode()` hiện đã làm.
  3. Nếu đắt quá, chỉ encode title + 384 token đầu.
- Chia đoạn (chunking) chỉ đáng làm với khoảng 16% abstract dài hơn 512 token.
- **Lưu vector thành cache hoặc Kaggle Dataset** để mọi phiên sau dùng lại, giống `e5-<key>/` hiện tại.

---

## 4. Câu hỏi 3: kỹ thuật phía truy vấn tốt nhất cho recall sâu

### 4.1 Bằng chứng mới 2025–2026

**Expandorini — Sadeghi & Lin, SIGIR-AP 2026** [Đ, PDF]
- Thiết lập: tái lập 13 phương pháp QE bằng LLM, 22 cấu hình LLM, 25 tập dữ liệu, **chỉ BM25**.
- Tập BEIR (ArguAna, DBpedia, FiQA, NFCorpus, SciFact, TREC-COVID, TREC-News; trung bình macro) với Qwen2.5-7B:

  | Phương pháp | nDCG@10 | R@1k |
  |---|---:|---:|
  | BM25 | 0.416 | 0.693 |
  | Query2doc | 0.456 | 0.765 |
  | MuGI | 0.457 | 0.767 |
  | LameR | 0.478 | 0.771 |
  | ThinkQE | 0.475 | 0.777 |
  | ADORE | 0.482 | 0.779 |

- Các ablation trên TREC DL:
  - Sinh đoạn văn hoặc câu trả lời tốt hơn sinh từ khóa.
  - Thêm top-5 BM25 làm ngữ cảnh tăng nDCG@10 trung bình +0.091 ở 7B.
  - Gộp 5 bản mở rộng tăng thêm +0.008–0.044.
  - Lặp nhiều vòng không giúp ổn định.
  - Trích câu từ top-10 thay cho sinh câu thì **giảm** 0.064 so với BM25.
- Với Qwen2.5-0.5B, 62.8% tổ hợp không vượt BM25.
- Trên RAGgy-dev, mọi cấu hình tăng nDCG@10 nhưng **giảm** R@1k (0.501–0.570 so với 0.574 của BM25).

**Knowledge leakage — Yoon et al., Findings ACL 2025** [G, abstract]
- Trên FEVER, SciFact và AVeriTeC, QE chỉ giúp khi tài liệu giả do LLM sinh chứa câu được bằng chứng gold kéo theo (entail).
- Hàm ý cho ta: claim ClimateCheck lấy từ mạng xã hội. LLM 3–7B trên T4 ít khả năng "biết" abstract gold, nên lợi ích dễ thấp hơn trên BEIR.

**Weller et al., Findings EACL 2024** [G, abstract]
- Tương quan âm mạnh giữa độ mạnh của retriever và lợi ích của expansion: giúp retriever yếu, thường hại retriever mạnh.
- Củng cố khuyến nghị của đợt trước: không đưa văn bản sinh vào nhánh dense mạnh.

**Exp4Fuse — Findings ACL 2025** [G]
- Giữ ranking của truy vấn gốc làm một tuyến riêng, chạy truy vấn mở rộng thành tuyến thứ hai, rồi fuse bằng RRF cải tiến.
- Đúng là kiểu "thêm nhánh, không thay truy vấn".

**Data Fusion of Synthetic Query Variants — Breuer, arXiv 2411.03881** [Đ]
- 10 biến thể truy vấn do GPT-4o sinh, fuse bằng RRF (k = 60) trên BM25.
- Robust04: BPref 0.241 → 0.304; MAP 0.228 → 0.295. Core17: BPref 0.274 → 0.416.
- Tác giả nói nhiều biến thể hơn thì tốt hơn đến một mức, sau đó bị trôi chủ đề. Không chỉ ra số tối ưu (đã thử 3/5/10/100).

**QE cho CLIR — arXiv 2511.19325** [Đ]
- Chỉ dùng BM25, LLM Aya-8B / Gemma-3-4B/12B.
- Lợi ích lớn nhất ở cặp ngôn ngữ có baseline yếu nhất. Gemma-3-4B kém nhất.
- Cặp ngôn ngữ khác hệ chữ vẫn khó.

**Vector PRF — Li et al., TOIS 2023** [G, abstract]
- PRF dạng vector cải thiện dense retriever khi giữ phần lớn trọng số cho truy vấn gốc và chỉ dùng ít tài liệu phản hồi (feedback nông).

**Instruction-aware query:** Qwen3-Embedding và Harrier dùng `Instruct: {task}\nQuery: {query}`; phía tài liệu không có instruction [Đ, model card Harrier]. Qwen3 card ghi bỏ instruction giảm khoảng 1–5% (đợt trước đã trích).

### 4.2 Áp vào ClimateCheck: cái gì giúp recall@280–1000

1. **Nhiều bản dịch làm nhiều truy vấn**, fuse ở mức ranking. Rẻ nhất trong nhóm này, và không có rủi ro hallucination kiểu LLM.
   - NLLB-1.3B, beam 5, trả về 3 bản tốt nhất (`num_return_sequences=3`).
   - Dịch thêm AR theo `arb_Arab` và `ajp_Arab` bên cạnh `apc_Arab`.
   - Bằng chứng gián tiếp: các nghiên cứu fuse biến thể truy vấn ở trên. Chưa có bằng chứng trực tiếp trên Levantine.
2. **QE kiểu LameR/MuGI chỉ cho BM25.** Đưa bản dịch EN và top-5 BM25 (cắt ngắn) vào LLM, sinh 2–3 đoạn khoảng 100 từ dạng "scientific abstract excerpt". Mỗi đoạn tạo một tuyến BM25 riêng, theo kiểu Query2doc: truy vấn lặp 3–5 lần nối với đoạn sinh.
   - LLM: Qwen2.5-7B-Instruct AWQ hoặc Qwen3-4B-Instruct fp16. Không dùng model dưới 3B.
   - View `llm_kw` hiện tại sinh từ khóa, là dạng kém nhất theo Expandorini. Nên đổi sang dạng đoạn văn có ngữ cảnh.
3. **Không** đưa HyDE vào nhánh dense mạnh (Weller et al.; Query2doc làm E5 giảm, đợt trước đã trích).
4. **Instruction cho Qwen3/Harrier:** `Instruct: Given a claim about climate change, retrieve scientific abstracts that support or refute the claim\nQuery: …`.
5. **Vector PRF:** q' = 0.8·q + 0.2·trung bình(top-3) trên nhánh dense EN. Đây là thí nghiệm CPU rẻ khi đã có vector. Kỳ vọng nhỏ.

---

## 5. Câu hỏi 4: fusion nhiều nhánh để tối đa recall@K

### 5.1 Bằng chứng

- **Dữ liệu của ta (mục 1.2):** hai nhánh `bm25_nllb13` và `dense_nllb13` mang gần như toàn bộ gold độc quyền. Thêm nhánh yếu với trọng số cao làm tốn slot.
- **Deep Retrieval, CheckThat! 2025 Task 4b** (hạng 3 test) [Đ, arXiv 2505.23250]:
  - Không fuse theo điểm. Họ lấy hợp của BM25 top-30 và dense top-100 (INF-Retriever-v1, gte-Qwen2-7B fine-tune) rồi rerank.
  - "Increasing BM25 candidates beyond 30 did not help, while increasing dense candidates to 100 gave substantial gains."
  - Baseline Elasticsearch BM25+kNN với RRF (k = 20) cho dev MRR@5 69.35, thấp hơn pipeline chính.
- **Bruch et al. 2023** (đợt trước): fusion lồi (CC) đã tune vượt RRF; RRF nhạy tham số.
- **Breuer 2024:** RRF với 10 biến thể truy vấn đều tăng, nhưng không có số nhánh tối ưu.
- **Không tìm được paper nào xác lập "số nhánh tối ưu".** Thước đo thực dụng là mật độ biên: một nhánh, hoặc một quota, đáng giữ khi **số gold độc quyền / slot của nó lớn hơn mật độ gold ở đuôi pool** (khoảng 0.0006–0.0008 gold/slot hiện nay).

### 5.2 Thiết kế đề xuất cho pool v2

1. **Lưu ranking top-1000 của mọi nhánh** vào cache. Hiện `BRANCHES` chỉ nằm trong bộ nhớ, còn `features.parquet` chỉ giữ ứng viên đã vào pool, nên không tune fusion lại được trên CPU.
2. **Fusion theo ngôn ngữ, chọn bằng CV theo claim:** tune trên 4 fold, đo trên fold còn lại.
   - Không gian tìm kiếm: trọng số RRF từng nhánh (kể cả 0), `RRF_K` ∈ {20, 40, 60}, và quota bắt buộc top-q của từng nhánh.
   - Hàm mục tiêu: recall@280 macro theo claim (scheme A), kèm ràng buộc không làm tăng số claim có recall bằng 0.
3. **Phương án kiểu union** (giống Deep Retrieval): quota cố định cho từng nhánh, ví dụ BM25 top-a, dense-EN top-b, nhánh mới top-c, nhánh tập đã gán nhãn top-20, phần còn lại lấp theo RRF. Chọn a, b, c bằng cách thêm slot theo thứ tự lợi ích biên giảm dần, tính trên OOF.
4. Bỏ `dense_orig` và `bm25rare` khỏi fusion của pool, nhưng **vẫn tính điểm cho mọi cặp trong pool để làm feature LTR**. Tương tự, khi có model xuyên ngữ mạnh thì nhánh AR gốc phải tự chứng minh bằng thước đo ở mục 5.1.

---

## 6. Câu hỏi 5: fine-tune bi-encoder với khoảng 1.5k claim có nhãn

### 6.1 Bằng chứng mới

**AIRwaves, CheckThat! 2025 Task 4b** (hạng 2; tweet → bài khoa học; 12,853 cặp huấn luyện; corpus 7,718 bài) [Đ, arXiv 2509.19509]
- Cấu hình: e5-large-v2, full fine-tune (bài không nói LoRA), MultipleNegativesRankingLoss (scale 20), 2 epoch (sau đó overfit), lr 7e-6, warmup 10%, batch 64. Tài liệu chia đoạn 510 token chồng lấn 50, gộp mean/max.
- Kết quả trên test:

  | Cấu hình | MRR@5 | R@10 |
  |---|---:|---:|
  | Zero-shot | 0.518 | 0.705 |
  | Fine-tune | 0.602 | 0.795 |
  | Fine-tune + 1 hard negative BM25 | 0.617 | 0.806 |

- Hard negative có ý nghĩa thống kê (Wilcoxon p = 0.0012). Batch size 8–64 gần như không đổi kết quả (MRR@5 0.592–0.604).
- Bài không phân tích false negative.

**Deep Retrieval, cùng task** [Đ, arXiv 2505.23250]
- LoRA trên INF-Retriever-v1 (7B): r = 8, α = 32, chỉ q/v ở 8 layer cuối, lr 1e-5, chỉ in-batch negative.
- Precision@30/@100 trên test: 79.88/87.28 → 81.95/89.21. Base càng mạnh thì fine-tune thêm càng ít.

**Lọc false negative**
- Hàm `mine_hard_negatives` của sentence-transformers cài phương pháp TopK-PercPos (95%) của NV-Retriever với `relative_margin=0.05`, `num_negatives ≤ 10`, `sampling_strategy="top"`, và có thể chấm lại bằng cross-encoder [Đ, tài liệu sbert].
- GISTEmbed / `CachedGISTEmbedLoss`: dùng một "guide model" để che các in-batch negative mà guide chấm cao hơn positive [G, mô tả của tác giả].

**LoRA hay full fine-tune:** không tìm thấy so sánh trực tiếp cho embedding với ít dữ liệu. Bằng chứng gián tiếp cho thấy LoRA nhạy learning rate hơn, và lr tối ưu thường cao hơn khoảng 10 lần so với full [G].

### 6.2 Công thức đề xuất cho dự án (chưa cài đặt)

- **Model:**
  - Full fine-tune một model base-size, vừa T4 kể cả optimizer: mE5-base hoặc jina-v5-nano.
  - Hoặc LoRA cho Qwen3-Embedding-0.6B: r = 16, lr khoảng 1e-4. Full fine-tune 0.6B với AdamW cần khoảng 10 GB chỉ cho trạng thái, sát giới hạn T4.
- **Dữ liệu:** 1,850 cặp S/R × 3 dạng truy vấn (AR gốc, DE gốc, EN `nllb13`), khoảng 5.5k cặp.
  - **Hard negative có nhãn sẵn:** 1,173 cặp NEI. Đây là các abstract cùng chủ đề đã được người xác nhận không phải bằng chứng.
  - Thêm 3–5 negative lấy từ hạng 30–200 của pool, lọc bằng `relative_margin = 0.05` trên điểm cross-encoder đã có trong score store (`bge0`/`qwen4`).
- **Bẫy riêng của dự án:**
  1. Ba dạng truy vấn của cùng một claim, cùng các claim chung một abstract gold (394 abstract dùng chung), không được nằm chung batch. Dùng batch sampler không trùng `claim_id` (kiểu `NoDuplicates` theo nhóm) để tránh in-batch false negative.
  2. **Pool train phải dựng OOF:** 5 model (mỗi fold một model) và 5 lần encode lại corpus. Nếu không, recall pool của claim train bị thổi phồng và phân bố feature LTR giữa train và test lệch nhau. Chi phí với model base-size: 5 × (khoảng 10 phút train + khoảng 25 phút encode) ≈ 3 giờ trên 2×T4 [ƯL].
  3. Cách rẻ hơn để quyết có làm hay không: chỉ chạy fold 0, so recall@280 của fold 0 với hiện tại. Nếu tăng ít nhất 0.02 thì mới chạy đủ 5 fold.
- **Huấn luyện:** 1–2 epoch, lr 1e-5 (full), warmup 10%, batch 64–128 (`CachedMultipleNegativesRankingLoss` nếu thiếu VRAM).
- **Rủi ro:** overfit với 780 claim; nhãn thưa (abstract chưa gán nhãn bị coi là negative); pool gold lệch về pipeline năm 2025 (đợt trước đã nêu).

---

## 7. Đề xuất áp dụng

**Nguyên tắc lập kế hoạch:**
- Đổi pool thì phải chấm lại `07_scorers` (khoảng 7.8 giờ) và `08_finetune_oof`. Vì vậy chọn các thay đổi first-stage trên OOF train trước, với thước đo recall@{100, 280, 600}, rồi gộp tất cả vào **một bản pool v2** và chạy một phiên chấm đầy đủ.
- Không dùng điểm Codabench để chọn. So sánh bằng paired bootstrap theo claim (2,000 mẫu, CI90%), tách AR và DE.

| # | Đề xuất | Kỳ vọng recall@280 | GPU (2×T4) | Độ khó | Tự tin |
|---|---|---|---|---|---|
| R1 | Lưu nhánh + fusion theo ngôn ngữ, bỏ hoặc hạ `dense_orig` / `bm25rare` khỏi pool | +0.01–0.015 AR, +0.005–0.01 DE [ƯL từ mật độ đuôi] | 0 (CPU; cần chạy lại `05` khoảng 21 phút CPU để lưu nhánh) | Thấp | Trung bình–cao |
| R2 | Nhánh "abstract đã gán nhãn trong train" (OOF) | +0.016–0.019 AR, +0.022–0.027 DE [ĐO bằng BM25 thô trên train] | 0 (BM25) hoặc khoảng 2 phút (dense trên 2.4k abstract) | Thấp | Trung bình (trên train cao; chưa biết test) |
| R3 | Nhánh dense đời mới, độ dài 512 | +0.02–0.05 [ƯL; dựa trên ClimateFEVER và Belebele] | Khoảng 0.5 giờ (jina-v5-nano) hoặc 1.6–2 giờ (Qwen3-0.6B / jina-v5-small) | Trung bình | Trung bình–thấp (bài học e5-large) |
| R4 | Nhiều bản dịch (n-best, 3 mã phương ngữ) + QE dạng đoạn văn có ngữ cảnh, chỉ cho BM25, chạy bằng bm25s | +0.01–0.03 [ƯL] | Khoảng 0.2 giờ (NLLB) + khoảng 1 giờ (LLM 4–7B) | Trung bình | Thấp–trung bình |
| R5 | Fine-tune bi-encoder OOF | +0.02–0.06 [ƯL; dựa trên AIRwaves] | Khoảng 0.6 giờ (fold 0) → khoảng 3 giờ (5 fold) | Cao | Trung bình |

### R1. Lưu ranking nhánh và tune lại fusion của pool (P0, CPU)

- **Căn cứ:** mục 1.1–1.2 (`dense_orig` chiếm 13.8% slot AR, đóng góp 1 gold); Bruch et al.; Deep Retrieval.
- **Sửa file:**
  - `05_retrieval.py`: tăng `BRANCH_K` lên 1000 và ghi `BRANCHES` ra `CACHE_DIR/branches-<fingerprint>.npz` (chỉ số và điểm của từng nhánh), đọc lại nếu đã có.
  - `06_pool.py`: `branch_views` nhận trọng số và quota theo ngôn ngữ. Ghi thêm `branch_exclusive` (slot và gold độc quyền) vào `VALIDATION`. Thêm hàm chọn cấu hình bằng CV theo claim; hàm này chỉ chạy trên train.
  - `01_config.py`: thêm `POOL_WEIGHTS_BY_LANG` và `POOL_QUOTA_BY_LANG`.
- **Rủi ro:**
  - Overfit cấu hình trên 780 claim; giảm bằng CV 5 fold và grid nhỏ.
  - Pool đổi làm mất cache score (fingerprint đổi). Đây là lý do phải gộp cùng R2–R4.
  - Phải giữ điểm `dense_orig` làm feature, vì có thể nó giúp ranker dù không giúp recall.
- **Kiểm chứng:** recall@280 OOF theo ngôn ngữ (cấu hình chọn trên 4 fold, đo trên fold còn lại); số claim có recall bằng 0; so với 0.6489 / 0.7101.

### R2. Nhánh "abstract đã gán nhãn trong train" (P0, CPU)

- **Căn cứ:** mục 1.3. 26–29% gold bị bỏ sót nằm trong khoảng 1.9k abstract; nhánh BM25 top-20 có mật độ gold gấp khoảng 7 lần đuôi pool.
- **Cài đặt:**
  - Với claim train ở fold f, tập tìm kiếm là các abstract được gán nhãn cho claim ở các fold khác f. Với claim test, là toàn bộ 2,382 abstract của train.
  - Xếp hạng bằng BM25 trên bản dịch EN. Tốt hơn là dùng cosine dense (mE5 đã có vector; model mới ở R3 thì dùng model đó).
  - Lấy quota top-20 đến 30, chọn bằng CV.
  - Có thể thêm feature cho LTR: "abstract từng là S/R hoặc NEI của claim ở fold khác" (tính OOF).
- **Sửa file:** `05_retrieval.py` (hàm tìm trong tập con theo fold), `06_pool.py` (nhánh mới và quota), `09_features.py` (feature prior, tùy chọn).
- **Rủi ro:**
  - Phân bố test có thể khác train (chưa kiểm chứng được). Không dùng nhãn test.
  - **Nguy cơ rò rỉ** nếu quên dựng theo fold cho claim train. Cần có unit-test: với claim train, tập con không chứa abstract của chính fold đó.
  - Ranker có thể học "abstract quen" quá mạnh; theo dõi feature importance.
- **Kiểm chứng:** tái lập bảng ở mục 1.3 bằng mã thật trong pipeline, rồi so cùng pool v2 với và không có nhánh này (bootstrap theo claim).

### R3. Nhánh dense đời mới (P1, GPU 0.5–2 giờ)

- **Căn cứ:** mục 2.1–2.2.
  - ClimateFEVER: mE5-base 23.9 so với jina-v5-nano 39.6, jina-v5-small 41.5, Qwen3-0.6B 42.1.
  - Belebele eng←apc: 70.7 so với 89.3, 90.0, 79.9 (cùng thứ tự).
  - Thêm cắt 512 thay cho 320 (mục 1.4).
- **Thứ tự thử:**
  1. **jina-v5-nano:** chạy cả trên bản EN lẫn claim gốc; rẻ nhất (khoảng 0.5 giờ).
  2. Nếu nano tăng recall trên OOF thì thử **jina-v5-small**.
  3. Song song, nếu muốn tránh giấy phép NC: **Qwen3-Embedding-0.6B** chỉ trên bản EN, có instruction.
  - Nhánh gốc AR chỉ giữ nếu đạt thước đo gold độc quyền / slot ở mục 5.1.
- **Sửa file:**
  - `01_config.py`: thêm role `dense2` vào `CATALOG`, cùng `DENSE2_LENGTH = 512`, prompt hoặc instruction.
  - `04_views.py`: `load_model` hỗ trợ `trust_remote_code` (jina) và kiểu pooling last-token (Qwen3/jina).
  - `05_retrieval.py`: tổng quát hóa `encode` / `dense_job` theo role (pooling, prefix, độ dài), lưu cache vector riêng cho từng model.
  - `06_pool.py`: thêm nhánh mới.
- **Rủi ro:**
  - jina-v5 phát hành weight bf16 và khuyến nghị bf16; T4 không có bf16. Chạy fp16 có thể tràn số. Thử trên 2k abstract, so cosine với bản fp32; nếu có NaN thì chạy fp32 (×3–4 thời gian).
  - Giấy phép CC-BY-NC, giống NLLB đang dùng; cần ghi trong mô tả hệ thống.
  - Bài học e5-large: benchmark không chắc chuyển thành lợi ích. Vì vậy quyết theo recall OOF và gold độc quyền, không theo MTEB.
- **Kiểm chứng:** recall@{100, 280, 600} của riêng nhánh mới; gold độc quyền / slot; recall@280 của pool v2 với và không có nhánh mới; tách AR/DE.

### R4. Nhiều truy vấn: nhiều bản dịch và QE có ngữ cảnh, chỉ cho BM25 (P1–P2)

- **Căn cứ:** Expandorini (R@1k BEIR +0.07–0.09 với 7B; dạng đoạn văn tốt hơn từ khóa; ngữ cảnh top-5 giúp); Breuer (fuse 10 biến thể); Exp4Fuse (giữ tuyến gốc); cảnh báo knowledge leakage và Weller.
- **Cài đặt:**
  - (a) NLLB-1.3B, `num_beams=5, num_return_sequences=3`; AR thêm mã `arb_Arab` và `ajp_Arab`. Mỗi bản dịch là một truy vấn BM25 riêng; fuse các truy vấn trong cùng nhánh bằng RRF hoặc max trước khi vào pool.
  - (b) LLM (Qwen2.5-7B-Instruct AWQ, hoặc Qwen3-4B-Instruct fp16) sinh 2 đoạn kiểu abstract từ bản dịch EN và top-5 BM25. Mỗi đoạn tạo truy vấn (claim × 3) + đoạn, chạy BM25. Không đưa vào dense.
  - Dùng `bm25s` cho các tuyến mới; FTS5 mất khoảng 20 phút cho mỗi tuyến.
- **Sửa file:** `04_views.py` (view `nllb13_nbest`, view `llm_ctx` dạng đoạn văn thay cho `llm_kw`; prompt cấm thêm số liệu không có trong claim), `05_retrieval.py` (bm25s), `06_pool.py`.
- **Rủi ro:**
  - LLM 3–7B có ít tri thức về abstract gold; lợi ích có thể nhỏ.
  - Trôi số liệu và phủ định.
  - Có thể trùng với R1–R3.
- **Kiểm chứng:** gold độc quyền / slot của từng tuyến; kiểm tra thủ công 30 đoạn sinh có số liệu hoặc phủ định.

### R5. Fine-tune bi-encoder OOF (P2, làm sau R1–R3)

- **Căn cứ:** AIRwaves (+0.084 MRR@5 khi fine-tune, +0.015 khi thêm hard negative); Deep Retrieval (base mạnh chỉ thêm 1–2 điểm); NV-Retriever và GISTEmbed để chống false negative.
- **Cài đặt:** như mục 6.2. Model nền là model thắng ở R3 nếu đủ nhỏ (jina-v5-nano), nếu không thì mE5-base.
- **Sửa file:** `08_finetune_oof.py` (thêm `bienc_ft` theo fold), `05_retrieval.py` (encode corpus theo fold, cache riêng từng fold), `06_pool.py` (claim train dùng model của fold mình; claim test dùng model train trên toàn bộ dữ liệu).
- **Rủi ro:** chi phí 5 lần encode lại; overfit; false negative; dễ sai OOF. Cần unit-test rằng claim của fold f không nằm trong dữ liệu train của model fold f.
- **Kiểm chứng:** pilot trên fold 0 trước (ngưỡng recall@280 tăng ít nhất 0.02 so với cùng cấu hình chưa fine-tune), rồi mới chạy đủ 5 fold.

### Không nên làm (cập nhật)

- Encode toàn corpus bằng Qwen3-Embedding-4B/8B, KaLM-12B, nemotron-8B hay Harrier-27B: vượt ngân sách GPU (mục 3.2).
- EmbeddingGemma trên T4: không chạy fp16, lại yếu trên ClimateFEVER.
- HyDE hoặc Query2doc cho nhánh dense; QE dạng từ khóa (`llm_kw`); LLM dưới 3B cho QE.
- Tăng trọng số `dense_orig` hay thêm nhánh chỉ vì recall riêng của nó cao: phải xét gold độc quyền / slot.
- ColBERT/multi-vector cho first stage (đợt trước đã loại; không có bằng chứng mới).

### Lịch gợi ý (khoảng 1–2 tuần)

1. **Ngày 1–2, CPU/local:**
   - R1 và R2 trên dữ liệu đã có. R2 làm được ngay bằng `features.parquet` + corpus + bản dịch, như mình đã làm ở mục 1.3.
   - Thêm mã lưu `BRANCHES`, rồi build lại notebook.
2. **Một phiên GPU ngắn (khoảng 2–3 giờ):**
   - Chạy `04`–`06` với các view và nhánh mới (R3 nano / Qwen3-0.6B, R4a n-best).
   - Dừng trước `07_scorers` (cần một cờ để dừng sau `06_pool`), xuất `VALIDATION.pool` và các file nhánh.
   - Chọn cấu hình pool v2 bằng CV trên CPU.
3. **Một phiên GPU đầy đủ (khoảng 10–11 giờ):** pool v2 → chấm scorer → OOF → LTR. So OOF Task 1 với phiên `nllb13` bằng paired bootstrap.
4. R5 chỉ làm nếu còn quota sau bước 3.

Ghi `PROGRESS.md` sau mỗi bước, kèm trạng thái: đề xuất / đã cài đặt / mock-test / đã kiểm chứng trên dữ liệu thật / đã nộp.

---

## 8. Tài liệu tham khảo

**Embedding model và benchmark**
- MTEB results repository (nguồn của bảng 2.1–2.2; file JSON theo model và revision): https://github.com/embeddings-benchmark/results
- MTEB, mã task Belebele (chiều corpus và câu hỏi): https://github.com/embeddings-benchmark/mteb/blob/main/mteb/tasks/retrieval/multilingual/belebele_retrieval.py ; task MLQA: https://github.com/embeddings-benchmark/mteb/blob/main/mteb/tasks/retrieval/multilingual/mlqa_retrieval.py
- Loader MLQA (`test-context-{l1}-question-{l2}`): https://huggingface.co/datasets/facebook/mlqa/blob/main/mlqa.py
- Jina AI. 2026. *jina-embeddings-v5-text: Task-Targeted Embedding Distillation.* arXiv 2602.15547. https://arxiv.org/abs/2602.15547 (HTML: https://arxiv.org/html/2602.15547v1)
- jina-embeddings-v5-text-small: https://huggingface.co/jinaai/jina-embeddings-v5-text-small ; nano: https://huggingface.co/jinaai/jina-embeddings-v5-text-nano
- Microsoft Harrier-OSS-v1: https://huggingface.co/microsoft/harrier-oss-v1-0.6b ; https://huggingface.co/microsoft/harrier-oss-v1-270m
- Google. 2025. *EmbeddingGemma: Powerful and Lightweight Text Representations.* arXiv 2509.20354. https://arxiv.org/abs/2509.20354 ; model card: https://huggingface.co/google/embeddinggemma-300m
- *EmbeddingGemma 2* (chỉ đọc qua kết quả tìm kiếm): https://arxiv.org/abs/2610.37364
- Qwen3-Embedding: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B ; báo cáo arXiv 2506.05176: https://arxiv.org/abs/2506.05176
- OpenSearch inference-free sparse doc-v3-gte: https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte
- Bảng xếp hạng MMTEB (tổng hợp thứ cấp, chỉ để định hướng): https://isitsota.com/benchmarks/mteb-multilingual

**CLIR**
- Goworek et al. 2025. *What Drives Cross-lingual Ranking?* https://arxiv.org/abs/2511.19324
- *Generative Query Expansion with Multilingual LLMs for Cross-Lingual Information Retrieval.* 2025. https://arxiv.org/abs/2511.19325
- *Evaluating Large Language Models for Cross-Lingual Retrieval.* Findings EMNLP 2025. https://arxiv.org/abs/2509.14749

**Bài toán gần nhất (claim/tweet → bài khoa học)**
- AIRwaves at CheckThat! 2025. https://arxiv.org/abs/2509.19509
- Deep Retrieval at CheckThat! 2025 (Sager et al.). https://arxiv.org/abs/2505.23250
- DS@GT at CheckThat! 2025. https://arxiv.org/abs/2507.06563

**Query expansion và query variants**
- Sadeghi & Lin. 2026. *LLM-based Query Expansion Under Control: Reproducibility, Portability, and Cost (Expandorini).* SIGIR-AP 2026. https://cs.uwaterloo.ca/~jimmylin/publications/Sadeghi_Lin_SIGIR-AP2026b.pdf
- Yoon et al. 2025. *Hypothetical Documents or Knowledge Leakage? Rethinking LLM-based Query Expansion.* Findings ACL 2025. https://aclanthology.org/2025.findings-acl.980 ; https://arxiv.org/abs/2504.14175
- Weller et al. 2024. *When do Generative Query and Document Expansions Fail?* Findings EACL 2024. https://aclanthology.org/2024.findings-eacl.134 ; https://arxiv.org/abs/2309.08541
- Liu & Zhang. 2025. *Exp4Fuse.* Findings ACL 2025. https://aclanthology.org/2025.findings-acl.9 ; https://arxiv.org/abs/2506.04760
- Lei, Shen, Yates. 2025. *ThinkQE.* Findings EMNLP 2025. https://arxiv.org/abs/2506.09260
- Breuer. 2024. *Data Fusion of Synthetic Query Variants With Generative Large Language Models.* https://arxiv.org/abs/2411.03881
- Benham et al. 2019. *Boosting Search Performance Using Query Variations.* TOIS. https://arxiv.org/abs/1811.06147
- Li et al. 2023. *Pseudo Relevance Feedback with Deep Language Models and Dense Retrievers: Successes and Pitfalls.* TOIS. https://arxiv.org/abs/2108.11044
- Li et al. 2025. *Pseudo Relevance Feedback is Enough to Close the Gap Between Small and Large Dense Retrieval Models.* https://arxiv.org/abs/2503.14887
- Abe et al. 2025. *LLM-based Query Expansion Fails for Unfamiliar and Ambiguous Queries.* https://arxiv.org/abs/2505.12694

**Fine-tune và hard negative**
- Sentence-Transformers `mine_hard_negatives` (TopK-PercPos 95%, `relative_margin=0.05`): https://sbert.net/docs/package_reference/util/hard_negatives.html
- Moreira et al. 2024. *NV-Retriever.* https://arxiv.org/abs/2407.15831
- Solatorio. 2024. *GISTEmbed.* https://arxiv.org/abs/2402.16829 ; `CachedGISTEmbedLoss`: https://github.com/UKPLab/sentence-transformers/releases/tag/v2.7.0

**Công cụ**
- Lù. 2024. *BM25S: Orders of magnitude faster lexical search via eager sparse scoring.* https://arxiv.org/abs/2407.03618 ; https://github.com/xhluca/bm25s

**Dữ liệu nội bộ dùng cho mục 1** (không commit dữ liệu)
- `outputs/results (1)/submissions/manifest-cc27-v3.0.0-20261215T114613098033Z.json`, `outputs/results (1)/v3_store/features.parquet`, `outputs/results (1)/v3_logs/pipeline.log`, `outputs/eda/20261210T113848Z/summary.json`, `data/raw/claims/{ar,de}/train.parquet`, `data/raw/publications/`.
