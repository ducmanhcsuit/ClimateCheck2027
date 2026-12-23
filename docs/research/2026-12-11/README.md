# Tổng hợp nghiên cứu 2026-12-11: hướng cải thiện hệ thống ClimateCheck 2027

- **Ngày:** 2026-12-11.
- **Nguồn:** ba subagent nghiên cứu chạy song song, mỗi agent đọc paper gốc, model card và trang của ban tổ chức. Sau đó mình đối chiếu lại một số điểm với repo và với nguồn gốc.
- **Trạng thái:** mọi mục dưới đây đều ở trạng thái **đề xuất**. Chưa mục nào được cài đặt hay đo trên dev.
- **Mốc so sánh:** `qwen4` (submission 1097284) — Task 1 AR 0.3911 / DE 0.4210, Task 2 AR 0.4318 / DE 0.4535 (xem [`PROGRESS.md`](../../../PROGRESS.md)).

| File | Nội dung |
|---|---|
| [01_climatecheck_prior_systems.md](01_climatecheck_prior_systems.md) | Các hệ thống ClimateCheck 2025/2026, CheckThat! 2026, SemEval-2025 Task 7, quy tắc 2027 |
| [02_crosslingual_first_stage_retrieval.md](02_crosslingual_first_stage_retrieval.md) | Dịch AR/DE, dense retriever, fine-tune bi-encoder, query expansion, fusion, số ứng viên |
| [03_reranking_and_verification.md](03_reranking_and_verification.md) | Reranker, fine-tune reranker, hard negative, B-pref, claim verification |

## 1. Mức độ đã kiểm chứng

| Khẳng định | Kiểm tra | Kết quả |
|---|---|---|
| Ant Bridge (Wang et al., SDP 2025, [2025.sdp-1.25](https://aclanthology.org/2025.sdp-1.25/)) dùng BM25 top-5,000, fine-tune `bge-reranker-large` và `bge-reranker-v2-m3` bằng margin ranking loss, mỗi positive kèm 10 random + 5 hard negative (hard negative lấy từ top-500 sau khi BGE gốc rerank top-1000 của BM25), ensemble bằng RRF, Gemini 2.5 Pro cho Task 2 | Đọc PDF gốc | **Đã xác nhận.** Số mô hình (5) và cách chia 4+1 nằm trong Table 1, chưa đọc lại. Điểm test (R@10 0.665, B-pref 0.495) lấy theo báo cáo của agent, chưa đọc lại |
| Trang task 2027 cho phép mô hình đóng, bắt buộc công bố mã trước hạn nộp 2027-01-04, cấm dùng claim tiếng Anh gốc | Đọc trang task | **Đã xác nhận** |
| Relevant = Supports/Refutes, NEI = judged non-relevant; mỗi metric chia cho min(R, K) | Trang task **không** ghi. Agent 1 đọc ở trang Evaluation trên Codabench (qua API) | **Chưa kiểm lại độc lập.** Khớp với giả định của `gold()` hiện tại |
| Pipeline dùng `apc_Arab` cho AR; `mt_nllb13b` dùng `nllb-200-distilled-1.3B` | Đọc notebook ablation | **Đã xác nhận** |
| Dev tách theo `claim_id` chung cho cả AR và DE (giống baseline chính thức, không rò rỉ qua bản dịch song song) | Đọc notebook ablation | **Đã xác nhận.** `DEV_FRACTION=0.15`, tức khoảng 117 claim |
| `candidate_recall_curve` đã có trong notebook ablation | Đọc notebook ablation | **Đã xác nhận.** Pool fusion tối đa 600 |

Các số benchmark khác (MTEB, BEIR, FLORES, NV-Retriever, Bruch et al., …) lấy theo báo cáo của agent, mỗi số có link trong file chi tiết. Mình chưa đọc lại từng nguồn.

## 2. Năm phát hiện quan trọng nhất

1. **Khoảng cách lớn nhất với đội thắng nằm ở cách fine-tune reranker.** Hai đội thắng 2025 và 2026 đều fine-tune toàn bộ BGE cross-encoder, có random negative và hard negative, ensemble nhiều mô hình bằng RRF, và rerank rất sâu (5,000 ứng viên). Mình chỉ fine-tune 2 layer cuối, negative chỉ là NEI, một mô hình, 280 ứng viên.
2. **B-pref ≤ Recall@10 theo định nghĩa.** Tài liệu unjudged bị bỏ qua, chỉ NEI xếp trên relevant mới bị phạt. Với `qwen4`:
   - AR: R@10 0.4122, B-pref 0.3581, chênh 0.054 (tỉ lệ 0.87).
   - DE: R@10 0.4525, B-pref 0.3777, chênh 0.075 (tỉ lệ 0.83).
   - Ant Bridge (chấm lại theo thước đo 2027): chênh khoảng 0.20 (tỉ lệ 0.70).

   Vậy **nút thắt chính là đưa thêm abstract evidentiary vào top-10** (R@10, và R@2/R@5 vốn gần như precision). Sắp xếp lại NEI trong top-10 chỉ còn dư địa nhỏ.
3. **Pool gold lệch về các pipeline năm 2025.** Khoảng 65% cặp gold test đến từ run của các đội 2025 (BM25 + BGE/MiniLM CE), phần còn lại đến từ BM25 → MiniLM-L12. Abstract unjudged bị tính là trượt trong Recall@K. Vì vậy cần giữ tín hiệu BM25 và MiniLM-L12 trong fusion, và một retriever "ngữ nghĩa hơn" có thể bị phạt. Đây có thể là một lý do khiến e5-large thua (giả thuyết, chưa kiểm chứng).
4. **AR yếu vì dịch.** Trên benchmark, khoảng cách xuyên ngữ của tiếng Ả Rập lớn gấp khoảng 2–3 lần tiếng Đức. NLLB distilled-1.3B tăng khoảng +3 chrF++ cho Levantine (DE chỉ +1.4). Mã phương ngữ (`apc_Arab`, `ajp_Arab`, `arb_Arab`) cho kết quả không nhất quán giữa các vùng, nên phải đo trên dev.
5. **Cỡ mô hình rerank quan trọng, nhưng 4B là đủ.** Qwen3-Reranker 0.6B hại ở cả hệ thống của mình lẫn CheckThat! 2026, còn bản lớn thì giúp. Qwen3-Reranker-4B gần ngang 8B trên MMTEB-R (72.74 so với 72.94). Lượng tử hóa 8B lại hại tiếng Ả Rập nhiều nhất. Vì vậy không đầu tư 8B.

## 3. Các chỗ các agent đề xuất khác nhau và cách mình giải quyết

| Vấn đề | Ý kiến | Cách giải quyết |
|---|---|---|
| Có nên tăng số ứng viên từ 280 lên 500–1000? | Agent 1: ưu tiên cao (akiepura: recall@600 0.958 so với recall@100 0.842; đội thắng rerank 5,000). Agent 2: "Drowning in Documents" cho thấy tăng K cho cross-encoder thường không giúp | **Đo trước.** Run `baseline` trên notebook ablation đã xuất `candidate_recall_curve` đến 600. Chỉ chạy A7 `rerank_k400` hoặc sâu hơn khi recall tăng rõ. Nếu reranker đã được fine-tune với random negative (như đội thắng), nó chịu được pool sâu tốt hơn bản hiện tại |
| Có sắp lại top-10 theo P(evidentiary) không? | Agent 3: P0. Agent 1: tỉ lệ B-pref/R@10 của mình đã cao | Vẫn làm vì chỉ tốn CPU, nhưng kỳ vọng nhỏ: B-pref tăng tối đa khoảng 0.05–0.075, tức Task 1 tăng tối đa khoảng 0.02 từ riêng B-pref. Lợi ích chính, nếu có, nằm ở R@2/R@5 |
| Dense mới: BGE-M3 (A3) hay Qwen3-Embedding? | Agent 2: BGE-M3 yếu ở miền khoa học (SciFact 64.4), còn Qwen3-Embedding-0.6B đạt ClimateFEVER 42.1 so với 23.9 của mE5-base | Đề xuất thay A3 `bge_m3` bằng nhánh Qwen3-Embedding-0.6B trên bản dịch EN, **thêm vào** chứ không thay mE5-base |

## 4. Đề xuất theo thứ tự ưu tiên, nối với ablation plan

Ký hiệu cột "Mã": **có** là cờ đã có trong notebook ablation; **mới** là phải viết thêm mã. Mọi run chạy trên `notebooks/archive/climatecheck-2027-ablation.ipynb` và chọn trên dev.

### Đợt 0 — không tốn GPU mới, làm ngay khi có run `baseline` và `qwen4`

| # | Việc | Căn cứ | Mã |
|---|---|---|---|
| P0.1 | Đọc `candidate_recall_curve` và recall theo từng nhánh, tách AR/DE; đếm số claim có recall@280 = 0 | Agent 1 Đ1, agent 2 ĐX1 | có |
| P0.2 | Chọn trọng số Qwen và k của RRF riêng cho AR và DE từ `t1_dev_qwen_by_weight`, thay giá trị cố định 0.35 / k=20 | Bruch et al. 2023: fusion có tune vượt RRF, RRF nhạy tham số | một phần (đã quét trọng số, cần chọn theo ngôn ngữ) |
| P0.3 | Thay RRF tầng một bằng weighted RRF hoặc convex combination theo ngôn ngữ, tune bằng CV theo claim | Agent 2 ĐX3 (SciFact 0.753 so với 0.730) | mới (CPU) |
| P0.4 | Hiệu chỉnh bias từng lớp của NLI để tối ưu macro-F1 end-to-end, riêng theo ngôn ngữ (mở rộng A6 `nli_lang_cal`) | Agent 3 Đ8a; Refutes là lớp khó nhất | gần có (A6) |
| P0.5 | Sắp lại top-10 theo P(Supports)+P(Refutes) của verifier, giữ nguyên tập top-10 | Agent 3 Đ1; kỳ vọng nhỏ (mục 3) | mới (CPU) |

### Đợt 1 — GPU rẻ, nhắm đúng điểm yếu

| # | Việc | Căn cứ | Mã |
|---|---|---|---|
| P1.1 | A1 `mt_nllb13b`, thêm biến thể sinh bản dịch theo cả 3 mã `apc_Arab` / `ajp_Arab` / `arb_Arab` và dùng như nhiều truy vấn | FLORES +3 chrF++; TARJAMAT: mã phương ngữ giúp Jordan, hại Palestine | có (1.3B) + mới (đa mã) |
| P1.2 | **Huấn luyện lại bge-reranker-v2-m3 theo công thức đội thắng:** fine-tune toàn bộ, margin ranking loss, mỗi positive kèm 10 random + 5 hard negative + NEI của claim. Hard negative được lọc false negative (bỏ ứng viên có điểm ≥ 95% điểm positive, hoặc Qwen3-4B P(yes) cao). Train cả view gốc và view EN. Chạy A2 `rank_noft` làm mốc chẩn đoán | Ant Bridge (đã xác nhận), ClimateSense; NV-Retriever 0.586 so với 0.541; RocketQA 36.4 so với 26.0 | mới |
| P1.3 | Instruction tiếng Anh cho Qwen3-Reranker-4B, và chấm thêm view EN | Model card Qwen3 (instruction +1–5%); CheckThat! 2026: bản dịch giúp mô hình zero-shot | mới (nhỏ) |

### Đợt 2 — tốn hơn, làm khi đợt 1 có tín hiệu

| # | Việc | Căn cứ | Mã |
|---|---|---|---|
| P2.1 | Ensemble 3–5 cross-encoder theo fold/seed (bge-v2-m3 hai view, bge-reranker-large view EN), RRF k nhỏ (tune trong {6, 20, 40}) | Cả hai đội thắng | mới |
| P2.2 | Nhánh dense thứ 5: Qwen3-Embedding-0.6B (hoặc snowflake-arctic-embed-m-v2.0) trên bản dịch EN; thay A3 `bge_m3` | Agent 2 ĐX4 | mới (encode lại corpus) |
| P2.3 | A4 `nli_large`: dùng `DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, fine-tune toàn bộ, class weight cho Refutes | EFC 2025: 1.257 so với 1.291 của Qwen3-14B, chỉ tốn khoảng 0.26% thời gian | có (A4), cần chỉnh cách fine-tune |
| P2.4 | Fine-tune mE5-base bằng MNRL với hard negative đã lọc; giữ nhánh zero-shot trong fusion | Mọi đội top 2025 fine-tune contrastive; EFC 0.411 so với 0.401 | mới |

### Đợt 3 — chỉ làm nếu còn thời gian và quota

- Dịch AR bằng LLM 7–9B (thêm một truy vấn, không thay NLLB). Chưa có benchmark trực tiếp so với NLLB-1.3B trên Levantine.
- Verifier là LLM Qwen3-8B/14B: lấy logit của 3 token nhãn, hiệu chỉnh prior, rồi stacking với DeBERTa. LLM rất hiếm khi trả lời NEI.
- Distill Qwen3-Reranker-4B sang cross-encoder (Rank-DistiLLM).
- LLM listwise trên top-20: akiepura +0.047 với GPT-4.1, nhưng chưa có số cho mô hình mở cỡ vừa T4.
- Query expansion, **chỉ cho nhánh BM25**: Query2doc làm E5 dense giảm 70.4 → 67.5 trên SciFact.
- SPLADE-v3: giấy phép non-commercial.

## 5. Không nên làm

- Qwen3-Reranker-0.6B; Qwen3-Reranker-8B bản lượng tử hóa; `bge-reranker-v2-m3` zero-shot làm reranker chính (CheckThat! 2026: −0.109).
- A5 `e5_large`: benchmark khớp với kết quả test, mE5-large chỉ hơn base 1.8 điểm trên ClimateFEVER. Đề xuất bỏ khỏi hàng đợi.
- BGE-M3 sparse/multi-vector, dịch corpus, doc2query cho 394k abstract.
- Cố tình đa dạng hóa top-10 ra khỏi pool: đội ytsoneva 2026 đứng cuối bảng chính thức dù Ev²R cao nhất.
- Dùng checkpoint đã train trên claim tiếng Anh ClimateCheck (`xplainlp/*-climatecheck`, `rausch/deberta-climatecheck-*`) khi chưa hỏi ban tổ chức. Đây là vùng xám so với quy tắc cấm dùng claim tiếng Anh gốc.

## 6. Điều cần chú ý ngay và câu hỏi mở

- **Leaderboard chỉ hiển thị lần nộp cuối** (theo cấu hình phase trên Codabench, agent 1 đọc qua API). Lần nộp mới nhất trong `PROGRESS.md` là `e5_large` (1097300, 0.3697), nộp sau `qwen4` (1097284, 0.3911). Điều này khớp với dấu tích xanh trên 1097300 trong ảnh chụp. Có thể leaderboard đang hiện 0.3697. Lần nộp cuối trước hạn phải là cấu hình tốt nhất theo dev.
- Định nghĩa relevance và chuẩn hóa min(R, K) cần đọc lại trực tiếp trên trang Evaluation của Codabench (trang task không ghi).
- `max_submissions_per_person = 0` trên Codabench nghĩa là gì: chưa xác minh.
- Có được dùng checkpoint đã train trên claim tiếng Anh của các năm trước không: cần hỏi ban tổ chức.
- Dev chỉ khoảng 117 claim, phương sai lớn. Nên cân nhắc k-fold theo claim cho các quyết định fusion/hiệu chỉnh (đã có trong backlog của ablation plan).
