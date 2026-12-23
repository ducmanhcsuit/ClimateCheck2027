# Kế hoạch ablation ClimateCheck 2027

- **Mốc tham chiếu:** v2.1.0 `EXPERIMENT="baseline"`, Task 1 AR = 0.3742 trên Codabench (xem [`PROGRESS.md`](../../PROGRESS.md)).
- **Notebook chạy:** [`notebooks/archive/climatecheck-2027-ablation.ipynb`](../../notebooks/archive/climatecheck-2027-ablation.ipynb) (v2.2.0).
- **Kiến trúc:** [`docs/pipeline/2027/architecture.md`](../pipeline/2027/architecture.md).
- **Hạn nộp hệ thống:** 04-01-2027. Ngày lập kế hoạch: 10-12-2026.

## 1. Ràng buộc vận hành

- **Một tài khoản Kaggle, chạy tuần tự.** Người dùng xác nhận (10-12-2026) rằng cả 6 tài khoản do một người điều khiển. Kaggle Terms cấm một người dùng nhiều tài khoản, nên kế hoạch chỉ dùng **một tài khoản**, và các run xếp thành hàng đợi chứ không chia cho 6 tài khoản. Nếu sau này có cộng tác viên thật, mỗi người tự chạy trên tài khoản của mình, thì hàng đợi chia được theo người.
- **Quota GPU mỗi tuần và giới hạn thời gian mỗi phiên:** cần xem trong tài khoản Kaggle; chưa ghi nhận số cụ thể. Sau run R1, lấy `stage_seconds` trong manifest để tính số run làm được trước hạn.
- **Lượt nộp Codabench mỗi ngày và tổng số:** chưa biết (trang Codabench không đọc được tự động). Cần kiểm tra tab Phases/Submissions trước đợt nộp đầu tiên.
- **Mỗi biến thể chỉ đổi đúng một yếu tố so với R1.** Mọi run giữ nguyên `SEED=27`, `DEV_FRACTION=0.15`, cách tách theo `claim_id` và schema ZIP.
- **Điểm dev chỉ để chọn cấu hình,** không so trực tiếp với điểm Codabench.

## 2. Metric dev dùng để so sánh

Notebook ablation ghi các mục sau vào `validation` của manifest JSON (`submission-<RUN_ID>.json`):

| Khóa | Ý nghĩa |
|---|---|
| `t1_dev_final[lang]` | Proxy Task 1: `r@2`, `r@5`, `r@10` (chuẩn hóa theo min(R, K)), `bpref` (Buckley & Voorhees, top 10), `mean` = trung bình bốn chỉ số; kèm `n_claims`. **Metric chính cho Task 1.** |
| `t2_dev_end_to_end[lang]` | Macro-F1 end-to-end trên mọi cặp gold của dev (gold không vào top 10 tính là NEI). **Metric chính cho Task 2.** |
| `dev_per_claim_t1` | Điểm Task 1 của từng claim dev, dùng để so theo cặp giữa hai run. |
| `t1_dev_fusion`, `t1_dev_ensemble`, `t1_dev_qwen_by_weight` | Task 1 ở từng tầng, để biết tầng nào tạo ra cải thiện. |
| `candidate_recall_curve[lang]` | Recall của danh sách fusion tại K = 50/100/200/280/400/600. |
| `stage_seconds`, `gpu_peak_allocated_gb` | Đo bottleneck. |

Giả định chưa xác minh: relevant = Supports/Refutes, NEI = judged non-relevant. Nếu scorer chính thức coi NEI là relevant, cần sửa `gold()` và đánh giá lại; xem câu hỏi mở ở mục 7.

## 3. Các núm không cần run riêng

Các tham số sau được quét trên dev ngay trong mỗi run, nên chỉ cần đọc manifest:

- Trọng số Qwen ∈ {0, .2, .35, .5, .7, 1} (`qwen_ablation_proxy`, `t1_dev_qwen_by_weight`), có trong mọi run `qwen*`.
- Sparse weight của fusion, 6 tổ hợp rank weights, window weight và neutral bias của NLI, NLI rerank weight.
- Recall của từng nhánh truy hồi (`retrieval_proxy`) và recall theo K.

## 4. Danh sách ablation (xếp theo kỳ vọng tác động trên chi phí)

Chi phí là tương đối, so với R1 khi R1 phải encode corpus. "Cache" nghĩa là dùng `CACHE_IMPORT` từ output của R1. Thời gian tuyệt đối: **chưa đo**, sẽ điền sau R1.

| # | `EXPERIMENT` | Đổi đúng một yếu tố | Giả thuyết | Metric dev chính | Chi phí |
|---|---|---|---|---|---|
Cập nhật 10-12-2026 theo ảnh chụp Codabench (xem `PROGRESS.md`). Ba biến thể Qwen-0.6B (`qwen06`, `qwen06_both`, `qwen06_full`) đã nộp và đều thấp hơn baseline 0.3742 (0.3622 / 0.3719 / 0.3662), nên Qwen được hạ xuống cuối danh sách. Theo ghi chú lịch sử, AR yếu hơn DE ở V2.0.0 (Task 1: 0.3720 so với 0.4054), vì vậy hướng dịch và truy hồi cho AR được ưu tiên.

| # | `EXPERIMENT` | Đổi đúng một yếu tố | Giả thuyết | Metric dev chính | Chi phí |
|---|---|---|---|---|---|
| R1 | `baseline` | — (tham chiếu, xuất cache) | Tái lập v2.1.0, lấy điểm dev theo metric mới và `candidate_recall_curve` (E01 trong handoff) | tất cả | Cao (encode corpus) |
| A1 | `mt_nllb13b` | Dịch bằng NLLB-1.3B | Bản dịch AR Levantine tốt hơn giúp BM25, dense-en, BGE-en và NLI | `t1` AR/DE, `candidate_recall_curve` | Thấp (cache corpus; chỉ dịch lại claim và encode lại truy vấn) |
| A2 | `rank_noft` | Không fine-tune BGE | Đo phần đóng góp của fine-tune; nếu ≈ 0 thì đổi hướng adaptation | `t1_dev_ensemble` | Thấp (cache) |
| A3 | `bge_m3` | Dense thay bằng BGE-M3 (CLS) | Dense đa ngữ tốt hơn cho AR thì tăng candidate recall | `candidate_recall_curve`, `t1` | Cao (encode lại corpus) |
| A4 | `nli_large` | NLI thay bằng DeBERTa-v3-large | NLI mạnh hơn thì tăng macro-F1 | `t2_dev_end_to_end` | TB |
| A5 | `e5_large` | Dense thay bằng multilingual-e5-large | như A3. Đã nộp (1097300): 0.3697, thấp hơn baseline −0.0045; chưa có dev → ưu tiên thấp nhất | như A3 | Cao |
| A6 | `nli_lang_cal` | Hiệu chỉnh NLI riêng theo ngôn ngữ | Phân bố nhãn hoặc độ lệch khác nhau giữa AR và DE | `t2_dev_end_to_end` | Thấp (cache) |
| A7 | `rerank_k400` | 400 ứng viên thay vì 280 | Chỉ chạy nếu `candidate_recall_curve` của R1 tăng rõ từ 280 lên 400 | `t1_dev_final` | TB |
| A8 | `nli_multi` | NLI mDeBERTa trên claim gốc | Bỏ phụ thuộc vào bản dịch ở Task 2 | `t2_dev_end_to_end` | TB |
| A9 | `qwen06` (chẩn đoán) | + Qwen3-Reranker-0.6B, top 60, view gốc | Đã thua trên Codabench với trọng số cố định 0.35. Chỉ chạy một lần để lấy đường cong trọng số trên dev (`t1_dev_qwen_by_weight`) | `t1_dev_qwen_by_weight` | Thấp–TB (cache) |
| A10 | `qwen4` | + Qwen3-Reranker-4B, top 60 | Đã nộp (1097284): AR Task 1 0.3911, DE Task 1 0.4210, cao nhất trên Codabench. Chưa kiểm chứng trên dev → chuyển lên đợt 1, chạy ngay sau `baseline` | như A9 | TB–Cao |

Phạm vi đã xét theo yêu cầu:

- Recall truy hồi: A1, A3, A5, A7, `candidate_recall_curve`.
- Reranker: A2, A9, A10, cùng trọng số Qwen và view.
- Dịch: A1.
- NLI và ngưỡng nhãn Task 2: A4, A6, A8, cùng neutral bias.

**Backlog (cần viết thêm mã, chỉ làm khi đợt 1–2 cho thấy hướng đó có ích):**

- Hard negative lấy từ ứng viên chưa có annotation (cần quyết định chính sách gán nhãn).
- Fine-tune reranker nhiều layer hoặc nhiều epoch hơn.
- Sparse/ColBERT của BGE-M3.
- Dịch hoặc mở rộng truy vấn bằng LLM.
- Dev k-fold để giảm nhiễu.
- Ghép AR và DE từ hai cấu hình khác nhau (hai ngôn ngữ xếp hạng riêng).

## 5. Hàng đợi chạy (một tài khoản)

**Đợt 1** (xếp lại ngày 10-12-2026) chạy trên notebook ablation. Thứ tự ưu tiên các run rẻ có giả thuyết rõ trước; hai run phải encode lại corpus để cuối. Với các cờ cũ, logic dự đoán không đổi; notebook chỉ thêm metric, cache và đo thời gian. `mt_nllb13b` và `rank_noft` là cờ mới; mã đã cài đặt và compile được, nhưng chưa chạy trên Kaggle.

| Thứ tự | `EXPERIMENT` | Cờ cần đặt ở ô `01_config` | Input cần gắn |
|---|---|---|---|
| 1 | `baseline` | `EXPERIMENT = "baseline"`, `CACHE_IMPORT = []` | Dữ liệu chính thức (corpus và claims) |
| 2 | `mt_nllb13b` | `EXPERIMENT = "mt_nllb13b"`, `CACHE_IMPORT = ["/kaggle/input/<output-run-1>/cc27-cache"]` | Dữ liệu + output run 1 |
| 3 | `rank_noft` | `EXPERIMENT = "rank_noft"`, cùng `CACHE_IMPORT` | Dữ liệu + output run 1 |
| 4 | `nli_large` | `EXPERIMENT = "nli_large"`, cùng `CACHE_IMPORT` | Dữ liệu + output run 1 |
| 5 | `bge_m3` | `EXPERIMENT = "bge_m3"`, cùng `CACHE_IMPORT` (bản dịch và BM25 dùng lại; corpus encode lại) | Dữ liệu + output run 1 |
| 6 | `e5_large` | `EXPERIMENT = "e5_large"`, cùng `CACHE_IMPORT` | Dữ liệu + output run 1 |

Nếu quota GPU eo hẹp, bỏ run 6 trước. Run 1 phải xong trước, vì các run sau cần cache và điểm dev tham chiếu của nó.

Cập nhật 10-12-2026: `qwen4` (submission 1097284) đạt AR Task 1 0.3911 trên Codabench, xem `PROGRESS.md`. Đề xuất chạy `qwen4` ngay sau `baseline` (`SWEEP = ["baseline", "qwen4", ...]`) để kiểm chứng trên dev và lấy `t1_dev_qwen_by_weight`. Nếu dev xác nhận, các ablation còn lại nên chạy trên nền `qwen4` thay vì `baseline`; việc này cần thêm cờ kết hợp, chưa cài đặt.

Cập nhật 11-12-2026 (xem `PROGRESS.md`): đã chạy trên Kaggle và nộp Codabench bốn run đợt 1, nhưng **chưa có điểm dev**. Kết quả test (có khả năng là Task 1 AR): `baseline` 0.3742 (1098803, tái lập đúng v2.1.0), `mt_nllb13b` 0.3796 (1098875), `rank_noft` 0.3750 (1098878), `nli_large` 0.3711 (1098877). `bge_m3` chạy trên v2.1.0 (1098007) được 0.3525. Trạng thái: A1, A2, A4 đã chạy trên dữ liệu thật và đã nộp, nhưng chưa kiểm chứng trên dev. A3 và A5 đã nộp và đều thua baseline. Việc tiếp theo là lấy manifest của bốn run v2.2.0.

**Đợt 2** chạy sau khi có kết quả đợt 1:

- `nli_lang_cal`.
- `nli_multi`.
- `rerank_k400`, nếu đường cong recall của run 1 cho thấy có ích.
- `qwen06` làm run chẩn đoán, để lấy đường cong trọng số trên dev.
- `qwen4`, chỉ khi run chẩn đoán cho thấy một trọng số > 0 thắng trên dev.

**Đợt 3** gộp các biến thể thắng theo kiểu greedy (mục 6), rồi nộp pipeline ứng viên.

Sau mỗi run, tải `submission-<RUN_ID>.json` (manifest) về `outputs/runs/`. Chỉ tải ZIP khi định nộp. Báo lại `RUN_ID` và mọi lỗi gặp phải.

## 6. Quy tắc chọn và nộp

1. **So với R1 trên cùng dev split.** Một biến thể được coi là "thắng dev" ở ngôn ngữ L khi thỏa cả hai điều kiện:
   - `t1_dev_final[L].mean` tăng ít nhất **+0.010** (Task 1), hoặc `t2_dev_end_to_end[L].macro_f1` tăng ít nhất **+0.010** (Task 2).
   - Theo `dev_per_claim_t1`, số claim tốt hơn lớn hơn số claim kém hơn.
   
   Ngưỡng 0.010 là đề xuất ban đầu; điều chỉnh khi biết `n_claims` của dev.
2. **Chỉ biến thể thắng dev mới được nộp Codabench.** Mỗi lần nộp phải ghi một mục mới trong `PROGRESS.md` (điểm AR/DE cho Task 1 và Task 2, `RUN_ID`, `EXPERIMENT`).
3. **Gộp greedy.** Bắt đầu từ R1, thêm từng biến thể thắng theo thứ tự mức tăng trên dev. Sau mỗi lần thêm phải chạy lại và kiểm tra trên dev, vì các thay đổi có thể tương tác. Biến thể nào làm giảm điểm dev thì bỏ.
4. **Chọn riêng từng ngôn ngữ.** AR và DE được xếp hạng riêng, nên cấu hình tốt nhất có thể khác nhau giữa hai ngôn ngữ. Khi đó ghép `predictions_ar.csv` và `predictions_de.csv` từ hai run (việc này cần viết thêm một script ghép).
5. **Chốt pipeline cuối trước 04-01-2027,** chừa thời gian để công khai mã nguồn.

## 7. Câu hỏi mở

- Codabench giới hạn bao nhiêu lượt nộp mỗi ngày và tổng cộng? Phase hiện tại là phase nào?
- Task 1 có coi abstract mang nhãn NEI là relevant không? Câu này quyết định định nghĩa `gold()` và mục tiêu fine-tune reranker.
- Điểm Task 1 DE và Task 2 (AR/DE) của lần nộp 0.3742 (submission 1094812) là bao nhiêu? Ảnh chụp chỉ có một cột điểm. *Cập nhật 11-12-2026:* `baseline` v2.2.0 (1098803) tái lập đúng AR T1 0.374241 và có đủ điểm chi tiết (AR T2 0.4311, DE T1 0.4046, DE T2 0.4519), nên tạm dùng làm điểm đại diện; xem `PROGRESS.md`.
- Notebook V2.0.0 và ZIP của submission 1094812 (`baseline`) và 1094394 (`qwen06`) đang ở đâu? Cần chúng để diff hai mốc đối chứng (E00 trong handoff).
- Manifest JSON của các run v2.1.0 trước đây có còn trên Kaggle không? Nếu còn, có thể lấy ngay `n_claims` dev và thời gian Qwen.
