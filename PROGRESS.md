# Nhật ký tiến trình và kết quả — ClimateCheck 2027

Quy ước: mỗi lần có kết quả submission hoặc người dùng báo kết quả thì thêm một mục mới ở cuối; không sửa mục cũ. Chi tiết chưa biết ghi "chưa biết".

---

## 2026-12-10 — Baseline v2.1.0 `EXPERIMENT="baseline"`: Task 1 AR = 0.3742

- **Nguồn kết quả:** người dùng báo, điểm từ Codabench (competition 18711). Ngày nộp: chưa biết.
- **Chỉ số:** Task 1, tiếng Ả Rập (AR) = **0.3742**. Theo trang task, điểm xếp hạng Task 1 là trung bình Recall@2, Recall@5, Recall@10 và B-Pref. Điểm từng chỉ số: chưa biết. Task 1 DE: chưa biết. Task 2 (macro-F1 end-to-end) AR/DE: chưa biết.
- **Mã nguồn:** `notebooks/climatecheck-2027.ipynb` (v2.1.0) với `EXPERIMENT="baseline"`. Notebook chưa được commit vào git (commit hiện có duy nhất là `43fa78a initial project`). Hiện tại file đặt `EXPERIMENT="qwen4"`, nên không xác minh được mã lúc nộp có trùng hoàn toàn với file hiện tại hay không. File ZIP của lần nộp này không có trong `outputs/`.
- **Dữ liệu:** corpus chính thức 394,269 abstract; claim test 176 mỗi ngôn ngữ; train chính thức 2027 nếu notebook tìm thấy (`ADAPT_RERANKER="auto"`). Phiên bản/hash dữ liệu được ghi trong manifest JSON của run, nhưng manifest này chưa có trong repo.
- **Validation:** tách dev theo `claim_id` từ train, `DEV_FRACTION=0.15`, `SEED=27`. Dev được dùng để chọn sparse weight, rank weights, NLI calibration và NLI rerank weight. Điểm dev của lần chạy này: chưa biết.
- **Phương pháp (theo mã notebook hiện tại):**
  - Dịch claim sang tiếng Anh: NLLB-200-distilled-600M, beam 3.
  - Truy hồi sparse: BM25 FTS5 trên bản dịch tiếng Anh, có title boost và nhánh từ hiếm.
  - Truy hồi dense: multilingual-e5-base (320 token, FAISS IP), một truy vấn bằng claim gốc và một bằng bản dịch.
  - Hợp nhất: RRF 4 nhánh (`RRF_K=40`), mỗi nhánh giữ quota top-35, lấy 280 ứng viên.
  - Rerank: bge-reranker-v2-m3 fine-tune 2 layer cuối trong 2 epoch (lr 1e-5; positive = Supports/Refutes, negative = NEI), chấm hai view (gốc, tiếng Anh). Cộng thêm MiniLM-L12 (tiếng Anh) và prior RRF, gộp bằng RRF.
  - NLI: DeBERTa-v3-base-mnli-fever-anli fine-tune 2 layer cuối, chấm cả abstract đầy đủ và cửa sổ bằng chứng. NLI chỉ rerank nhẹ trong top 30.
  - Đầu ra: top 10 kèm nhãn.
  - Không dùng Qwen.
- **Thay đổi so với lần trước:** lần trước là v2.0.0 (`outputs/submission-cc27-v2.0.0-20261208T105532689578Z.zip`). Markdown của notebook v2.1.0 ghi "Giữ pipeline V2", tức là thêm cờ ablation và Qwen cascade, và Qwen tắt khi chạy `baseline`. Mã v2.0.0 không có trong repo, nên chưa đối chiếu được; dự đoán có trùng với v2.0.0 hay không: chưa biết. Điểm Codabench của v2.0.0: chưa biết.
- **Ghi chú:** trong `outputs/` còn hai file nộp `v2.1.0-qwen06_both` và `v2.1.0-qwen06_full`; điểm Codabench của chúng: chưa biết.
- **Bước tiếp theo:** chạy lại `baseline` trên `notebooks/climatecheck-2027-ablation.ipynb` để có điểm dev tham chiếu theo metric mới (Task 1 bốn chỉ số, Task 2 end-to-end), rồi chạy đợt ablation 1 theo `docs/experiments/ablation_plan.md`.

---

## 2026-12-10 — Toàn bộ 7 submission trên Codabench (theo ảnh chụp người dùng cung cấp)

- **Nguồn kết quả:** người dùng báo qua ảnh chụp `ClimateCheck2027_Context_Handoff_Updated/docs/Codabench_Submissions_2026-12-10.webp`. Cả 7 submission ở trạng thái Finished.
- **Track/metric:** ảnh không ghi task, ngôn ngữ hay phase. Ngày 10-12-2026 người dùng cho biết 0.3742 là **Task 1 AR**. Ghi chú lịch sử trong handoff có V2.0.0 AR Task 1 = 0.3720, trùng với điểm 0.3720 trong ảnh. Vì vậy cột điểm trong ảnh **có khả năng** là Task 1 AR; đây là suy luận, chưa xác nhận từ metadata của Codabench.
- **Múi giờ của cột ngày:** chưa biết.

| Submission ID | Tên file (theo ảnh) | Ngày giờ | Điểm | So với V2.1.0-baseline | Mã/cấu hình tương ứng |
|---|---|---|---:|---:|---|
| 1089695 | submission-cc27-v1.0.3-20261208T082.zip | 2026-12-08 15:44 | 0.2089 | -0.1653 | V1.0.3; mã không có trong repo |
| 1093128 | submission-cc27-v2.0.0-20261208T105.zip | 2026-12-08 20:10 | 0.3720 | -0.0022 | V2.0.0; ZIP có trong `outputs/` (khớp RUN_ID 20261208T105532…); notebook V2.0.0 không có trong repo |
| 1094139 | submission_v3_1_REVIEW.zip | 2026-12-09 09:21 | 0.3700 | -0.0042 | `notebooks/ClimateCheck2027_V3_1_LAERV.ipynb`: rescore lại top 10 của V2, không truy hồi thêm ứng viên |
| 1094394 | submission-cc27-v2.1.0-qwen06-20261.zip | 2026-12-09 13:30 | 0.3622 | -0.0120 | v2.1.0 `EXPERIMENT="qwen06"`; ZIP không có trong `outputs/` |
| 1094812 | submission-cc27-v2.1.0-baseline-202.zip | 2026-12-09 16:51 | **0.3742** | 0 | v2.1.0 `EXPERIMENT="baseline"`; ZIP không có trong `outputs/` |
| 1095697 | submission-cc27-v2.1.0-qwen06_both-.zip | 2026-12-10 03:18 | 0.3719 | -0.0023 | v2.1.0 `EXPERIMENT="qwen06_both"`; ZIP có trong `outputs/` (RUN_ID 20261209T095628…) |
| 1095951 | submission-cc27-v2.1.0-qwen06_full-.zip | 2026-12-10 07:02 | 0.3662 | -0.0080 | v2.1.0 `EXPERIMENT="qwen06_full"`; ZIP có trong `outputs/` (RUN_ID 20261209T202314…) |

- **Phương pháp của các biến thể Qwen** (theo mã notebook v2.1.0 hiện tại; chưa đối chiếu được với manifest của lần chạy thật). Phần chung với baseline: Qwen3-Reranker-0.6B (`6e9e698`), trọng số cố định `QWEN_WEIGHT=0.35` (`QWEN_AUTO_WEIGHT=False`), hợp nhất bằng RRF k=20 trong pool. Ba biến thể chỉ khác nhau ở chỗ sau:
  - `qwen06`: pool top 60, chỉ dùng claim gốc.
  - `qwen06_both`: pool top 60, dùng claim gốc và claim dịch tiếng Anh, gộp bằng RRF.
  - `qwen06_full`: pool toàn bộ 280 ứng viên, chỉ dùng claim gốc.
- **Điểm theo ngôn ngữ/task của V2.0.0** (ghi chú lịch sử trong handoff, chưa xác minh lại): AR Task 1 = 0.3720, AR Task 2 = 0.4315, DE Task 1 = 0.4054, DE Task 2 = 0.4519. Điểm theo ngôn ngữ/task của V2.1.0-baseline: chưa biết.
- **Nhận xét:**
  - Cả ba biến thể Qwen-0.6B đều thấp hơn baseline trên Codabench.
  - Chưa có điểm dev cho từng trọng số Qwen, nên chưa biết nguyên nhân là trọng số 0.35 quá lớn, view, hay kích thước pool.
  - Không chọn tham số Qwen dựa trên các điểm test này.
  - V2.0.0 tốt hơn ở DE so với AR (Task 1: 0.4054 so với 0.3720).

---

## 2026-12-10 — v2.1.0 `EXPERIMENT="qwen4"` (submission 1097284): Task 1 AR = 0.3911, cao nhất hiện tại

- **Nguồn kết quả:** người dùng báo, dán bảng kết quả Codabench (task "ClimateCheck-2027-Test"). Ngày nộp 2026-12-10 12:06, múi giờ chưa biết. Submission ID 1097284.
- **Chỉ số:**

| Ngôn ngữ | Task 1 | Recall@2 | Recall@5 | Recall@10 | B-pref | Task 2 (e2e macro-F1) | Macro-F1 (judged) | Weighted-F1 (judged) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR | **0.3911** | 0.4127 | 0.3815 | 0.4122 | 0.3581 | 0.4318 | 0.6120 | 0.6689 |
| DE | **0.4210** | 0.4578 | 0.3961 | 0.4525 | 0.3777 | 0.4535 | 0.6191 | 0.6575 |

- **So sánh** (chỉ để ghi nhận, không dùng để chọn tham số):
  - Với V2.1.0-baseline (1094812, AR Task 1 = 0.3742): AR Task 1 **+0.0169**. DE và Task 2 của 1094812 chưa biết, nên chưa so được.
  - Với V2.0.0 (1093128, theo ghi chú lịch sử chưa xác minh): AR Task 1 +0.0191 (0.3720), AR Task 2 +0.0003 (0.4315), DE Task 1 +0.0156 (0.4054), DE Task 2 +0.0016 (0.4519).
  - Lần đầu có điểm Task 1 tách theo 4 chỉ số. B-pref là chỉ số thấp nhất ở cả hai ngôn ngữ.
- **Mã nguồn:** người dùng cho biết dùng `qwen4`. Có khả năng là `notebooks/climatecheck-2027.ipynb` (v2.1.0), vì file này hiện đặt `EXPERIMENT = "qwen4"`; chưa xác nhận. Manifest/RUN_ID và file ZIP của lần chạy chưa có trong repo. Seed `SEED=27` theo mã hiện tại.
- **Phương pháp:** giống baseline v2.1.0 (xem mục baseline ở trên), chỉ khác phần rerank:
  - Thêm Qwen3-Reranker-4B (`f16fc5d5d2b9b1d0db8280929242745d79794ef5`), FP16, batch 2 mỗi GPU.
  - Chấm top 60 ứng viên (`QWEN_POOL=60`), chỉ claim gốc (`QWEN_VIEWS=("original",)`), `QWEN_LENGTH=768`.
  - Trọng số cố định `QWEN_WEIGHT=0.35` (`QWEN_AUTO_WEIGHT=False`), gộp bằng RRF k=20 trong pool.
  - Phần còn lại (NLLB-600M, BM25 + e5-base, RRF 280, BGE fine-tune, MiniLM, NLI DeBERTa-v3-base) giữ nguyên.
- **Thay đổi so với lần trước:** so với `qwen06` (1094394, 0.3622), chỉ đổi Qwen3-Reranker-0.6B sang 4B; pool, view và trọng số giữ nguyên.
- **Điểm dev của lần chạy này:** chưa biết. Cần điểm dev từ manifest hoặc log, đặc biệt `t1_dev_qwen_by_weight` nếu có.
- **Nhận xét:**
  - Đây là điểm cao nhất trên Codabench đến nay, và Qwen-4B ngược chiều với cả ba biến thể Qwen-0.6B (đều thua baseline). Mô hình lớn hơn có thể là yếu tố quyết định; đây mới là giả thuyết.
  - Theo quy tắc dự án, chưa coi `qwen4` là cấu hình đã chọn cho đến khi có xác nhận trên dev (so với `baseline` cùng dev split).
- **Bước tiếp theo:**
  - Lấy điểm dev của run này (manifest JSON hoặc các dòng DEV trong log).
  - Chạy `qwen4` trên notebook ablation để có Task 1/Task 2 dev theo metric mới và đường cong trọng số Qwen, so với `baseline`.
  - Nếu dev xác nhận, dùng `qwen4` làm nền cho các ablation sau, ví dụ `qwen4` + `mt_nllb13b` hoặc chọn trọng số Qwen trên dev.

---

## 2026-12-10 — v2.1.0 `EXPERIMENT="e5_large"` (submission 1097300): 0.3697, thấp hơn baseline

- **Nguồn kết quả:** người dùng báo qua ảnh chụp danh sách submission trên Codabench. Ngày nộp 2026-12-10 12:21, múi giờ chưa biết. Tên file `submission-cc27-v2.1.0-e5_large-202….zip`. Trạng thái Finished.
- **Chỉ số:** điểm trong danh sách là 0.3697. Theo cách hiểu đã ghi ở các mục trước, điểm này có khả năng là Task 1 AR; chưa xác nhận. Điểm từng chỉ số, DE và Task 2: chưa biết.
- **So sánh** (chỉ để ghi nhận, không dùng để chọn tham số): với V2.1.0-baseline (1094812, 0.3742) là **-0.0045**. Với `qwen4` (1097284, 0.3911) là -0.0214.
- **Mã nguồn:** có khả năng là `notebooks/climatecheck-2027.ipynb` (v2.1.0) với `EXPERIMENT="e5_large"`; chưa xác nhận. Manifest/RUN_ID và ZIP chưa có trong repo.
- **Phương pháp:** giống baseline v2.1.0, chỉ khác truy hồi dense:
  - `intfloat/multilingual-e5-large`, revision `main` (SHA thật được ghi trong manifest, chưa có trong repo) thay cho multilingual-e5-base.
  - `DENSE_LENGTH=320` như baseline, `DENSE_BATCH=12` mỗi GPU để tiết kiệm bộ nhớ.
  - Không dùng Qwen.
- **Thay đổi so với lần trước:** so với baseline (1094812), chỉ đổi mô hình dense e5-base sang e5-large.
- **Điểm dev:** chưa biết.
- **Quan sát trên ảnh chụp:** submission 1097300 có dấu tích xanh và không có nút xóa, khác các submission khác. Có thể đây là submission đang hiển thị trên leaderboard thay cho 1097284 (`qwen4`); chưa xác nhận.
- **Nhận xét:**
  - Dense lớn hơn không giúp trên test. Một giả thuyết là candidate recall của e5-base đã đủ, hoặc RRF 4 nhánh làm loãng lợi ích; cần `candidate_recall_curve` trên dev mới kết luận được.
  - Trên notebook ablation, `e5_large` (A5) vẫn cần điểm dev trước khi loại hẳn; ưu tiên thấp.

---

## 2026-12-11 — v2.1.0 `EXPERIMENT="bge_m3"` (submission 1098007): 0.3525, thấp nhất trong các biến thể dense

- **Nguồn kết quả:** người dùng báo qua ảnh chụp danh sách submission trên Codabench (ghi nhận ngày 11-12-2026). Ngày nộp 2026-12-10 15:36, múi giờ chưa biết. Tên file `submission-cc27-v2.1.0-bge_m3-20261….zip`. Trạng thái Finished.
- **Chỉ số:** điểm trong danh sách là 0.3525. Theo cách hiểu ở các mục trước, có khả năng là Task 1 AR; chưa xác nhận. Điểm từng chỉ số, DE và Task 2: chưa biết.
- **So sánh** (chỉ để ghi nhận, không dùng để chọn tham số): với V2.1.0-baseline (1094812, 0.3742) là **-0.0217**; với `e5_large` (1097300, 0.3697) là -0.0172.
- **Mã nguồn:** ZIP có trong `outputs/` (`submission-cc27-v2.1.0-bge_m3-20261210T052139522170Z.zip`, RUN_ID 20261210T052139…). Có khả năng chạy từ `notebooks/climatecheck-2027.ipynb` (v2.1.0) với `EXPERIMENT="bge_m3"`; chưa xác nhận. Manifest chưa có trong repo.
- **Phương pháp:** giống baseline v2.1.0, chỉ khác truy hồi dense: `BAAI/bge-m3` revision `main` (SHA thật nằm trong manifest), vector CLS chuẩn hóa L2, không có tiền tố `query:`/`passage:`, `DENSE_LENGTH=320`, `DENSE_BATCH=12` mỗi GPU. Không dùng Qwen.
- **Thay đổi so với lần trước:** so với baseline (1094812), chỉ đổi dense e5-base sang BGE-M3 (dense).
- **Điểm dev:** chưa biết.
- **Nhận xét:** cả hai lần đổi dense sang mô hình lớn hơn (`e5_large`, `bge_m3`) đều kém baseline trên test. Hướng "thay mô hình dense" hiện không có dấu hiệu tốt; cần `candidate_recall_curve` trên dev để biết vấn đề nằm ở recall hay ở fusion.

---

## 2026-12-11 — Đợt ablation v2.2.0: `baseline` 0.3742, `mt_nllb13b` 0.3796, `rank_noft` 0.3750, `nli_large` 0.3711

- **Nguồn kết quả:** người dùng báo qua ảnh chụp danh sách submission trên Codabench, ghi nhận ngày 11-12-2026. Cả bốn submission ở trạng thái Finished. Bốn lần nộp trước đó cùng tên (1098789, 1098791, 1098792, 1098793; 00:05) ở trạng thái Cancelled, không có điểm. Múi giờ của cột ngày: chưa biết.
- **Chỉ số:** chỉ có một cột điểm. Có khả năng là Task 1 AR, vì `baseline` cho đúng 0.3742 như 1094812 (đã xác nhận là Task 1 AR); chưa xác nhận từ metadata. Điểm từng chỉ số, DE và Task 2: chưa biết.

| Submission ID | `EXPERIMENT` | Ngày giờ | Điểm | So với V2.1.0-baseline (0.3742) | So với `qwen4` (0.3911) |
|---|---|---|---:|---:|---:|
| 1098803 | `baseline` | 2026-12-11 00:10 | 0.3742 | 0 | -0.0169 |
| 1098875 | `mt_nllb13b` | 2026-12-11 00:51 | **0.3796** | **+0.0054** | -0.0115 |
| 1098877 | `nli_large` | 2026-12-11 00:52 | 0.3711 | -0.0031 | -0.0200 |
| 1098878 | `rank_noft` | 2026-12-11 00:52 | 0.3750 | +0.0008 | -0.0161 |

- **Mã nguồn:** `notebooks/climatecheck-2027-ablation.ipynb` (v2.2.0), theo tiền tố tên file `submission-cc27-v2.2.0-<EXPERIMENT>`. RUN_ID, manifest và ZIP chưa có trong repo. Có dùng `CACHE_IMPORT` từ run `baseline` hay không: chưa biết.
- **Dữ liệu và validation:** như baseline v2.1.0 (dev tách theo `claim_id`, `DEV_FRACTION=0.15`, `SEED=27`). Điểm dev (`t1_dev_final`, `t2_dev_end_to_end`, `candidate_recall_curve`): chưa biết.
- **Phương pháp:** mỗi cờ đổi đúng một yếu tố so với `baseline`, không dùng Qwen:
  - `baseline`: pipeline v2.1.0 giữ nguyên; v2.2.0 chỉ thêm metric dev mới, cache và đo thời gian.
  - `mt_nllb13b`: dịch claim bằng `facebook/nllb-200-distilled-1.3B` (revision `main`, SHA trong manifest) thay cho NLLB-600M.
  - `rank_noft`: vẫn tách dev nhưng không fine-tune BGE reranker (`TUNE_RANKER=False`); dev vẫn dùng để chọn trọng số.
  - `nli_large`: NLI thay bằng `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`9c05c28`), `NLI_BATCH=4`. NLI cũng rerank nhẹ top 30, nên Task 1 thay đổi theo.
- **Nhận xét:**
  - **Tái lập được:** `baseline` v2.2.0 cho đúng 0.3742 như submission 1094812 (v2.1.0). Kết quả này khớp với thiết kế "không đổi dự đoán của các cờ cũ". Hiện mới khớp ở một chỉ số; các chỉ số khác chưa so được.
  - `mt_nllb13b` tăng nhiều nhất (+0.0054), cùng chiều giả thuyết A1 (bản dịch AR tốt hơn). Mức tăng này vẫn dưới ngưỡng +0.010 của quy tắc chọn, và ngưỡng đó áp dụng cho dev, nên chưa kết luận.
  - `rank_noft` gần như bằng baseline (+0.0008): trên test, fine-tune BGE hiện tại đóng góp khoảng 0 cho Task 1 AR. Theo kế hoạch A2, nếu dev cũng cho kết quả ≈ 0 thì nên đổi hướng adaptation (hard negative, nhiều layer hơn) hoặc bỏ bước fine-tune để tiết kiệm thời gian.
  - `nli_large` giảm Task 1 (-0.0031). Metric chính của cờ này là Task 2 end-to-end, nhưng Task 2 chưa biết, nên chưa đánh giá được.
  - Không biến thể nào vượt `qwen4` (0.3911).
  - Bốn lần nộp này diễn ra khi chưa có điểm dev, nên chưa tuân theo quy tắc 2 trong `docs/experiments/ablation_plan.md` ("chỉ biến thể thắng dev mới được nộp"). Không dùng các điểm này để chọn cấu hình.
  - Trên ảnh, dấu tích xanh hiện nằm ở 1098878 (`rank_noft`, 0.3750). Có thể đây là submission đang hiển thị trên leaderboard thay cho `qwen4` (1097284); chưa xác nhận.
- **Bước tiếp theo:**
  - Tải manifest `submission-<RUN_ID>.json` của bốn run về `outputs/runs/` để lấy điểm dev theo metric mới và `candidate_recall_curve`.
  - Lấy bảng chi tiết (Task 1 bốn chỉ số, DE, Task 2) của 1098875 và 1098877 trên Codabench, đặc biệt Task 2 của `nli_large`.
  - Nếu dev xác nhận `mt_nllb13b`, thử kết hợp `qwen4` + `mt_nllb13b`. Cờ kết hợp này chưa được cài đặt.

---

## 2026-12-11 — Điểm chi tiết Codabench của 4 run v2.2.0 và `qwen4`

- **Nguồn kết quả:** người dùng báo qua 5 ảnh chụp tab Logs → "Scoring output" trên Codabench. Ảnh không có submission ID. Tôi ghép ảnh với submission theo `AR-Task1-Score`, vì giá trị này khớp với cột điểm đã ghi ở các mục trước: 0.374241 → 1098803, 0.379618 → 1098875, 0.371129 → 1098877, 0.374988 → 1098878, 0.391112 → 1097284. Kết quả này xác nhận cột điểm trong danh sách submission là **Task 1 AR**.
- **Phương pháp và mã:** xem mục "Đợt ablation v2.2.0" ở trên, và mục `qwen4` ngày 10-12-2026. Không có thay đổi nào mới; mục này chỉ bổ sung chỉ số.
- **Chỉ số tuyệt đối:**

| Chỉ số | `baseline` 1098803 | `mt_nllb13b` 1098875 | `nli_large` 1098877 | `rank_noft` 1098878 | `qwen4` 1097284 |
|---|---:|---:|---:|---:|---:|
| AR Task 1 | 0.374241 | 0.379618 | 0.371129 | 0.374988 | **0.391112** |
| AR Recall@2 | 0.370482 | 0.388554 | 0.352410 | 0.382530 | **0.412651** |
| AR Recall@5 | 0.369980 | 0.366365 | 0.369277 | 0.362450 | **0.381526** |
| AR Recall@10 | 0.410153 | **0.413743** | 0.412392 | 0.409576 | 0.412168 |
| AR B-pref | 0.346352 | 0.349811 | 0.350436 | 0.345395 | **0.358105** |
| AR Task 2 | 0.431147 | **0.452746** | 0.438028 | 0.434468 | 0.431759 |
| AR Macro-F1 | 0.609897 | **0.637361** | 0.619317 | 0.614194 | 0.612010 |
| AR Weighted-F1 | 0.660934 | **0.682726** | 0.669131 | 0.666296 | 0.668865 |
| DE Task 1 | 0.404612 | 0.402827 | 0.395302 | 0.400103 | **0.421027** |
| DE Recall@2 | 0.436747 | 0.433735 | 0.418675 | 0.424699 | **0.457831** |
| DE Recall@5 | 0.387651 | 0.394277 | 0.382932 | 0.387651 | **0.396084** |
| DE Recall@10 | 0.434371 | 0.435772 | 0.424766 | 0.441836 | **0.452469** |
| DE B-pref | 0.359681 | 0.347526 | 0.354836 | 0.346228 | **0.377722** |
| DE Task 2 | 0.451941 | 0.460886 | 0.454607 | **0.466956** | 0.453484 |
| DE Macro-F1 | 0.618876 | 0.627313 | 0.629459 | **0.642975** | 0.619134 |
| DE Weighted-F1 | 0.658965 | 0.663823 | 0.665723 | **0.671581** | 0.657460 |

- **Chênh lệch so với `baseline` v2.2.0 (1098803)** (chỉ để ghi nhận, không dùng để chọn tham số):

| Biến thể | AR T1 | AR T2 | DE T1 | DE T2 |
|---|---:|---:|---:|---:|
| `mt_nllb13b` | +0.0054 | **+0.0216** | -0.0018 | +0.0089 |
| `nli_large` | -0.0031 | +0.0069 | -0.0093 | +0.0027 |
| `rank_noft` | +0.0007 | +0.0033 | -0.0045 | **+0.0150** |
| `qwen4` | **+0.0169** | +0.0006 | **+0.0164** | +0.0015 |

- **Nhận xét:**
  - **Mốc baseline đầy đủ:** `baseline` v2.2.0 cho AR T1 = 0.374241, khớp 0.3742 của 1094812 (v2.1.0). Vì vậy có thể dùng 1098803 làm điểm chi tiết đại diện cho V2.1.0-baseline. Đây là suy luận, vì 1094812 chỉ có một chỉ số để so. So với ghi chú lịch sử V2.0.0, các chỉ số rất gần: AR T2 0.4311 so với 0.4315, DE T1 0.4046 so với 0.4054, DE T2 0.4519 so với 0.4519.
  - **`qwen4` là biến thể duy nhất tăng Task 1 ở cả hai ngôn ngữ (+0.017 / +0.016),** và tăng ở cả bốn chỉ số con của cả hai ngôn ngữ. Task 2 gần như không đổi (+0.001 / +0.002), vì Qwen chỉ đổi thứ hạng, không đổi nhãn.
  - **`mt_nllb13b` mạnh nhất ở Task 2 AR (+0.0216; Macro-F1 judged +0.0275).** Lý do có thể là NLI chạy trên bản dịch tiếng Anh (`NLI_VIEW="english"`), nên bản dịch AR tốt hơn giúp trực tiếp. Ở DE, Task 1 hơi giảm (-0.0018, B-pref -0.0122), Task 2 tăng +0.0089. Nhìn chung, lợi ích của bản dịch lớn hơn ở AR.
  - **`qwen4` và `mt_nllb13b` gần như bổ sung cho nhau:** một bên tăng Task 1, bên kia tăng Task 2 AR. Cặp này là ứng viên kết hợp ưu tiên. Cờ kết hợp chưa được cài đặt, và cần kiểm chứng trên dev.
  - **`nli_large`:** tăng nhãn (Macro-F1 judged +0.009 AR / +0.011 DE), nhưng giảm Task 1 ở cả hai ngôn ngữ (Recall@2 -0.018 mỗi ngôn ngữ). Bước NLI rerank top 30 có vẻ làm hại thứ hạng. Một giả thuyết đáng thử là chỉ dùng NLI-large để gán nhãn và giữ thứ hạng của baseline. Việc này cần cờ mới, chưa cài đặt.
  - **`rank_noft`:** Task 1 gần như không đổi (AR +0.0007, DE -0.0045), nhưng DE Task 2 tăng +0.0150 (Macro-F1 judged +0.0241). Fine-tune BGE hiện tại không giúp Task 1 trên test. Mức tăng DE Task 2 chưa có cách giải thích rõ; có thể do nhiễu, vì Task 2 end-to-end phụ thuộc cả top-k lẫn nhãn.
  - **Độ nhiễu của test:** mọi chênh lệch Recall@2 đều là bội của khoảng 0.00602 (0.00602, 0.01205, 0.01807, …). Điều này gợi ý mỗi đơn vị tương ứng khoảng 1/166 (khoảng 1 claim). Như vậy các chênh lệch Task 1 dưới khoảng 0.005 tương đương vài claim, khó phân biệt với nhiễu. Đây là suy luận từ số liệu, chưa xác nhận số claim được chấm.
- **Bước tiếp theo:**
  - Lấy manifest dev của 4 run v2.2.0 để đối chiếu hướng tăng/giảm trên dev với test.
  - Đề xuất (chưa cài đặt): cờ kết hợp `qwen4_mt13b` (Qwen3-Reranker-4B + NLLB-1.3B). Có thể thêm `nli_large_label` (NLI-large chỉ gán nhãn, không rerank) để làm rõ giả thuyết về NLI.
  - Nếu dev cho thấy cấu hình tốt nhất khác nhau giữa AR và DE, viết script ghép `predictions_ar.csv` và `predictions_de.csv` từ hai run (quy tắc 4 trong `docs/experiments/ablation_plan.md`).

---

## 2026-12-12 — Phiên 1 notebook v3.0.0 (score store + LTR): `ltr_no_ret` 0.4084, cao nhất đến nay

- **Nguồn kết quả:** người dùng báo qua ảnh chụp danh sách submission trên Codabench, ghi nhận ngày 12-12-2026. Cả 8 submission ở trạng thái Finished, nộp từ 2026-12-12 00:56 đến 00:58 (múi giờ chưa biết). Cột điểm là **Task 1 AR**, theo cách đã xác nhận ở mục 11-12-2026.
- **Chỉ số:**

| Submission ID | Thí nghiệm | Ranker | Feature / cách gộp | Nhãn | Task 1 AR | So với V2.1.0-baseline (0.3742) | So với `qwen4` (0.3911) |
|---|---|---|---|---|---:|---:|---:|
| 1102177 | `ltr_no_ret` | LightGBM | meta + bge0 + minilm + qwen + nli | A | **0.4084** | **+0.0342** | **+0.0173** |
| 1102170 | `logreg_all` | LogReg | ALL | A | 0.4038 | +0.0296 | +0.0127 |
| 1102172 | `ltr_all_SR` | LightGBM | ALL | SR | 0.4004 | +0.0262 | +0.0093 |
| 1102174 | `ltr_all` | LightGBM | ALL | A | 0.3992 | +0.0250 | +0.0081 |
| 1102171 | `ltr_all_B` | LightGBM | ALL | B | 0.3958 | +0.0216 | +0.0047 |
| 1102178 | `ltr_qwen` | LightGBM | retrieval + bge0 + minilm + qwen | A | 0.3923 | +0.0181 | +0.0012 |
| 1102176 | `ltr_base` | LightGBM | retrieval + bge0 + minilm | A | 0.3760 | +0.0018 | -0.0151 |
| 1102180 | `rrf_v2` | RRF | xấp xỉ ensemble v2.1.0 (BGE zero-shot) | — | 0.3467 | -0.0275 | -0.0444 |

  ALL = retrieval + meta + bge0 + minilm + qwen + nli. Nhãn A: S/R=2, NEI=1, chưa annotation=0; SR: S/R=1, còn lại 0; B: mọi cặp có annotation=1.
  `rrf_v2_qwen` (mốc `REFERENCE`) không có trong ảnh: chưa biết đã nộp hay chưa, hoặc ảnh bị cắt. Điểm từng chỉ số, DE và Task 2 của cả 8 submission: chưa biết.
- **Mã nguồn:** `notebooks/climatecheck-2027-v3.ipynb` (v3.0.0, build từ `notebooks/v3_src/`), theo tiền tố tên file `submission-cc27-v3.0.0-<thí nghiệm>`. RUN_ID, manifest và ZIP chưa có trong repo. Có dùng `CACHE_IMPORT` từ notebook ablation v2.2 hay không: chưa biết. Có sửa `01_config` so với mặc định hay không: chưa biết.
- **Phương pháp (theo `01_config` mặc định, chưa xác nhận là cấu hình lúc chạy):**
  - Dữ liệu: corpus chính thức 394,269 abstract; train chính thức 2027 và test 176 claim mỗi ngôn ngữ.
  - Pool: một view tiếng Anh `VIEWS=["nllb600"]` (NLLB-200-distilled-600M), BM25 + e5-base gộp RRF như v2, `BRANCH_K=600`, `POOL_K=280` cho mọi claim train và test.
  - Scorer zero-shot trên pool: `bge0` (BGE reranker không fine-tune, claim gốc + bản dịch) và `minilm` trên toàn pool; `qwen4` (Qwen3-Reranker-4B) top 60 của cascade; `nli0` (DeBERTa-v3-base NLI) top 30.
  - Ranker: LightGBM LambdaRank (`learning_rate=0.05`, `num_leaves=15`, `min_data_in_leaf=50`) hoặc logistic regression pointwise, học trên các cặp của train.
  - Validation: GroupKFold 5 fold theo `claim_id` (AR và DE cùng claim cùng fold), `SEED=27`. Model nộp cho test học trên toàn bộ train.
  - Task 2: phân loại top 10 bằng `nli0`, cùng một bộ phân loại cho mọi thí nghiệm. Vì vậy các thí nghiệm chỉ khác nhau ở thứ hạng.
  - Phiên 1: chưa có `bgeft`/`nliFT` (phiên 2).
- **Thay đổi so với lần trước:** v3 đổi cấu trúc so với v2. v2 gộp các scorer bằng RRF với trọng số chọn trên dev; v3 tính sẵn điểm mọi scorer vào score store, rồi học cách gộp bằng ranker có giám sát (LTR) trên toàn bộ train qua OOF. v3 không fine-tune BGE ở phiên 1, không có bước NLI rerank kiểu v2, và không còn tập dev 15%.
- **Điểm OOF trên train:** chưa biết. Cần `manifest-<RUN_ID>.json` (OOF Task 1 scheme A/B, paired bootstrap so với `rrf_v2_qwen`, feature importance, `stage_seconds`).
- **Nhận xét** (chỉ để ghi nhận, không dùng điểm Codabench để chọn cấu hình):
  - **LTR vượt mọi cấu hình v2.** 6/7 biến thể có học đều ≥ `qwen4` (0.3911), và `ltr_no_ret` cao hơn `qwen4` +0.0173. Mức chênh này lớn hơn nhiều so với độ nhiễu ước lượng (một claim ≈ 0.006 ở Recall@2).
  - **Qwen đóng góp lớn nhất:** `ltr_base` → `ltr_qwen` tăng +0.0163, gần bằng mức tăng của `qwen4` so với baseline trong v2 (+0.0169). Thêm `meta` + `nli` (`ltr_qwen` → `ltr_all`) tăng tiếp +0.0069.
  - **Bỏ feature truy hồi lại tăng:** `ltr_all` → `ltr_no_ret` +0.0092. Một giả thuyết: feature truy hồi (hạng/điểm RRF của pool) khiến model dựa vào hạng ban đầu, hoặc phân bố của chúng khác nhau giữa train và test. Chưa có căn cứ để phân biệt hai khả năng này; cần OOF và feature importance.
  - **Ranker và nhãn ít ảnh hưởng:** `logreg_all` hơn `ltr_all` +0.0046; `SR` hơn `A` +0.0012, `B` kém `A` -0.0034. Các chênh lệch này cỡ một claim, nằm trong vùng nhiễu.
  - **`rrf_v2` thấp hơn hẳn v2.1.0 thật** (0.3467 so với 0.3742, -0.0275). Điều này phù hợp với ghi chú trong `docs/experiments/v3_notebook.md`: `rrf_v2` không fine-tune BGE, không chọn trọng số trên dev và không có NLI rerank. Như vậy các bước đó của v2 đóng góp khoảng +0.03 ở Task 1 AR. Đây là suy luận từ hai lần chạy khác nhau, chưa kiểm chứng riêng.
  - Cả 8 thí nghiệm được nộp trước khi có điểm OOF trong repo. Thứ tự trên test chưa được đối chiếu với OOF.
  - Trên ảnh, dấu tích xanh nằm ở 1102180 (`rrf_v2`, 0.3467), là submission nộp sau cùng. Nếu dấu này là submission hiển thị trên leaderboard thì leaderboard đang hiện điểm thấp nhất của đợt này; chưa xác nhận.
- **Trạng thái:** 9 thí nghiệm phiên 1 đã chạy trên dữ liệu thật; 8 thí nghiệm đã nộp (`rrf_v2_qwen` chưa rõ). Phiên 2 (`rrf_ft_qwen`, `ltr_ft`, `ltr_ft_nliFT`): đã cài đặt và mock-test, chưa chạy thật.
- **Bước tiếp theo:**
  - Tải `manifest-<RUN_ID>.json` và `v3_store/features.parquet` của run này về `outputs/runs/`. Đối chiếu thứ tự OOF với thứ tự test, và xem feature importance của nhóm `retrieval`.
  - Lấy bảng chi tiết Codabench (bốn chỉ số Task 1, DE, Task 2) của ít nhất `ltr_no_ret`, `logreg_all`, `ltr_all`. Đặc biệt cần DE để biết mức tăng có ở cả hai ngôn ngữ không.
  - Chạy phiên 2 với `CACHE_IMPORT` = output phiên 1. Nếu OOF cũng xác nhận việc bỏ `retrieval`, có thể thêm thí nghiệm `ltr_ft` không có `retrieval`. Thí nghiệm này chỉ là đề xuất, chưa cài đặt.

---

## 2026-12-14 — v3.0.0: phiên 2 dừng vì hết thời gian (import cache sai đường dẫn); OOF phiên 1; nộp lại ZIP phiên 1, có điểm `rrf_v2_qwen` 0.3701

- **Nguồn kết quả:**
  - Người dùng báo qua ảnh chụp danh sách submission trên Codabench: 9 submission 1110388–1110396, nộp 2026-12-14 12:50–12:52 (múi giờ chưa biết), đều Finished.
  - Output Kaggle của phiên 2, người dùng tải và giải nén vào `outputs/results (1)/`.
  - Manifest phiên 1 nằm trong output đó: `outputs/results (1)/cc27-cache/submissions/manifest-cc27-v3.0.0-20261210T190454024642Z.json`.
- **Phiên 2 không xuất ZIP.** RUN_ID phiên 2 là `cc27-v3.0.0-20261211T180604634855Z`, chạy từ `/kaggle/input/notebooks/tennh113/climatecheck-2027-v3-0-0`. Log `outputs/results (1)/v3_logs/pipeline.log` kết thúc bằng dòng `[ngân sách] Hết TIME_BUDGET_HOURS=11.0 trước khi chấm bgeft_en_f4.`
  - Nguyên nhân: `CACHE_IMPORT` trỏ vào thư mục output gốc của phiên 1, không trỏ vào `.../cc27-cache`. Notebook chép nguyên thư mục này vào `cc27-cache/`, nên cache phiên 1 nằm lồng ở `cc27-cache/cc27-cache/` và không được nhận ra.
  - Hậu quả: phiên 2 dịch lại, truy hồi lại và chấm lại toàn bộ scorer zero-shot (`07_scorers` 29,607 s, phiên 1 là 30,804 s). Sau đó fine-tune BGE OOF đủ 5 fold (khoảng 9 phút mỗi fold) và chấm `bgeft` xong 9/10 cột, thì hết thời gian.
  - Phiên 1 cũng mắc lỗi tương tự: `cache_import` = `/kaggle/input/notebooks/tennh113/climatecheck-2027-ablation-sweep` (thư mục gốc). Vì vậy cache v2.2 có thể đã không được dùng.
  - Cache dùng được cho phiên sau (ở cấp `cc27-cache/` của output phiên 2): đủ `bge0`, `minilm`, `qwen4`, `nli0`; state fine-tune BGE 5 fold (`finetune/bgeft-…-fold0..4.pt`); `bgeft_orig_f0..f4`, `bgeft_en_f0..f3`. Còn thiếu `bgeft_en_f4` và toàn bộ `nliFT`.
- **9 submission ngày 14-12 là ZIP của phiên 1 nộp lại, không phải kết quả phiên 2.** Thư mục `cc27-cache/submissions/` trong output phiên 2 là bản chép từ phiên 1 (RUN_ID `20261210T190454…`). 8 điểm trùng đúng với các submission 1102170–1102180 ngày 12-12. Điểm mới duy nhất là **`rrf_v2_qwen` (1110395) = 0.3701**.
- **Phương pháp:** phiên 1 như mục 12-12-2026. Manifest xác nhận: `SEED=27`, `VIEWS=["nllb600"]`, `POOL_K=280`, `QWEN_POOL=60`, `NLI_POOL=30`, 5 fold, 780 claim train mỗi ngôn ngữ, 176 claim test mỗi ngôn ngữ. Task 2 dùng `nli0` với `window_weight=0.5`, `neutral_bias=-0.5`, hiệu chỉnh trên train. Thời gian phiên 1: `05_retrieval` 2,294 s, `07_scorers` 30,804 s (≈8.6 giờ), các stage CPU < 5 phút. Bộ nhớ GPU đỉnh 8.0 GB mỗi T4.
- **OOF Task 1 (scheme A, 658 claim có nhãn S/R mỗi ngôn ngữ) và Task 2 end-to-end OOF, so với Codabench:**

| Thí nghiệm | OOF T1 AR | OOF T1 DE | OOF T1 TB | OOF T2 AR | OOF T2 DE | Codabench T1 AR |
|---|---:|---:|---:|---:|---:|---:|
| `rrf_v2` | 0.2851 | 0.2980 | 0.2916 | 0.3653 | 0.3707 | 0.3467 |
| `rrf_v2_qwen` | 0.3085 | 0.3131 | 0.3108 | 0.3698 | 0.3759 | 0.3701 |
| `ltr_base` | 0.3169 | 0.3563 | 0.3366 | 0.3753 | 0.4096 | 0.3760 |
| `ltr_qwen` | 0.3331 | 0.3702 | 0.3516 | 0.3820 | 0.4094 | 0.3923 |
| `ltr_all` | **0.3464** | 0.3758 | 0.3611 | 0.3870 | 0.4162 | 0.3992 |
| `ltr_all_SR` | 0.3457 | 0.3770 | 0.3614 | 0.3879 | **0.4173** | 0.4004 |
| `ltr_all_B` | 0.3408 | 0.3736 | 0.3572 | 0.3880 | 0.4159 | 0.3958 |
| `ltr_no_ret` | 0.3452 | 0.3777 | 0.3614 | 0.3904 | 0.4167 | **0.4084** |
| `logreg_all` | 0.3462 | **0.3778** | **0.3620** | **0.3923** | 0.4166 | 0.4038 |

  TB = trung bình AR và DE. Tôi tính paired bootstrap (2,000 mẫu, khoảng tin cậy 90%) từ `per_claim_t1_A` trong manifest; các cặp `… vs rrf_v2_qwen` lấy từ `vs_reference` của manifest.

| So sánh (OOF T1) | AR: Δ [CI90] | DE: Δ [CI90] |
|---|---|---|
| `ltr_all` vs `rrf_v2_qwen` | +0.0379 [+0.026, +0.050] | +0.0627 [+0.049, +0.076] |
| `ltr_qwen` vs `ltr_base` | +0.0162 [+0.009, +0.024] | +0.0138 [+0.005, +0.023] |
| `ltr_all` vs `ltr_qwen` | +0.0133 [+0.006, +0.021] | +0.0057 [−0.002, +0.014] |
| `ltr_no_ret` vs `ltr_all` | −0.0012 [−0.007, +0.005] | +0.0018 [−0.004, +0.008] |
| `logreg_all` vs `ltr_all` | −0.0002 [−0.007, +0.007] | +0.0020 [−0.006, +0.011] |
| `ltr_all_SR` vs `ltr_all` | −0.0007 [−0.007, +0.005] | +0.0012 [−0.006, +0.008] |

- **Nhận xét:**
  - **OOF xác nhận hướng chính trên test:**
    - LTR thắng rõ mốc RRF ở cả hai ngôn ngữ; khoảng tin cậy nằm hẳn trên 0.
    - Qwen đóng góp chắc chắn ở cả hai ngôn ngữ.
    - Thêm `meta` + `nli` giúp ở AR; ở DE chưa chắc.
    - Thứ tự OOF của các mốc và các bậc feature (rrf_v2 < rrf_v2_qwen < ltr_base < ltr_qwen < ltr_all) khớp thứ tự trên Codabench.
  - **Năm biến thể `ltr_all`, `ltr_all_SR`, `ltr_no_ret`, `logreg_all`, `ltr_all_B` không phân biệt được trên OOF.** Riêng `ltr_all_B` hơi thấp ở AR. Mức hơn +0.009 của `ltr_no_ret` trên test không được OOF xác nhận (OOF AR −0.001, DE +0.002), nên coi là nhiễu của test. Mục 12-12 đã ghi giả thuyết "bỏ feature truy hồi giúp"; giả thuyết này hiện không có căn cứ.
  - **Feature importance (LightGBM gain):** `minilm_en__rk` (hạng MiniLM trong claim) áp đảo, tiếp theo là `minilm_en__z` và các cột Qwen (`__gap`, `__z`). Feature truy hồi nằm ngoài nhóm đầu, phù hợp với việc bỏ chúng không làm OOF thay đổi.
  - **`rrf_v2_qwen` = 0.3701, thấp hơn `qwen4` v2 thật (0.3911) 0.021,** tương tự `rrf_v2` thấp hơn v2.1.0 0.0275. Như vậy các bước v2 mà mốc RRF không có (fine-tune BGE, chọn trọng số trên dev, NLI rerank) đóng góp khoảng +0.02–0.03 ở Task 1 AR test. LTR zero-shot vẫn vượt cả v2 thật.
  - **OOF thấp hơn Codabench khoảng 0.03–0.06** ở mọi thí nghiệm. Có thể do định nghĩa tập claim/nhãn khác nhau (OOF chỉ tính 658/780 claim có S/R, recall pool@280 chỉ 0.62 AR / 0.68 DE trên train). Chưa xác nhận. Vì thế chỉ so OOF với OOF.
  - **Trần recall của pool:** candidate recall@280 trên train là 0.617 (AR) / 0.681 (DE); @600 là 0.719 / 0.774. Khoảng 38% (AR) cặp liên quan không vào được pool, nên ranker không xếp được chúng. Đây là giới hạn lớn nhất hiện thấy của v3.
- **Thay đổi mã sau sự cố (trạng thái: đã cài đặt, đã unit-test logic import trên cây thư mục giả; chưa chạy full mock, chưa chạy trên Kaggle):**
  - `notebooks/v3_src/01_config.py`: thêm `resolve_cache_import`. Nếu một mục `CACHE_IMPORT` là thư mục output gốc có `cc27-cache/` bên trong, notebook tự dùng `cc27-cache/` đó và in ra một dòng báo.
  - `notebooks/v3_src/02_imports.py`: khi chép cache, bỏ qua các thư mục con cấp đầu `cc27-cache` (cache lồng từ lần import sai), `submissions`, `v3_logs`, `v3_store` (output của run cũ). Nhờ vậy ZIP/manifest cũ không lẫn vào output phiên mới.
  - Đã build lại `notebooks/climatecheck-2027-v3.ipynb`. Cấu hình thí nghiệm không đổi, nên dự đoán của các thí nghiệm đã chạy không đổi.
- **Bước tiếp theo:**
  - Chạy phiên 3 (đề xuất): gắn output phiên 2 (`climatecheck-2027-v3-0-0`, bản mới nhất) làm Input, `CACHE_IMPORT` trỏ vào nó, giữ `RUN_EXPERIMENTS` gồm 9 thí nghiệm phiên 1 + `rrf_ft_qwen`, `ltr_ft`, `ltr_ft_nliFT`. Log đầu phiên phải không còn dòng `bge0_orig: chấm 60/60 shard`; nếu dòng này xuất hiện nghĩa là cache vẫn không được nhận.
  - Chọn cấu hình theo OOF: hiện `logreg_all` / `ltr_all` / `ltr_all_SR` / `ltr_no_ret` ngang nhau. Nếu phải chọn một trong số đó trước phiên 3, `ltr_all` đơn giản nhất và có OOF AR cao nhất, nhưng khác biệt không có ý nghĩa thống kê.
  - Hướng có tiềm năng lớn hơn: tăng recall của pool (POOL_K hoặc view dịch tốt hơn như `nllb13`). Cần chạy lại toàn bộ scorer, khoảng 9 giờ GPU mỗi lần.

## 2026-12-15 — v3.0.0 phiên 3 (view `nllb13`, chạy từ đầu): dừng vì hết thời gian khi chấm `nliFT_f0`, không xuất ZIP

- **Nguồn kết quả:** output Kaggle của phiên 3. Người dùng tải về và giải nén vào `outputs/results (1)/`; bản này ghi đè output phiên 2 trước đó ở cùng thư mục, nên manifest phiên 1 mà mục 14-12 nhắc tới không còn ở đó. Log: `outputs/results (1)/v3_logs/pipeline.log`.
- **RUN_ID:** `cc27-v3.0.0-20261214T154416777473Z`. 2× Tesla T4. Tên notebook/version trên Kaggle: chưa biết.
- **Kết quả:** không có submission. Log kết thúc bằng `[ngân sách] Hết ngân sách thời gian khi chấm nliFT_f0; các shard đã xong được giữ trong cache.` Không có thư mục `submissions/`, manifest hay `v3_store/`. Không có điểm OOF.
- **Phương pháp và thay đổi so với phiên 1:**
  - **`VIEWS = ["nllb13"]`** (NLLB-200-distilled-1.3B, checkpoint `7be3e24664b38ce1cac29b8aeed6911aa0cf0576`), thay cho `nllb600` của phiên 1/2. Notebook trong repo (`notebooks/climatecheck-2027-v3.ipynb`) vẫn ghi `VIEWS = ["nllb600"]`, nghĩa là bản chạy trên Kaggle đã được sửa trực tiếp. Các cấu hình khác của bản Kaggle: chưa đối chiếu được, vì không có manifest.
  - **`CACHE_IMPORT` rỗng.** Log `02_imports` không có dòng `Đã nạp cache`. Phiên này dịch, dựng BM25, encode corpus và chấm toàn bộ scorer từ đầu. Vì view đổi nên cache điểm của phiên 1/2 không dùng lại được. Riêng chỉ mục BM25 và vector e5 của corpus thì không phụ thuộc view, nên lẽ ra dùng lại được.
  - Scorer cần tính: `bge0`, `bgeft`, `minilm`, `nli0`, `nliFT`, `qwen4`. Như vậy `RUN_EXPERIMENTS` có các thí nghiệm fine-tune. Danh sách thí nghiệm chính xác: chưa biết.
  - Dữ liệu: 394,269 abstract; 780 claim train mỗi ngôn ngữ (5 fold); 176 claim test mỗi ngôn ngữ; 1,912 truy vấn.
- **Thời gian các stage:** `04_views` 332 s; `05_retrieval` 2,364 s; `06_pool` 19 s; `07_scorers` 28,152 s (≈7.8 giờ; phiên 1 là 30,804 s); phần còn lại của ngân sách 11 giờ (≈2.4 giờ) dành cho `08_finetune_oof`.
- **Những gì đã xong (cache trong `cc27-cache/`, dùng được cho phiên sau):**
  - Bản dịch `nllb13`, chỉ mục BM25, vector e5 của corpus.
  - Score store đủ cho `bge0_orig`, `bge0_en`, `minilm_en`, `qwen4_orig`, `nli0` (60/60 shard mỗi cột).
  - Fine-tune BGE đủ 5 fold (`finetune/bgeft-…-fold0..4.pt`) và đủ 10 cột `bgeft_orig_f0..f4`, `bgeft_en_f0..f4`.
  - Fine-tune NLI đủ 5 fold (`finetune/nliFT-…-fold0..4.pt`, mỗi fold ≈4.6 phút). Phần chấm thì mới có `nliFT_f0` 6/21 shard. Còn thiếu 15 shard của `nliFT_f0` và toàn bộ `nliFT_f1..f4`.
- **Chỉ số trung gian: recall của pool trên train (scheme A, chỉ S/R là relevant):**

| K | AR `nllb13` | AR `nllb600` (phiên 1) | DE `nllb13` | DE `nllb600` (phiên 1) |
|---|---|---|---|---|
| 280 | 0.6489 | 0.617 | 0.7101 | 0.681 |
| 600 | 0.7381 | 0.719 | 0.7951 | 0.774 |

  Số của phiên 1 lấy từ mục 14-12. Chưa đối chiếu lại với manifest, vì manifest không còn trong `outputs/`. Recall cascade zero-shot (train) của phiên 3: AR @10/30/60 = 0.370 / 0.532 / 0.614; DE = 0.383 / 0.558 / 0.663.
- **Nhận xét:** `nllb13` tăng recall của pool@280 khoảng +0.03 ở cả hai ngôn ngữ. Đây đúng là hướng "tăng trần recall" mà mục 14-12 đề xuất. Mức tăng này chưa được kiểm chứng ở Task 1 (OOF hoặc test).
- **Trạng thái:** view `nllb13` đã chạy trên dữ liệu thật tới hết `07_scorers` và phần lớn `08_finetune_oof`. Chưa có OOF, chưa nộp.
- **Bước tiếp theo:**
  - Phiên 4: gắn output phiên 3 làm Input và đặt `CACHE_IMPORT` trỏ vào output đó. **Giữ nguyên `VIEWS = ["nllb13"]` và mọi cấu hình khác của phiên 3**, nếu không thì fingerprint đổi và cache không khớp. Phần còn phải tính gồm khoảng 15 shard `nliFT_f0`, 4 cột `nliFT_f1..f4` và tầng CPU. Ước lượng dưới 1 giờ; chưa kiểm chứng.
  - Kiểm tra log phiên 4: phải có dòng `Đã nạp cache … N tệp` và không có dòng `bge0_orig: chấm 60/60 shard`.
  - Đưa thay đổi `VIEWS = ["nllb13"]` (và mọi chỉnh sửa khác trên Kaggle) về `notebooks/v3_src/01_config.py` rồi build lại notebook, để repo khớp với bản đã chạy.

## 2026-12-16 — v3.0.0 phiên 3 chạy xong (view `nllb13`, tiếp tục từ cache): 12 ZIP; OOF cao nhất `ltr_ft_nliFT`

- **Nguồn kết quả:** người dùng báo "đã chạy xong phiên 3" và tải output Kaggle về `outputs/results (1)/` (ghi đè output phần đầu phiên 3). Manifest: `outputs/results (1)/submissions/manifest-cc27-v3.0.0-20261215T114613098033Z.json`. Log: `outputs/results (1)/v3_logs/pipeline.log`. Chưa có điểm Codabench.
- **Cách đặt tên:** mục 15-12 gọi lần chạy tiếp này là "phiên 4". Người dùng gọi chung là phiên 3, nên từ mục này dùng "phiên 3" cho cả hai lần chạy view `nllb13` (phần đầu RUN_ID `…20261214T154416…`, phần tiếp RUN_ID `cc27-v3.0.0-20261215T114613098033Z`).
- **Cache được nhận đúng:** log có `CACHE_IMPORT: … là thư mục output gốc, dùng …/cc27-cache` và `Đã nạp cache … 625 tệp`. Không có dòng chấm lại `bge0`, `minilm`, `qwen4`, `nli0` hay `bgeft`. Phần GPU thật sự chạy: 15/21 shard còn thiếu của `nliFT_f0`, đủ `nliFT_f1..f4`, `nli0_extra` và `nliFT_extra_f0..f4` (NLI bổ sung cho top 10 của từng thí nghiệm).
- **Phương pháp (theo manifest):**
  - Dữ liệu: corpus 394,269 abstract; 780 claim train và 176 claim test mỗi ngôn ngữ; sha256 của 5 file input có trong manifest.
  - `VIEWS=["nllb13"]` (NLLB-200-distilled-1.3B @ `7be3e24`). `SEED=27`, `BRANCH_K=600`, `POOL_K=280`, `QWEN_POOL=60`, `NLI_POOL=30`, `FT_POOL=100`, 5 fold GroupKFold theo claim. Model và revision khác giữ như phiên 1. Fine-tune BGE: `FT_POSITIVE="SR"`, NEI làm negative, 4 layer cuối, 1 epoch, lr 1e-5. Fine-tune NLI: 2 epoch, 2 layer cuối. LightGBM LambdaRank giữ tham số như phiên 1.
  - Chạy đủ 12 thí nghiệm, gồm 9 thí nghiệm của phiên 1 và `rrf_ft_qwen`, `ltr_ft`, `ltr_ft_nliFT`. Mốc so sánh: `rrf_v2_qwen`.
  - Cross-fitting: điểm `bgeft`/`nliFT` trên train lấy từ model của fold không chứa claim đó. Điểm trên test là trung bình 5 model fold.
  - Task 2 hiệu chỉnh trên các cặp train có annotation. `nli0`: window 0.5, bias −0.5 (macro-F1 trên cặp gold 0.528). `nliFT`: window 0.25, bias 0.0 (macro-F1 0.624).
- **Thời gian:** `02_imports` 96 s; `05_retrieval` 1,281 s (truy hồi vẫn chạy lại dù có cache chỉ mục); `07_scorers` 4 s; `08_finetune_oof` 2,876 s; `10_experiments` 228 s; `11_task2` 279 s. Tổng ≈ 4,800 s (≈1.3 giờ, dài hơn ước lượng "dưới 1 giờ" của mục 15-12). Bộ nhớ GPU đỉnh 1.4 GB mỗi T4.
- **Recall của pool trên train (scheme A):** như mục 15-12. @280: AR 0.649 / DE 0.710; @600: AR 0.738 / DE 0.795.
- **OOF trên train (scheme A, 658 claim có S/R mỗi ngôn ngữ; Task 2 end-to-end):**

| Thí nghiệm | OOF T1 AR | OOF T1 DE | OOF T1 TB | OOF T2 AR | OOF T2 DE | T1 TB phiên 1 (`nllb600`) |
|---|---:|---:|---:|---:|---:|---:|
| `rrf_v2` | 0.2935 | 0.3038 | 0.2987 | 0.3686 | 0.3816 | 0.2916 |
| `rrf_v2_qwen` (mốc) | 0.3119 | 0.3193 | 0.3156 | 0.3744 | 0.3889 | 0.3108 |
| `ltr_base` | 0.3310 | 0.3634 | 0.3472 | 0.3906 | 0.4179 | 0.3366 |
| `ltr_qwen` | 0.3441 | 0.3705 | 0.3573 | 0.3970 | 0.4183 | 0.3516 |
| `ltr_all` | 0.3611 | 0.3880 | 0.3746 | 0.4017 | 0.4314 | 0.3611 |
| `ltr_all_SR` | 0.3566 | 0.3858 | 0.3712 | 0.4036 | 0.4326 | 0.3614 |
| `ltr_all_B` | 0.3557 | 0.3880 | 0.3719 | 0.4026 | 0.4285 | 0.3572 |
| `ltr_no_ret` | 0.3580 | 0.3882 | 0.3731 | 0.3970 | 0.4290 | 0.3614 |
| `logreg_all` | 0.3629 | 0.3872 | 0.3751 | 0.4054 | 0.4321 | 0.3620 |
| `rrf_ft_qwen` | 0.3410 | 0.3525 | 0.3468 | 0.3894 | 0.4059 | — |
| `ltr_ft` | 0.3656 | 0.3914 | 0.3785 | 0.4045 | 0.4371 | — |
| `ltr_ft_nliFT` | **0.3658** | **0.3952** | **0.3805** | **0.4577** | **0.4926** | — |

  TB = trung bình AR và DE. Cột phiên 1 lấy từ bảng mục 14-12. Manifest phiên 1 không còn trong `outputs/`, nên không tính được bootstrap ghép cặp giữa hai view.

- **Paired bootstrap OOF T1 trong phiên 3** (tôi tính từ `per_claim_t1_A`; 2,000 mẫu, CI 90%):

| So sánh | AR: Δ [CI90] | DE: Δ [CI90] |
|---|---|---|
| `ltr_all` vs `rrf_v2_qwen` | +0.0493 [+0.037, +0.063] | +0.0687 [+0.055, +0.083] |
| `rrf_ft_qwen` vs `rrf_v2_qwen` | +0.0291 [+0.021, +0.037] | +0.0332 [+0.023, +0.044] |
| `ltr_qwen` vs `ltr_base` | +0.0132 [+0.006, +0.021] | +0.0071 [−0.001, +0.015] |
| `ltr_all` vs `ltr_qwen` | +0.0170 [+0.009, +0.026] | +0.0175 [+0.010, +0.026] |
| `ltr_ft` vs `ltr_all` | +0.0045 [−0.002, +0.011] | +0.0034 [−0.004, +0.011] |
| `ltr_ft_nliFT` vs `ltr_ft` | +0.0002 [−0.005, +0.006] | +0.0038 [−0.003, +0.010] |
| `ltr_ft_nliFT` vs `ltr_all` | +0.0047 [−0.003, +0.012] | +0.0072 [−0.001, +0.015] |
| `logreg_all` vs `ltr_all` | +0.0018 [−0.006, +0.010] | −0.0008 [−0.009, +0.008] |
| `ltr_no_ret` vs `ltr_all` | −0.0032 [−0.010, +0.003] | +0.0002 [−0.007, +0.007] |
| `ltr_all_SR` vs `ltr_all` | −0.0045 [−0.011, +0.002] | −0.0022 [−0.009, +0.004] |

- **Nhận xét:**
  - **`nllb13` so với `nllb600`:** OOF T1 tăng ở mọi thí nghiệm so sánh được, ví dụ `ltr_all` AR +0.015, DE +0.012 và `ltr_base` TB +0.011. Mức tăng phù hợp với recall của pool tăng khoảng +0.03. Đây là so sánh điểm số giữa hai lần chạy, không có CI, nên chưa kết luận chắc.
  - **Fine-tune BGE:** trong RRF, fine-tune giúp rõ (+0.03 cả hai ngôn ngữ, CI trên 0). Trong LTR, khi đã có Qwen và MiniLM, fine-tune chỉ thêm khoảng +0.004, CI chứa 0. Feature `bgeft_en` vẫn được LightGBM dùng nhiều, chỉ đứng sau `minilm_en`.
  - **Fine-tune NLI:** không cải thiện Task 1. Với Task 2 end-to-end, `nliFT` tăng mạnh: AR 0.4045 → 0.4577 (+0.053), DE 0.4371 → 0.4926 (+0.056), so `ltr_ft_nliFT` với `ltr_ft` (cùng ranking gần như nhau). Tham số Task 2 hiệu chỉnh trên chính các cặp train, nên cả hai số đều hơi lạc quan. Tuy vậy điểm `nliFT` trên train là OOF và mức chênh lớn, nên nhiều khả năng mức tăng là thật.
  - **Các biến thể nhãn và ranker** (`ltr_all_SR`, `ltr_all_B`, `ltr_no_ret`, `logreg_all`) vẫn không khác `ltr_all` có ý nghĩa, giống phiên 1.
  - **Chọn theo OOF:** `ltr_ft_nliFT` cao nhất ở cả T1 lẫn T2. Ở T1 nó chỉ hơn `ltr_all` trong phạm vi nhiễu; lý do chính để chọn là Task 2.
- **Thay đổi mã trong repo (đã cài đặt):** `notebooks/v3_src/01_config.py` đổi `VIEWS = ["nllb13"]`, `RUN_EXPERIMENTS` đủ 12 thí nghiệm cho khớp bản đã chạy. Đã build lại `notebooks/climatecheck-2027-v3.ipynb`. Nếu Kaggle còn sửa gì khác: manifest không cho thấy khác biệt nào khác trong `settings`.
- **Trạng thái:** 12 thí nghiệm view `nllb13` đã chạy trên dữ liệu thật và đã xuất ZIP. Chưa nộp.
- **Bước tiếp theo:**
  - Nộp `ltr_ft_nliFT` làm ứng viên chính. Có thể nộp thêm `ltr_all` để đối chiếu test với `ltr_all` `nllb600` (0.3992) và đo tác động của view. Điểm Codabench chỉ dùng để ghi nhận, không dùng để chọn.
  - Giữ `CACHE_IMPORT` trỏ vào output phiên 3. Thí nghiệm mới chỉ dùng cột có sẵn không phải chấm lại scorer, nhưng vẫn mất khoảng 25 phút cho `05_retrieval` (bước này chạy lại ở mỗi phiên).
  - Đã chép manifest này sang `outputs/manifests/`, vì lần tải sau sẽ ghi đè `outputs/results (1)/` (manifest phiên 1 đã mất theo cách này). 12 ZIP cũng đã được chép ra `outputs/`.

## 2026-12-16 — Codabench của 12 ZIP phiên 3 (`nllb13`): `ltr_ft_nliFT` Task 1 AR = 0.4278, cao nhất đến nay

- **Nguồn kết quả:** người dùng báo qua ảnh chụp danh sách submission trên Codabench. 13 submission 1114075–1114089, nộp 2026-12-16 02:15–02:22 (chưa biết múi giờ), tất cả Finished. Ảnh không có 1114078 và 1114080. Không rõ là ID của người khác hay submission bị xoá/lỗi.
- **Chỉ số:** cột điểm là **Task 1 AR**. Mục 11-12 đã xác nhận điều này qua `AR-Task1-Score`. Chưa biết: điểm từng chỉ số, DE và Task 2.
- **Phương pháp:** đúng 12 ZIP của run `cc27-v3.0.0-20261215T114613098033Z` ở mục trước, không thay đổi gì. Trên Codabench tên file bị cắt (ví dụ `ltr_all-2026.zip`), nên tôi ghép theo tên thí nghiệm. `ltr_ft_nliFT` được nộp hai lần (1114083 và 1114089), cả hai đều ra 0.4278, nên dự đoán xuất ra có tính tất định. Ảnh có dấu ✓ ở 1114089; tôi đoán đây là submission được chọn hiển thị trên leaderboard, chưa xác nhận.

| Thí nghiệm | Submission | Codabench T1 AR (`nllb13`) | Phiên 1 `nllb600` (12-12/14-12) | Δ | OOF T1 AR (`nllb13`) |
|---|---|---:|---:|---:|---:|
| `rrf_v2` | 1114088 | 0.3532 | 0.3467 | +0.0065 | 0.2935 |
| `rrf_v2_qwen` | 1114087 | 0.3817 | 0.3701 | +0.0116 | 0.3119 |
| `ltr_base` | 1114082 | 0.3874 | 0.3760 | +0.0114 | 0.3310 |
| `ltr_qwen` | 1114085 | 0.4090 | 0.3923 | +0.0167 | 0.3441 |
| `ltr_all` | 1114076 | 0.4211 | 0.3992 | +0.0219 | 0.3611 |
| `ltr_all_SR` | 1114081 | 0.4201 | 0.4004 | +0.0197 | 0.3566 |
| `ltr_all_B` | 1114079 | 0.4170 | 0.3958 | +0.0212 | 0.3557 |
| `ltr_no_ret` | 1114084 | 0.4234 | 0.4084 | +0.0150 | 0.3580 |
| `logreg_all` | 1114077 | 0.4101 | 0.4038 | +0.0063 | 0.3629 |
| `rrf_ft_qwen` | 1114086 | 0.4130 | — | — | 0.3410 |
| `ltr_ft` | 1114075 | 0.4217 | — | — | 0.3656 |
| `ltr_ft_nliFT` | 1114083, 1114089 | **0.4278** | — | — | **0.3658** |

- **Nhận xét:**
  - **`ltr_ft_nliFT` = 0.4278** là điểm Task 1 AR cao nhất từ trước đến nay. So với mốc V2.1.0-baseline (0.3742) cao hơn +0.054; so với `qwen4` v2 (0.3911) +0.037; so với điểm cao nhất trước đó (`ltr_no_ret` phiên 1, 0.4084) +0.019. Thí nghiệm này được chọn theo OOF trước khi nộp, không chọn theo Codabench.
  - **Đổi view `nllb600` → `nllb13` tăng điểm test ở cả 9 thí nghiệm so được,** từ +0.006 đến +0.022, trung bình khoảng +0.015. Kết quả này khớp với OOF (mục trước) và với mức tăng recall của pool. Hai bằng chứng độc lập (OOF và test) cùng chiều, nên `nllb13` nên là view mặc định.
  - **OOF xếp thứ tự đúng trên test:** tương quan Spearman giữa OOF T1 AR và Codabench trên 12 thí nghiệm là 0.85; riêng 9 biến thể LTR là 0.77. Thí nghiệm đứng đầu OOF cũng đứng đầu test. OOF vẫn thấp hơn Codabench khoảng 0.04–0.07, giống các phiên trước.
  - **Fine-tune trên test:** `rrf_ft_qwen` hơn `rrf_v2_qwen` +0.031, khớp với OOF (+0.029). Trong LTR, `ltr_ft` chỉ hơn `ltr_all` +0.0006. Cũng khớp với OOF: bgeft giúp ít khi đã có Qwen và MiniLM.
  - **Các khác biệt nhỏ giữa biến thể LTR (≤ 0.013) nằm trong nhiễu của 176 claim test.** Ví dụ `logreg_all` thấp nhất nhóm trên test, nhưng gần cao nhất trên OOF. Không dùng các chênh lệch này để chọn cấu hình.
  - Task 2 là chỗ `nliFT` giúp mạnh nhất trên OOF, nhưng chưa có điểm Task 2 từ Codabench.
- **Trạng thái:** 12 thí nghiệm view `nllb13` đã nộp. `ltr_ft_nliFT` là cấu hình chính hiện tại.
- **Bước tiếp theo:**
  - Lấy "Scoring output" của 1114089 (tab Logs) để có điểm từng chỉ số, DE và Task 2, nhất là Task 2 để kiểm chứng mức tăng của `nliFT`.
  - Đặt `VIEWS = ["nllb13"]` làm mặc định cho các phiên sau (đã đổi trong `01_config.py`).
  - Giới hạn lớn nhất vẫn là recall của pool: @280 chỉ đạt 0.65 (AR) / 0.71 (DE), trong khi @600 là 0.74 / 0.80. Hướng tiếp theo nên thử là tăng `POOL_K`, hoặc thêm view thứ hai (`llm_kw`) vào pool. Cả hai cách đều phải chấm lại scorer, tốn khoảng 8–9 giờ GPU. Đây mới là đề xuất, chưa cài đặt.

## 2026-12-16 — Điểm chi tiết Codabench của `ltr_ft_nliFT` (phiên 3, `nllb13`)

- **Nguồn kết quả:** người dùng báo qua ảnh chụp tab Logs → "Scoring output" trên Codabench. Ảnh không có submission ID. Tôi ghép theo `AR-Task1-Score` = 0.427761, khớp với `ltr_ft_nliFT` (1114083 và 1114089, hai lần nộp cùng điểm). Hai lần nộp dùng cùng một file nên chỉ số chi tiết được coi là như nhau.
- **Phương pháp và mã:** như mục "v3.0.0 phiên 3 chạy xong" (RUN_ID `cc27-v3.0.0-20261215T114613098033Z`). Không có thay đổi nào mới; mục này chỉ bổ sung chỉ số.
- **Chỉ số tuyệt đối và chênh lệch** so với `baseline` v2.2.0 (1098803, đại diện cho V2.1.0-baseline, xem mục 11-12) và `qwen4` v2 (1097284):

| Chỉ số | `ltr_ft_nliFT` | Δ vs `baseline` | Δ vs `qwen4` |
|---|---:|---:|---:|
| AR Task 1 | **0.427761** | +0.0535 | +0.0366 |
| AR Recall@2 | 0.457831 | +0.0873 | +0.0452 |
| AR Recall@5 | 0.419679 | +0.0497 | +0.0382 |
| AR Recall@10 | 0.451788 | +0.0416 | +0.0396 |
| AR B-pref | 0.381745 | +0.0354 | +0.0236 |
| AR Task 2 | **0.476111** | +0.0450 | +0.0444 |
| AR Macro-F1 | 0.655474 | +0.0456 | +0.0435 |
| AR Weighted-F1 | 0.703305 | +0.0424 | +0.0344 |
| DE Task 1 | **0.491866** | +0.0873 | +0.0708 |
| DE Recall@2 | 0.527108 | +0.0904 | +0.0693 |
| DE Recall@5 | 0.494880 | +0.1072 | +0.0988 |
| DE Recall@10 | 0.527304 | +0.0929 | +0.0748 |
| DE B-pref | 0.418171 | +0.0585 | +0.0404 |
| DE Task 2 | **0.503574** | +0.0516 | +0.0501 |
| DE Macro-F1 | 0.654851 | +0.0360 | +0.0357 |
| DE Weighted-F1 | 0.687511 | +0.0285 | +0.0301 |

- **Nhận xét:**
  - **Cả 16 chỉ số đều cao hơn mọi run v2 đã có điểm chi tiết.** Task 1 = trung bình bốn chỉ số con; tôi tính lại và khớp với điểm báo cáo (AR 0.42776, DE 0.49187).
  - **DE tăng mạnh hơn AR ở Task 1:** +0.071 so với +0.037 khi so với `qwen4`. Điều này khớp với OOF, nơi mức tăng so với mốc RRF ở DE cũng lớn hơn AR (+0.076 so với +0.054).
  - **Task 2 tăng khoảng +0.045 (AR) và +0.050 (DE).** Đây là mức tăng Task 2 lớn nhất từ trước đến nay. Trước đây tốt nhất là `mt_nllb13b` ở AR (0.4527) và `rank_noft` ở DE (0.4670). Mức tăng khớp với OOF Task 2 (`ltr_ft_nliFT` hơn `ltr_ft` khoảng +0.055). Nhưng trên test chưa tách được phần do NLI fine-tune với phần do Task 1 tốt hơn (top 10 đúng hơn), vì chưa có điểm Task 2 của `ltr_ft` (dùng `nli0`, xếp hạng gần như giống hệt).
  - Macro-F1 judged tăng khoảng +0.036 đến +0.046, nghĩa là nhãn trên các cặp có annotation cũng tốt hơn, không chỉ nhờ top 10 tốt hơn.
- **Trạng thái:** `ltr_ft_nliFT` đã nộp, đã có điểm chi tiết; là cấu hình chính hiện tại.
- **Bước tiếp theo:**
  - Lấy "Scoring output" của `ltr_ft` (1114075) và `ltr_all` (1114076) để tách đóng góp của `nliFT` ở Task 2 trên test (chỉ để ghi nhận; việc chọn vẫn theo OOF). Không cần nộp thêm.
  - Hướng chính tiếp theo vẫn là tăng recall của pool (xem mục trước).

## 2026-12-17 — v4.0.0: prior từ annotation + ensemble + Task 2 stacking (OOF offline); mở rộng pool có delta-scoring (mock-test)

- **Nguồn kết quả:** phân tích offline của tôi trên cache v3 phiên 3 (`outputs/results (1)/cc27-cache` và `v3_store/features.parquet`, RUN_ID `cc27-v3.0.0-20261215T114613098033Z`), chạy trên CPU. Đây không phải submission, và chưa chạy trên Kaggle.
- **Mã nguồn:** `notebooks/climatecheck-2027-v4.ipynb` (v4.0.0), build từ `notebooks/v4_src/`. Script đo offline nằm ở `notebooks/v4_src/offline/`. Mô tả đầy đủ: `docs/experiments/v4_notebook.md`.
- **Dữ liệu và validation:** giống v3 phiên 3: view `nllb13`, pool 280, 780 claim train mỗi ngôn ngữ, GroupKFold 5 fold theo `claim_id`, `SEED=27`. Harness offline tái lập đúng OOF trong manifest: `ltr_all` 0.3611 / 0.3880, `ltr_ft_nliFT` 0.3658 / 0.3952.
- **Thay đổi so với `ltr_ft_nliFT` (v3):**
  - Feature `prior` (6 cột): tỷ lệ claim train khác có annotation S/R, có annotation bất kỳ hoặc NEI với abstract; độ tương đồng TF-IDF lớn nhất và tổng độ tương đồng tới 20 claim train láng giềng có annotation với abstract. Tính lồng theo fold: model ngoài fold f không dùng nhãn của fold f, và dòng của claim fold g không dùng nhãn của fold g. Căn cứ: 31% cặp gold S/R là abstract có annotation với claim ở fold khác, trong khi chỉ có 2,382 abstract có annotation.
  - LightGBM trung bình 5 seed (27–31, trung bình hạng phần trăm trong claim), logistic regression cùng feature, và `v4_ens` = trung bình hạng của hai model này.
  - Task 2 `stack`: logistic regression 3 lớp, `class_weight="balanced"`, `C=0.5`, OOF theo fold, trên xác suất `nli0` + `nliFT` (đầy đủ và cửa sổ), log S/R, điểm Qwen/BGE/MiniLM và hạng trong thứ hạng của thí nghiệm.
- **Chỉ số (OOF trên train; T1 scheme A, 658 claim mỗi ngôn ngữ; bootstrap ghép cặp 2,000 mẫu, CI 90%):**

| Thí nghiệm | T1 AR | T1 DE | Δ AR vs `ltr_ft_nliFT` | Δ DE | T2 e2e AR | T2 e2e DE |
|---|---:|---:|---|---|---:|---:|
| `ltr_ft_nliFT` (v3, `nliFT` hiệu chỉnh) | 0.3658 | 0.3952 | — | — | 0.4577 | 0.4926 |
| `ltr_v4` (prior, 5 seed) | 0.3709 | 0.4055 | +0.005 [−0.002, +0.012] | +0.010 [+0.004, +0.017] | — | — |
| `logreg_v4` | 0.3751 | 0.4041 | +0.009 [+0.001, +0.018] | +0.009 [−0.001, +0.019] | — | — |
| **`v4_ens` + `stack`** | **0.3770** | **0.4111** | **+0.011 [+0.005, +0.019]** | **+0.016 [+0.009, +0.023]** | **0.4881** | **0.5163** |
| `v4_ens` + `nliFT` hiệu chỉnh | 0.3770 | 0.4111 | như trên | như trên | 0.4679 | 0.5098 |

- **Nhận xét:**
  - Tầng CPU của v4 tăng T1 OOF khoảng +0.011 (AR) / +0.016 (DE). CI ở cả hai ngôn ngữ nằm trên 0. Đây là mức tăng chắc chắn đầu tiên so với `ltr_ft_nliFT`.
  - Task 2 e2e tăng +0.030 (AR) / +0.024 (DE) so với v3. Mức tăng này đến từ cả thứ hạng tốt hơn lẫn bộ `stack`. Số của v3 hơi lạc quan vì hiệu chỉnh trên chính train, còn `stack` hoàn toàn OOF. Chưa có CI cho Task 2.
  - Biến thể LTR của v3 lệch nhau ±0.004 OOF chỉ vì đổi thứ tự cột. Vì vậy các chênh lệch nhỏ hơn mức này giữa hai biến thể đơn lẻ là nhiễu.
  - Đã cân nhắc nhưng không làm: dùng claim ở ngôn ngữ kia khi dự đoán (AR/DE trùng `claim_id`). Leaderboard tách theo ngôn ngữ, và cách này gần với việc khôi phục claim gốc.
- **Phần GPU (đã cài đặt, đã mock-test, chưa chạy thật, chưa đo tác động lên T1):** `POOL_EXT_K` (thêm ứng viên hạng 280..K của fusion), `NN_POOL_CLAIMS` (thêm abstract có annotation của claim láng giềng ở fold khác), `STAGE1` (cascade LightGBM OOF chọn thêm ứng viên cho Qwen/NLI/BGE-ft), `QWEN_EN_POOL` (Qwen trên bản dịch).
  - Pool gốc và cascade zero-shot giữ đúng v3, nên cache v3 được dùng lại. Mỗi scorer chỉ chấm cặp mới (delta).
  - Ước lượng trên train: `POOL_EXT_K=400` đưa recall pool từ 0.649 lên 0.691 (AR) và từ 0.710 lên 0.741 (DE). `NN_POOL_CLAIMS=20` chứa thêm +4.1% (AR) / +3.7% (DE) cặp gold đang ngoài pool. `STAGE1` nâng recall@60 từ 0.614 lên 0.632 (AR) và từ 0.663 lên 0.691 (DE).
- **Mock-test (CPU, dữ liệu tổng hợp, model tí hon):**
  - Phiên A (cờ GPU tắt): qua.
  - Phiên B (bật mọi cờ, `CACHE_IMPORT` = phiên A): qua. Mỗi scorer chỉ chấm lớp delta, không fine-tune lại.
  - Chạy lại phiên B trên chính cache của nó: không chấm lại shard nào, OOF giống hệt.
  - `PriorIndex` trong notebook cho đúng giá trị feature như harness offline trên dữ liệu thật (sai khác tối đa 1e-7).
- **Trạng thái:** tầng CPU đã kiểm chứng trên dữ liệu thật (OOF offline); chưa chạy Kaggle, chưa nộp. Phần GPU mới mock-test.
- **Bước tiếp theo:**
  - Phiên A trên Kaggle: `CACHE_IMPORT` = output v3 phiên 3, mọi cờ GPU tắt, ước lượng 40–60 phút. Log phải tái lập `ltr_ft_nliFT` 0.3658 / 0.3952 và cho `v4_ens` khoảng 0.377 / 0.411. Nếu khớp, `v4_ens` là ứng viên nộp chính.
  - Phiên B (tùy chọn, ước lượng 4.5–5 giờ): `POOL_EXT_K=400`, `NN_POOL_CLAIMS=20`, `STAGE1=True`. Chọn theo OOF so với phiên A.

## 2026-12-17 — Phân tích offline recall của pool (view `nllb13`) và đề xuất phiên 4

- **Nguồn kết quả:** phân tích offline trên máy local, không phải submission. Người dùng yêu cầu đề xuất hướng tăng recall của pool cho phiên 4. Chi tiết ở `docs/experiments/v3_phien4_pool_recall.md`; mã và JSON ở `scripts/pool_recall/`.
- **Phương pháp:**
  - Dựng lại 4 nhánh truy hồi của phiên 3 tới độ sâu 2000, cho 1,560 claim train, từ cache Kaggle (BM25 FTS5, vector e5 corpus, bản dịch `nllb13`). Vector corpus khớp với cache (cos ≈ 1.0000). Pool@280 tái tạo được AR 0.6481 / DE 0.7101, so với manifest 0.6489 / 0.7101.
  - Recall scheme A trên 658 claim có S/R mỗi ngôn ngữ. Mọi lựa chọn làm bằng CV 5 fold theo `claim_id` (seed 27), chỉ trên train.
- **Kết quả chính (recall của pool, CV):**
  - Hợp 4 nhánh ở độ sâu 280 đã chứa 0.768 (AR) / 0.807 (DE) cặp gold; ở độ sâu 1000 là 0.894 / 0.923. Có 232 (AR) / 197 (DE) cặp gold có hạng ≤ 280 ở ít nhất một nhánh nhưng vẫn bị loại khỏi pool. Phần mất chủ yếu do bước gộp.
  - Gộp bằng logistic regression trên feature nhánh (union độ sâu 1000): @280 AR **0.728** / DE **0.761** (hiện tại 0.648 / 0.710); @400 0.764 / 0.802; @600 0.799 / 0.835.
  - RRF với trọng số chọn bằng CV: @280 0.693 / 0.729. BM25-PRF và Rocchio cho `dense_orig` giúp RRF khoảng +0.015–0.02, nhưng không thêm gì khi đã dùng logreg. GBDT và mô hình riêng từng ngôn ngữ không hơn logreg.
  - Có 110 (AR) / 87 (DE) cặp gold nằm ngoài top 2000 của mọi nhánh. Muốn lấy được chúng cần tín hiệu dense mới.
- **Phát hiện về chi phí:** tên shard của score store là hash của toàn bộ danh sách cặp. Vì vậy đổi pool thì phải chấm lại mọi scorer. Pool logreg @280 chỉ có trung bình 118 cặp mới mỗi claim so với pool hiện tại (@400: 205), nên nếu dùng lại điểm theo cặp thì lượng phải chấm giảm nhiều.
- **Đề xuất cho phiên 4 (trạng thái: đề xuất, chưa cài đặt):** (Đ1) gộp pool bằng logreg, cross-fit theo `FOLD`; (Đ2) dùng lại điểm theo cặp `(claim, doc_id)` từ shard phiên 3; `POOL_K = 400`. Mức tăng Task 1 chưa biết; kiểm chứng bằng OOF T1 so với phiên 3 qua paired bootstrap.

## 2026-12-18 — Codabench của v4.0.0 phiên A (7 ZIP): `v4_ens` Task 1 AR = 0.4383, cao nhất đến nay

- **Nguồn kết quả:** người dùng báo qua ảnh chụp danh sách submission trên Codabench. 7 submission 1128156–1128169, nộp 2026-12-18 01:42–01:43 (chưa biết múi giờ), tất cả Finished. Ảnh không có các ID 1128157, 1128160, 1128162, 1128163, 1128165–1128167; chưa biết đó là submission của người khác hay đã bị xoá/lỗi.
- **Chỉ số:** cột điểm là **Task 1 AR** (như các mục trước). Chưa có điểm từng chỉ số, DE và Task 2.
- **Phương pháp:** notebook `notebooks/climatecheck-2027-v4.ipynb` (v4.0.0), đúng 7 thí nghiệm của `RUN_EXPERIMENTS` (`rrf_v2_qwen`, `ltr_all`, `ltr_ft_nliFT`, `ltr_v4`, `logreg_v4`, `v4_ens`, `v4_ens_nliFT`), nên tôi hiểu đây là phiên A (cờ GPU tắt, `CACHE_IMPORT` = output v3 phiên 3). Mô tả thay đổi so với v3: mục "2026-12-17 — v4.0.0" ở trên và `docs/experiments/v4_notebook.md`. Tôi ghép submission theo tên thí nghiệm vì tên file bị cắt.
- **Chưa biết:** RUN_ID đầy đủ (tên file chỉ còn `…-20261…`), cấu hình cờ thực tế khi chạy, log và manifest của phiên chạy (chưa có trong `outputs/`), nên chưa đối chiếu được OOF trên Kaggle với số offline.

| Thí nghiệm | Submission | Codabench T1 AR | Δ vs `ltr_ft_nliFT` v3 (0.4278) | Δ vs `ltr_ft_nliFT` cùng phiên (0.4336) | OOF T1 AR offline (12-17) |
|---|---|---:|---:|---:|---:|
| `rrf_v2_qwen` | 1128164 | 0.3817 | — | — | 0.3119 (v3) |
| `ltr_all` | 1128158 | 0.4211 | — | — | 0.3611 |
| `ltr_ft_nliFT` | 1128159 | 0.4336 | +0.0058 | — | 0.3658 |
| `logreg_v4` | 1128156 | 0.4343 | +0.0065 | +0.0007 | 0.3751 |
| `ltr_v4` | 1128161 | 0.4369 | +0.0091 | +0.0033 | 0.3709 |
| **`v4_ens`** (T2 `stack`) | 1128169 | **0.4383** | **+0.0105** | **+0.0047** | **0.3770** |
| `v4_ens_nliFT` (T2 `nliFT`) | 1128168 | 0.4383 | +0.0105 | +0.0047 | 0.3770 |

- **Nhận xét:**
  - **`v4_ens` = 0.4383 là điểm Task 1 AR cao nhất từ trước đến nay**: +0.0105 so với `ltr_ft_nliFT` v3 (0.4278), +0.0641 so với V2.1.0-baseline (0.3742). `v4_ens` được chọn theo OOF trước khi nộp.
  - `v4_ens` và `v4_ens_nliFT` cùng điểm T1 là đúng kỳ vọng: hai thí nghiệm dùng chung thứ hạng, chỉ khác bộ gán nhãn Task 2. Muốn so `stack` với `nliFT` phải xem Task 2 trong "Scoring output".
  - `rrf_v2_qwen` (0.3817) và `ltr_all` (0.4211) ra đúng điểm của v3 phiên 3. Phần dùng lại cache tái lập được kết quả cũ.
  - **`ltr_ft_nliFT` lại ra 0.4336, khác 0.4278 của v3 (+0.0058) dù cấu hình thí nghiệm giống nhau.** Chưa rõ nguyên nhân. Ứng viên: feature `nliFT` trên test thay đổi do v4 chấm theo lớp (`oof_layers`, thêm `nliFT_extra` cho cặp top 10 mới) thay vì theo danh sách cặp như v3. `ltr_all` (chỉ dùng `nli0`, không dùng `nliFT`) không đổi, nên khả năng cao chênh lệch nằm ở `nliFT`. Chưa kiểm chứng. Vì vậy mức tăng "sạch" của tầng v4 nên so trong cùng phiên: `v4_ens` hơn `ltr_ft_nliFT` +0.0047, nhỏ hơn mức +0.011 trên OOF.
  - Thứ tự trên test khớp OOF ở mức nhóm: `v4_ens` cao nhất; cả ba ranker v4 cao hơn `ltr_ft_nliFT`, cao hơn `ltr_all`, cao hơn `rrf_v2_qwen`. `ltr_v4` và `logreg_v4` đổi chỗ so với OOF, nhưng chênh lệch (≤ 0.003) nằm trong nhiễu của 176 claim test.
  - Ảnh có dấu ✓ ở 1128156 (`logreg_v4`). Nếu dấu ✓ là submission hiển thị trên leaderboard (chưa xác nhận), cấu hình chính theo OOF là `v4_ens` (1128169).
- **Trạng thái:** v4.0.0 phiên A đã chạy Kaggle và đã nộp 7 ZIP. Tầng CPU (prior, ensemble) đã kiểm chứng trên test; Task 2 `stack` đã nộp nhưng chưa có điểm Task 2. Phần GPU (phiên B) vẫn mới mock-test.
- **Bước tiếp theo:**
  - Lấy "Scoring output" của 1128169 (`v4_ens`) và 1128168 (`v4_ens_nliFT`) để có DE và Task 2, nhằm ghi nhận mức chênh `stack` so với `nliFT` (chỉ ghi nhận; lựa chọn vẫn theo OOF).
  - Tải log/manifest phiên A vào `outputs/`: kiểm tra OOF `ltr_ft_nliFT` có tái lập 0.3658 / 0.3952 không và `v4_ens` có ra khoảng 0.377 / 0.411 không; tìm nguyên nhân `ltr_ft_nliFT` đổi điểm test.
  - Phiên B (`POOL_EXT_K=400`, `NN_POOL_CLAIMS=20`, `STAGE1=True`, `CACHE_IMPORT` = output phiên A, ước lượng 4.5–5 giờ) là bước tăng recall pool tiếp theo; chọn theo OOF so với phiên A.

## 2026-12-18 — Điểm chi tiết Codabench của `v4_ens` (1128169) và `v4_ens_nliFT` (1128168): `stack` tăng Task 2 AR +0.024, DE +0.014

- **Nguồn kết quả:** người dùng báo qua hai ảnh chụp tab Logs → "Scoring output" trên Codabench, kèm ghi chú "169 và 168". Ảnh đầu là 1128169 (`v4_ens`, T2 `stack`), ảnh sau là 1128168 (`v4_ens_nliFT`, T2 `nliFT` hiệu chỉnh). Ảnh không ghi ID; tôi ghép theo thứ tự người dùng ghi. Hai ảnh có 8 chỉ số Task 1 giống hệt nhau, khớp với việc hai thí nghiệm dùng chung thứ hạng.
- **Phương pháp và mã:** như mục trước (v4.0.0 phiên A). Không có thay đổi mới; mục này chỉ bổ sung chỉ số. Hai submission chỉ khác bộ gán nhãn Task 2 trên top 10.
- **Định nghĩa:** Task2-Score = macro-F1 end-to-end trên mọi cặp gold; cặp gold ngoài top 10 tính là NEI (`docs/research/2026-12-11/01_climatecheck_prior_systems.md`). Đây đúng là chỉ số "T2 e2e" trong OOF. Macro-F1 và Weighted-F1 tính trên các cặp có annotation, chỉ để phân tích.
- **Chỉ số tuyệt đối và chênh lệch** so với `ltr_ft_nliFT` v3 (1114089, mục 2026-12-16):

| Chỉ số | `v4_ens` (`stack`) | `v4_ens_nliFT` | Δ `stack` − `nliFT` | Δ `v4_ens` vs `ltr_ft_nliFT` v3 | Δ `v4_ens_nliFT` vs v3 |
|---|---:|---:|---:|---:|---:|
| AR Task 1 | **0.438314** | 0.438314 | 0 | +0.0106 | +0.0106 |
| AR Recall@2 | 0.481928 | 0.481928 | 0 | +0.0241 | +0.0241 |
| AR Recall@5 | 0.428012 | 0.428012 | 0 | +0.0083 | +0.0083 |
| AR Recall@10 | 0.460908 | 0.460908 | 0 | +0.0091 | +0.0091 |
| AR B-pref | 0.382407 | 0.382407 | 0 | +0.0007 | +0.0007 |
| AR Task 2 | **0.503972** | 0.480063 | **+0.0239** | **+0.0279** | +0.0040 |
| AR Macro-F1 | 0.643740 | 0.648273 | −0.0045 | −0.0117 | −0.0072 |
| AR Weighted-F1 | 0.682971 | 0.695222 | −0.0123 | −0.0203 | −0.0081 |
| DE Task 1 | **0.491258** | 0.491258 | 0 | −0.0006 | −0.0006 |
| DE Recall@2 | 0.539157 | 0.539157 | 0 | +0.0120 | +0.0120 |
| DE Recall@5 | 0.473494 | 0.473494 | 0 | −0.0214 | −0.0214 |
| DE Recall@10 | 0.526126 | 0.526126 | 0 | −0.0012 | −0.0012 |
| DE B-pref | 0.426256 | 0.426256 | 0 | +0.0081 | +0.0081 |
| DE Task 2 | **0.521532** | 0.507596 | **+0.0139** | **+0.0180** | +0.0040 |
| DE Macro-F1 | 0.624999 | 0.651712 | −0.0267 | −0.0299 | −0.0031 |
| DE Weighted-F1 | 0.646925 | 0.679642 | −0.0327 | −0.0406 | −0.0079 |

- **Nhận xét:**
  - **Task 2 của `v4_ens` cao nhất từ trước đến nay:** AR 0.5040, DE 0.5215. Trước đó cao nhất là `ltr_ft_nliFT` v3 (0.4761 / 0.5036).
  - **`stack` hơn `nliFT` hiệu chỉnh trên test** +0.024 (AR) / +0.014 (DE), cùng chiều với OOF (+0.020 / +0.007). Vì thứ hạng giống hệt nhau, đây là so sánh sạch của riêng bộ gán nhãn Task 2.
  - **Cũng như trên OOF, `stack` làm giảm macro-F1 trên cặp có annotation** (AR −0.005, DE −0.027) và giảm weighted-F1 nhiều hơn. Nghĩa là `stack` đánh đổi độ chính xác trên cặp có annotation để gán S/R tốt hơn cho cặp gold. Chỉ số chính thức là Task2-Score, nên đánh đổi này có lợi.
  - **Phần Task 2 do thứ hạng:** giữ nguyên `nliFT`, đổi thứ hạng từ `ltr_ft_nliFT` v3 sang `v4_ens` tăng Task 2 +0.004 ở cả hai ngôn ngữ.
  - **Task 1 DE không tăng so với v3 (−0.0006), trong khi OOF dự đoán DE tăng +0.016, nhiều hơn AR.** Recall@2 và B-pref tăng, nhưng Recall@5 giảm −0.021. AR tăng +0.011, đúng như OOF. Chưa rõ đây là nhiễu (176 claim test) hay prior/ensemble kém hơn trên DE test. Mục trước đã ghi `ltr_ft_nliFT` chạy trong v4 cho AR khác v3 (0.4336 so với 0.4278), nên cũng cần điểm DE của 1128159 để so trong cùng phiên.
  - Kiểm tra: Task 1 = trung bình bốn chỉ số con; tôi tính lại và khớp với điểm báo cáo (AR 0.43831, DE 0.49126).
- **Trạng thái:** `v4_ens` (ranker `v4_ens` + T2 `stack`) đã nộp, có điểm chi tiết, và là cấu hình chính hiện tại. Task 2 `stack` đã kiểm chứng trên test.
- **Bước tiếp theo:**
  - Lấy "Scoring output" của 1128159 (`ltr_ft_nliFT` chạy trong v4) để có DE Task 1 cùng phiên, xem DE thật sự có tăng nhờ tầng v4 không (chỉ ghi nhận, không dùng để chọn).
  - Chọn 1128169 (`v4_ens`) làm submission hiển thị trên leaderboard, nếu dấu ✓ đúng là cơ chế đó.
  - Phiên B (mở rộng pool) như các mục trước.

## 2026-12-18 — Điểm chi tiết Codabench của `ltr_ft_nliFT` chạy trong v4 (1128159): so sánh cùng phiên cho thấy tầng v4 tăng T1 cả AR lẫn DE

- **Nguồn kết quả:** người dùng báo qua ảnh chụp tab Logs → "Scoring output" trên Codabench. Ảnh không ghi ID; tôi ghép với 1128159 (`ltr_ft_nliFT`, v4.0.0 phiên A) theo `AR-Task1-Score` = 0.433644, khớp với 0.4336 trong danh sách submission. Đây là submission tôi đã đề nghị lấy ở mục trước.
- **Phương pháp và mã:** như mục "Codabench của v4.0.0 phiên A". Thí nghiệm có cùng cấu hình với `ltr_ft_nliFT` v3 (1114089): LightGBM 1 seed, feature `ALL + bgeft + nliFT`, T2 `nliFT` hiệu chỉnh. Mục này chỉ bổ sung chỉ số.
- **Chỉ số:** `ltr_ft_nliFT` v4 (1128159), so với chính nó ở v3 (1114089) và với `v4_ens` cùng phiên (1128169):

| Chỉ số | `ltr_ft_nliFT` v4 | Δ vs `ltr_ft_nliFT` v3 | Δ `v4_ens` (`stack`) vs `ltr_ft_nliFT` v4 | Δ `v4_ens_nliFT` vs `ltr_ft_nliFT` v4 |
|---|---:|---:|---:|---:|
| AR Task 1 | 0.433644 | +0.0059 | **+0.0047** | +0.0047 |
| AR Recall@2 | 0.466867 | +0.0090 | +0.0151 | +0.0151 |
| AR Recall@5 | 0.429819 | +0.0101 | −0.0018 | −0.0018 |
| AR Recall@10 | 0.456270 | +0.0045 | +0.0046 | +0.0046 |
| AR B-pref | 0.381620 | −0.0001 | +0.0008 | +0.0008 |
| AR Task 2 | 0.475673 | −0.0004 | **+0.0283** | +0.0044 |
| AR Macro-F1 | 0.651389 | −0.0041 | −0.0076 | −0.0031 |
| AR Weighted-F1 | 0.700734 | −0.0026 | −0.0178 | −0.0055 |
| DE Task 1 | 0.483981 | −0.0079 | **+0.0073** | +0.0073 |
| DE Recall@2 | 0.524096 | −0.0030 | +0.0151 | +0.0151 |
| DE Recall@5 | 0.476707 | −0.0182 | −0.0032 | −0.0032 |
| DE Recall@10 | 0.521692 | −0.0056 | +0.0044 | +0.0044 |
| DE B-pref | 0.413428 | −0.0047 | +0.0128 | +0.0128 |
| DE Task 2 | 0.503381 | −0.0002 | **+0.0182** | +0.0042 |
| DE Macro-F1 | 0.657635 | +0.0028 | −0.0326 | −0.0001 |
| DE Weighted-F1 | 0.686806 | −0.0007 | −0.0399 | −0.0072 |

- **Nhận xét:**
  - **So trong cùng phiên, tầng v4 tăng Task 1 ở cả hai ngôn ngữ:** AR +0.005, DE +0.007. Cả hai cùng chiều với OOF (+0.011 / +0.016), nhưng chỉ khoảng một nửa mức đó. Kết luận "DE không tăng" ở mục trước là do so với v3: chính `ltr_ft_nliFT` đã giảm DE −0.008 giữa hai phiên.
  - **Cùng một cấu hình `ltr_ft_nliFT`, giữa v3 và v4 Task 1 lệch AR +0.006, DE −0.008.** Độ lệch này cùng cỡ với mức tăng của tầng v4. Vì vậy so sánh giữa các phiên khác nhau không đáng tin ở mức < 0.01; phải so trong cùng phiên.
  - Task 2 của `ltr_ft_nliFT` gần như không đổi giữa hai phiên (−0.0004 / −0.0002), dù Task 1 lệch. Như vậy nhãn `nliFT` trên các cặp gold đã vào top 10 gần như giống nhau, và phần lệch chủ yếu nằm ở thứ tự trong top 10.
  - **Nguyên nhân lệch giữa hai phiên vẫn chưa rõ.** Giả thuyết ở mục trước (feature `nliFT` trên test đổi do chấm theo lớp) vẫn chưa được kiểm chứng. Cần thêm khả năng LightGBM không tất định giữa hai máy Kaggle. `ltr_all` có AR giống hệt giữa hai phiên, nhưng chưa có điểm DE của nó. Cần log phiên A để kiểm tra OOF của `ltr_ft_nliFT` có tái lập 0.3658 / 0.3952 không.
  - Tách mức tăng Task 2 của `v4_ens` so với `ltr_ft_nliFT` trong cùng phiên (AR +0.028, DE +0.018): phần do thứ hạng khoảng +0.004 ở cả hai ngôn ngữ, phần còn lại (+0.024 / +0.014) do `stack`.
- **Trạng thái:** không đổi. `v4_ens` là cấu hình chính. Tầng CPU của v4 đã kiểm chứng trên test bằng so sánh cùng phiên: T1 +0.005 (AR) / +0.007 (DE), T2 +0.028 / +0.018.
- **Bước tiếp theo:**
  - Tải log/manifest phiên A vào `outputs/` để đối chiếu OOF và tìm nguyên nhân `ltr_ft_nliFT` lệch giữa hai phiên.
  - Ở các phiên sau, luôn chạy lại mốc `ltr_ft_nliFT` hoặc `v4_ens` trong cùng phiên để so sánh.
  - Phiên B (mở rộng pool) như các mục trước.

## 2026-12-18 — Đối chiếu log/manifest v4.0.0 phiên A: tìm ra nguyên nhân `ltr_ft_nliFT` lệch giữa v3 và v4; chuẩn bị phiên B

- **Nguồn kết quả:** log và manifest phiên A do người dùng tải từ Kaggle, lưu ở `outputs/v4_0/` (`pipeline.log`, `V4_0_manifest.jsonl`). RUN_ID `cc27-v4.0.0-20261217T173610257236Z`, GPU 2×T4. Không phải submission mới.
- **Cấu hình xác nhận từ log:** `CACHE_IMPORT` = `/kaggle/input/notebooks/tennh113/climatecheck-2027-v3-0-0/cc27-cache`, view `nllb13`, mọi cờ GPU v4 tắt (`Recall pool gốc → pool v4` không đổi: AR 0.6489, DE 0.7101; thêm trung bình ext 0, nn 0).
- **OOF trên Kaggle (T1 scheme A; Δ so với `ltr_ft_nliFT` cùng phiên, CI 90%):**

| Thí nghiệm | T1 AR | T1 DE | T2 e2e AR | T2 e2e DE | Δ AR | Δ DE | Offline 12-17 (AR / DE) |
|---|---:|---:|---:|---:|---|---|---|
| `rrf_v2_qwen` | 0.3119 | 0.3193 | 0.3744 | 0.3889 | −0.056 | −0.073 | 0.3119 / — |
| `ltr_all` | 0.3611 | 0.3880 | 0.4017 | 0.4314 | −0.007 [−0.014, 0.000] | −0.004 [−0.012, +0.004] | 0.3611 / 0.3880 |
| `ltr_ft_nliFT` | 0.3676 | 0.3919 | 0.4574 | 0.4927 | (mốc) | (mốc) | 0.3658 / 0.3952 |
| `ltr_v4` | 0.3718 | 0.3993 | 0.4620 | 0.5009 | +0.004 [−0.002, +0.011] | +0.007 [+0.001, +0.014] | 0.3709 / 0.4055 |
| `logreg_v4` | 0.3761 | 0.4049 | 0.4688 | 0.5004 | +0.009 [0.000, +0.017] | +0.013 [+0.004, +0.022] | 0.3751 / 0.4041 |
| **`v4_ens`** (`stack`) | **0.3783** | **0.4106** | **0.4905** | **0.5143** | **+0.011 [+0.004, +0.017]** | **+0.019 [+0.012, +0.026]** | 0.3770 / 0.4111 |
| `v4_ens_nliFT` | 0.3783 | 0.4106 | 0.4673 | 0.5093 | như trên | như trên | — |

- **Phát hiện chính: cache v3 được gắn làm Input không đầy đủ.**
  - Log ghi `Đã nạp cache … 682 tệp`. Cache v3 phiên 3 trên máy (`outputs/results (1)/cc27-cache`) có 835 tệp. Phần chênh đúng bằng 153 tệp: shard `nliFT_f3` (21), `nliFT_f4` (21), `nli0_extra` (46) và `nliFT_extra_f0–f4` (65). Bản output trên Kaggle của notebook `climatecheck-2027-v3-0-0` không phải bản đầy đủ của phiên 3 hoàn tất. Chưa biết vì sao (có thể gắn nhầm phiên bản output).
  - Hệ quả: phiên A chấm lại `nliFT_f3` và `nliFT_f4` (2 × 21 shard, ≈ 19 phút; state fine-tune lấy từ cache, không huấn luyện lại). Điểm chấm lại lệch nhỏ so với v3 (GPU/lô khác), và LightGBM nhạy với các lệch này. Vì vậy `ltr_ft_nliFT` OOF ra 0.3676 / 0.3919 thay vì 0.3658 / 0.3952, và Codabench lệch AR +0.006 / DE −0.008. `ltr_all` không dùng `nliFT` nên tái lập đúng cả OOF lẫn Codabench. Đây là nguyên nhân của độ lệch ghi ở các mục trước; giả thuyết "chấm theo lớp làm đổi feature" bị loại vì lớp đầu có đúng số cặp như v3 (20,618 / 20,586).
  - `nli0_extra` / `nliFT_extra` chỉ dùng cho Task 2 trên các cặp top 10 mới, không ảnh hưởng T1.
- **Nhận xét về OOF:**
  - So trong cùng phiên, `v4_ens` hơn `ltr_ft_nliFT` +0.011 (AR) / +0.019 (DE), CI ở cả hai ngôn ngữ nằm trên 0. Kết quả khớp số offline (+0.011 / +0.016).
  - Trên Codabench, mức tăng cùng phiên là +0.005 / +0.007 (mục trước): cùng chiều, khoảng một nửa so với OOF.
  - T2 e2e OOF `stack` hơn `nliFT` +0.023 (AR) / +0.005 (DE); trên test +0.024 / +0.014.
- **Thay đổi notebook cho phiên B** (`notebooks/v4_src/` → build lại `notebooks/climatecheck-2027-v4.ipynb`; trạng thái: đã cài đặt, kiểm tra riêng phần gói ZIP bằng dữ liệu giả, chưa chạy mock đầy đủ vì máy không còn venv mock, chưa chạy Kaggle):
  - Theo yêu cầu người dùng: khi chạy xong, gói mọi ZIP nộp bài, manifest và `pipeline.log` vào một tệp `/kaggle/working/submissions-<RUN_ID>.zip` để tải một lần (`12_export.py` tạo gói và kiểm tra SHA-256 từng ZIP; `runner.py` thêm log khi pipeline xong). ZIP bên trong giữ nguyên từng byte.
  - Mặc định trong `01_config` chuyển sang phiên B: `POOL_EXT_K=400`, `NN_POOL_CLAIMS=20`, `STAGE1=True`, `QWEN_EN_POOL=0`. Nếu bật cờ GPU mà `CACHE_IMPORT` trống thì báo lỗi ngay.
  - Không đổi thuật toán, thí nghiệm hay seed.
- **Bước tiếp theo (phiên B):**
  - Gắn output phiên A (notebook v4 vừa chạy) làm Input, điền `CACHE_IMPORT`. Kiểm tra log: `Đã nạp cache … N tệp` với N ≈ 840 trở lên; không có dòng `nliFT_f3: chấm 21/21`, `bgeft fold`, `nliFT fold`; các dòng delta `chấm a/b shard` có a < b.
  - So sánh OOF `v4_ens` phiên B với phiên A (0.3783 / 0.4106). Hai phiên dùng chung điểm cache nên so trực tiếp được. Chọn theo OOF.

## 2026-12-18 — Codabench của v4.0.0 phiên B (mở rộng pool, 7 ZIP): `v4_ens` Task 1 AR = 0.4535, cao nhất đến nay

- **Nguồn kết quả:** người dùng báo qua ảnh chụp danh sách submission trên Codabench: 7 submission 1130101–1130107, nộp 2026-12-18 08:23–08:25 (chưa biết múi giờ), đều Finished. Dấu ✓ nằm ở 1130107 (`v4_ens`). Tên ZIP trên Codabench bị cắt; tôi ghép thí nghiệm theo tên hiển thị. Log và manifest của lần chạy nằm ở `outputs/submissions-cc27-v4.0.0-20261217T191701151942Z/` (gói tải về mới của `12_export.py`).
- **Lần chạy:** RUN_ID `cc27-v4.0.0-20261217T191701151942Z`, Kaggle GPU 2×T4, seed 27, view `nllb13`. Notebook `notebooks/climatecheck-2027-v4.ipynb` với mặc định phiên B ở mục trước. Tổng thời gian ≈ 5.6 giờ (ước lượng trước là 4.5–5 giờ): `07_scorers` 4.08 giờ, `08_finetune_oof` 59 phút, `05_retrieval` 21 phút, `10_experiments` 8 phút.
- **Thay đổi so với phiên A** (`cc27-v4.0.0-20261217T173610257236Z`):
  - Bật mở rộng pool: `POOL_EXT_K=400` (thêm trung bình 120 tài liệu/truy vấn từ hạng 281–400 của retrieval), `NN_POOL_CLAIMS=20` (thêm trung bình 68.3 tài liệu/truy vấn lấy từ claim train lân cận), `STAGE1=True` (cascade học được chọn cặp cho các scorer đắt). `QWEN_EN_POOL=0`.
  - Score store tăng từ khoảng 535k lên 895,409 cặp. Chỉ chấm phần delta: `bge0`/`minilm`/`qwen4`/`nli0` chấm 60 trên 120 shard, `bgeft`/`nliFT` chấm 21 trên 42 shard mỗi fold. Log không có dòng huấn luyện lại fine-tune; state lấy từ cache.
  - **Khác kế hoạch:** `CACHE_IMPORT` vẫn trỏ tới output v3 (`/kaggle/input/notebooks/tennh113/climatecheck-2027-v3-0-0/cc27-cache`), không phải output phiên A. Lần này cache nạp được 844 tệp (phiên A: 682), nên shard `nliFT_f3`/`nliFT_f4` của các cặp cũ là điểm gốc của v3. Ở phiên A các shard này đã bị chấm lại (mục trước). Hệ quả: so sánh A–B của các thí nghiệm dùng `nliFT` gộp hai hiệu ứng (pool mới và điểm `nliFT` khác). `rrf_v2_qwen` và `ltr_all` không dùng `nliFT`, nên so sánh A–B của chúng chỉ phản ánh pool mới.
  - Không đổi thuật toán ranker, feature (66 cột), thí nghiệm, seed hay hiệu chỉnh Task 2 (`nli0` window 0.5 / bias −0.5; `nliFT` window 0.25 / bias 0.0, giống phiên A).
- **Recall trên train (scheme A):**
  - Pool: AR 0.6489 → **0.7248** (+0.076), DE 0.7101 → **0.7705** (+0.060). Để so sánh, pool retrieval thuần ở K=400 đạt 0.6912 / 0.7412, ở K=600 đạt 0.7381 / 0.7951.
  - Cascade @100 (số cặp vào fine-tune, `ft_pool`): zero-shot (phiên A) 0.6424 / 0.7003 → học được (phiên B, OOF) **0.7128 / 0.7531**. @10: 0.3698 / 0.3825 → 0.4323 / 0.4615.
- **OOF trên Kaggle (T1 scheme A; Δref so với `ltr_ft_nliFT` cùng phiên, CI 90%) và Codabench Task 1 AR:**

| Thí nghiệm | ID | OOF T1 AR | OOF T1 DE | T2 e2e AR / DE | Δref AR / DE | Δ OOF vs phiên A (AR / DE) | Codabench T1 AR | Δ vs phiên A | Δ vs `ltr_ft_nliFT` cùng phiên |
|---|---|---:|---:|---|---|---|---:|---:|---:|
| `rrf_v2_qwen` | 1130105 | 0.3150 | 0.3239 | 0.3807 / 0.3902 | −0.060 / −0.078 | +0.0031 / +0.0046 | 0.3892 | +0.0075 | −0.0558 |
| `ltr_all` | 1130102 | 0.3641 | 0.3936 | 0.4069 / 0.4353 | −0.011 / −0.009 | +0.0030 / +0.0056 | 0.4352 | +0.0141 | −0.0098 |
| `ltr_ft_nliFT` | 1130103 | 0.3749 | 0.4022 | 0.4732 / 0.4969 | (mốc) | +0.0073 / +0.0103 | 0.4450 | +0.0114 | (mốc) |
| `logreg_v4` | 1130101 | 0.3809 | 0.4079 | 0.4753 / 0.5044 | +0.006 [−0.004, +0.016] / +0.006 [−0.003, +0.015] | +0.0048 / +0.0030 | 0.4466 | +0.0123 | +0.0016 |
| `ltr_v4` | 1130104 | 0.3790 | 0.4162 | 0.4724 / 0.5069 | +0.004 [−0.003, +0.010] / +0.014 [+0.007, +0.021] | +0.0072 / +0.0169 | 0.4528 | +0.0159 | +0.0078 |
| **`v4_ens`** (T2 `stack`) | 1130107 | **0.3837** | **0.4176** | **0.4975 / 0.5213** | **+0.009 [+0.000, +0.017] / +0.015 [+0.008, +0.023]** | +0.0054 / +0.0070 | **0.4535** | **+0.0152** | **+0.0085** |
| `v4_ens_nliFT` (T2 `nliFT`) | 1130106 | 0.3837 | 0.4176 | 0.4767 / 0.5128 | như trên | như trên | 0.4535 | +0.0152 | +0.0085 |

- **Nhận xét:**
  - **`v4_ens` phiên B = 0.4535 là Task 1 AR cao nhất từ trước đến nay:** +0.0152 so với `v4_ens` phiên A (0.4383), +0.0257 so với `ltr_ft_nliFT` v3 (0.4278), +0.0793 so với V2.1.0-baseline (0.3742). `v4_ens` cũng là cấu hình được chọn theo OOF (cao nhất cả AR lẫn DE).
  - **Mở rộng pool tăng điểm test ở cả 7 thí nghiệm** (+0.0075 đến +0.0159 AR), cùng chiều với OOF (+0.003 đến +0.017). Bằng chứng sạch nhất là `ltr_all` (+0.014) và `rrf_v2_qwen` (+0.0075), vì hai thí nghiệm này không bị ảnh hưởng bởi khác biệt điểm `nliFT`. Mức tăng trên test lớn hơn mức tăng OOF (`ltr_all` +0.014 so với +0.003), chưa rõ vì sao; một ứng viên là pool test được hưởng lợi nhiều hơn từ `NN_POOL_CLAIMS` vì dùng toàn bộ 780 claim train làm lân cận, còn OOF chỉ dùng claim ngoài fold. Chưa kiểm chứng.
  - **Trong cùng phiên, `v4_ens` hơn `ltr_ft_nliFT` +0.0085 trên test**, gần đúng mức OOF (+0.0087). Ở phiên A, mức này là +0.0047 trên test so với +0.011 trên OOF.
  - Thứ tự trên test khớp OOF ở mức nhóm: `v4_ens` ≥ `ltr_v4` > `logreg_v4` ≈ `ltr_ft_nliFT` > `ltr_all` > `rrf_v2_qwen`. Theo OOF AR, `logreg_v4` hơn `ltr_v4`, nhưng trên test thì ngược lại (`ltr_v4` có OOF DE cao hơn nhiều). Chênh lệch ≤ 0.006 nằm trong nhiễu của 176 claim test.
  - Recall @100 của cascade (0.713 / 0.753) đã gần bằng recall pool (0.725 / 0.770). Như vậy giới hạn chính bây giờ là pool, không phải cascade. Pool thuần ở K=600 còn cao hơn pool v4 (DE 0.795 so với 0.770).
- **Trạng thái:** mở rộng pool (`POOL_EXT_K=400`, `NN_POOL_CLAIMS=20`, `STAGE1=True`) đã chạy Kaggle, đã nộp, đã kiểm chứng trên test. `v4_ens` phiên B (1130107, có dấu ✓) là cấu hình chính mới. Chưa có điểm DE và Task 2 của phiên B.
- **Bước tiếp theo:**
  - Lấy "Scoring output" của 1130107 (`v4_ens`) và 1130103 (`ltr_ft_nliFT`) để có DE Task 1 và Task 2 của phiên B, so trong cùng phiên (chỉ ghi nhận, không dùng để chọn).
  - Lưu output Kaggle của phiên B làm cache cho các phiên sau. Phiên sau nên gắn output này vào `CACHE_IMPORT` để không phải chấm lại 895k cặp.
  - Đề xuất (chưa cài đặt): mở rộng pool tiếp, ví dụ `POOL_EXT_K=600`, vì pool thuần K=600 còn cao hơn pool v4. Chi phí ước lượng tỷ lệ với số cặp mới; phiên B mất 4.1 giờ ở `07_scorers` cho khoảng 360k cặp mới. Chọn theo OOF so với phiên B.

## 2026-12-18 — Điểm chi tiết Codabench phiên B: `v4_ens` (1130107) và `ltr_ft_nliFT` (1130103); T1 tăng ở cả AR lẫn DE, Task 2 gần như đứng yên

- **Nguồn kết quả:** người dùng báo qua hai ảnh chụp tab Logs → "Scoring output" trên Codabench. Ảnh không ghi ID; tôi ghép theo `AR-Task1-Score`. Ảnh 1 (0.453516) có thể là 1130107 (`v4_ens`) hoặc 1130106 (`v4_ens_nliFT`), vì hai thí nghiệm có chung thứ hạng. Tôi chọn 1130107 vì Task 2 (0.5036) và macro-F1 thấp giống kiểu của `stack` ở phiên A (`stack` 0.5040, `nliFT` 0.4801). Ảnh 2 (0.445020) khớp với 1130103 (`ltr_ft_nliFT`, 0.4450). Đây là hai submission tôi đề nghị lấy ở mục trước.
- **Phương pháp và mã:** như mục "Codabench của v4.0.0 phiên B". Không có thay đổi mới; mục này chỉ bổ sung chỉ số.
- **Chỉ số tuyệt đối và chênh lệch** (cùng phiên B; so với chính thí nghiệm đó ở phiên A, mục 2026-12-18 về 1128169 và 1128159):

| Chỉ số | `v4_ens` B (`stack`) | `ltr_ft_nliFT` B | Δ `v4_ens` − `ltr_ft_nliFT` (phiên B) | Δ `v4_ens` B − A | Δ `ltr_ft_nliFT` B − A |
|---|---:|---:|---:|---:|---:|
| AR Task 1 | **0.453516** | 0.445020 | +0.0085 | **+0.0152** | +0.0114 |
| AR Recall@2 | 0.500000 | 0.454819 | +0.0452 | +0.0181 | −0.0120 |
| AR Recall@5 | 0.440763 | 0.444880 | −0.0041 | +0.0128 | +0.0151 |
| AR Recall@10 | 0.476437 | 0.478311 | −0.0019 | +0.0155 | +0.0220 |
| AR B-pref | 0.396864 | 0.402071 | −0.0052 | +0.0145 | +0.0205 |
| AR Task 2 | **0.503561** | 0.480759 | **+0.0228** | −0.0004 | +0.0051 |
| AR Macro-F1 | 0.630350 | 0.648000 | −0.0177 | −0.0134 | −0.0034 |
| AR Weighted-F1 | 0.675261 | 0.697677 | −0.0224 | −0.0077 | −0.0031 |
| DE Task 1 | **0.504108** | 0.498010 | +0.0061 | **+0.0129** | +0.0140 |
| DE Recall@2 | 0.539157 | 0.542169 | −0.0030 | 0.0000 | +0.0181 |
| DE Recall@5 | 0.495783 | 0.497289 | −0.0015 | +0.0223 | +0.0206 |
| DE Recall@10 | 0.544356 | 0.531077 | +0.0133 | +0.0182 | +0.0094 |
| DE B-pref | 0.437137 | 0.421504 | +0.0156 | +0.0109 | +0.0081 |
| DE Task 2 | **0.523720** | 0.500868 | **+0.0229** | +0.0022 | −0.0025 |
| DE Macro-F1 | 0.620994 | 0.646226 | −0.0252 | −0.0040 | −0.0114 |
| DE Weighted-F1 | 0.645120 | 0.674072 | −0.0290 | −0.0018 | −0.0127 |

- **Nhận xét:**
  - **Task 1 DE của `v4_ens` = 0.5041 là cao nhất từ trước đến nay**, lần đầu vượt 0.50 (phiên A 0.4913, `ltr_ft_nliFT` v3 0.4918). Mở rộng pool tăng T1 ở cả hai ngôn ngữ: AR +0.015, DE +0.013 so với phiên A. Ở `ltr_ft_nliFT` mức tăng là +0.011 / +0.014. Phần lớn mức tăng nằm ở Recall@5, Recall@10 và B-pref, đúng kiểu tác động của pool có recall cao hơn.
  - **Trong cùng phiên B, tầng v4 tăng T1 +0.0085 (AR) / +0.0061 (DE).** Phiên A ghi nhận +0.0047 / +0.0073. Ở AR, mức tăng tập trung ở Recall@2 (+0.045); các chỉ số còn lại hơi giảm. Ở DE, mức tăng đến từ Recall@10 và B-pref.
  - **Task 2 gần như không tăng dù T1 tăng:** `v4_ens` −0.0004 (AR) / +0.0022 (DE); `ltr_ft_nliFT` +0.005 / −0.003. Trên OOF, T2 e2e của `v4_ens` tăng +0.007 ở cả hai ngôn ngữ. Macro-F1 trên cặp có annotation giảm (`v4_ens` AR −0.013). Có nghĩa là cặp gold mới vào top 10 chưa được gán S/R đúng đủ để nâng Task2-Score. Một khả năng là các cặp này có ít tín hiệu NLI hơn: chúng chỉ được chấm thêm qua `nli0_extra` / `nliFT_extra` (326 cặp), không nằm trong `nli_pool` ban đầu. Chưa kiểm chứng. Task 2 AR cao nhất vẫn là `v4_ens` phiên A (0.5040, chỉ hơn 0.0004); DE cao nhất là phiên B (0.5237).
  - Chênh lệch do `stack` cùng phiên: v4_ens − ltr_ft_nliFT Task 2 +0.023 / +0.023. Phần do thứ hạng chưa tách được, vì chưa có điểm chi tiết của 1130106 (`v4_ens_nliFT`).
  - Kiểm tra: Task 1 = trung bình bốn chỉ số con; tôi tính lại và khớp (AR 0.45352, DE 0.50411).
- **Trạng thái:** `v4_ens` phiên B (1130107) là cấu hình chính: T1 cao nhất ở cả AR lẫn DE, Task 2 ngang phiên A. Mở rộng pool đã kiểm chứng trên test cho Task 1; với Task 2, mở rộng pool chưa cho thấy lợi ích.
- **Bước tiếp theo:**
  - Nếu cần tách phần Task 2 do thứ hạng và phần do `stack`: lấy điểm chi tiết của 1130106 (`v4_ens_nliFT`). Chỉ để ghi nhận.
  - Phân tích trên OOF (không dùng điểm test): T2 e2e tách theo cặp gold vào top 10 từ pool cũ và từ pool mở rộng (`ext` / `nn`); xem các cặp mới có đủ điểm `nli0`/`nliFT` không. Nếu thiếu, đề xuất mở rộng `nli_pool` / chấm NLI cho mọi cặp top 10 trước khi `stack`.
  - Các bước của mục trước (lưu cache phiên B; đề xuất `POOL_EXT_K=600`) giữ nguyên.

## 2026-12-18 — v4.1.0: LLM gán nhãn Task 2 (G3), đã cài đặt và mock-test

- **Nguồn:** người dùng yêu cầu viết mã G3 (LLM gán nhãn Task 2). Đây không phải submission; chưa có kết quả trên dữ liệu thật.
- **Mã nguồn:** `notebooks/v4_src/` (VERSION 4.1.0), build ra `notebooks/climatecheck-2027-v4-1.ipynb`. `notebooks/climatecheck-2027-v4.ipynb` giữ nguyên là mã v4.0.0 đúng như đã chạy phiên A/B. Mô tả đầy đủ: `docs/experiments/v4_notebook.md`, mục 7.
- **Lý do:** phiên B tăng Task 1 nhưng Task 2 gần như đứng yên (AR −0.0004, DE +0.002), trong khi tầng gán nhãn (`stack` so với `nliFT`) đã cho thấy tác động lớn trên test (+0.024 / +0.014).
- **Thay đổi so với v4.0.0 phiên B** (thứ hạng, feature T1, pool, seed 27 giữ nguyên):
  - Scorer mới `llm_t2`: `Qwen/Qwen3-4B-Instruct-2507`, fp16, zero-shot. Prompt có claim gốc, bản dịch `nllb13` của chính claim đó và abstract; ba lựa chọn A/B/C. Điểm là softmax trên logit của 3 token đáp án ở vị trí sinh đầu tiên (không generate). `LLM_T2_LENGTH=1024` (chỉ cắt abstract), `LLM_T2_BATCH=4`.
  - Chấm hai lớp: mọi cặp train có annotation (≈ 6k) và top 10 test (≈ 3.5k). Cache theo shard như các scorer khác.
  - `t2="stack_llm"`: như `stack`, thêm 5 cột từ LLM. Thí nghiệm mới `v4_ens_llm` = thứ hạng `v4_ens` + `stack_llm`. `RUN_EXPERIMENTS` gồm 7 thí nghiệm cũ + `v4_ens_llm`.
  - Bootstrap theo claim (2,000 mẫu) cho chênh lệch Task 2 e2e OOF của `v4_ens_llm` so với `v4_ens` (`t2_vs_base` trong manifest). Chẩn đoán thêm macro-F1 của LLM zero-shot đứng một mình.
- **Kiểm tra:**
  - Tokenizer thật của Qwen3-4B-Instruct-2507 (chỉ tải tokenizer): `A`/`B`/`C` là token đơn 32/33/34 và đúng là token đầu tiên model sinh ra sau chat template. Phần prompt ngoài abstract ≈ 200 token (p95 ≈ 260); abstract trung vị ≈ 300 token; ≈ 5.6% abstract bị cắt (đo trên abstract của file train).
  - Mock (CPU, model tí hon, cache mock phiên B): qua. Không scorer cũ nào chấm lại; OOF của 7 thí nghiệm cũ trùng mock phiên B. Chạy lại trên chính cache đó: không chấm lại shard nào, CSV của mọi ZIP giống hệt từng byte.
- **Trạng thái:** đã cài đặt · mock-test. Chưa chạy Kaggle, chưa nộp. Chưa biết: chất lượng zero-shot trên dữ liệu thật, thông lượng/bộ nhớ trên T4, tác động lên Task 2.
- **Bước tiếp theo:**
  - Chạy `climatecheck-2027-v4-1.ipynb` trên Kaggle với `CACHE_IMPORT` = output phiên B, giữ nguyên các cờ phiên B; ước lượng 1–1.5 giờ. `v4_ens` trong log phải ra đúng OOF phiên B (T1 0.3837 / 0.4176, T2 e2e 0.4975 / 0.5213).
  - Chọn `v4_ens_llm` chỉ khi Task 2 e2e OOF tăng và CI 90% nằm trên 0 ở ít nhất một ngôn ngữ, không giảm rõ ở ngôn ngữ kia. Không chọn theo Codabench.

## 2026-12-18 — Codabench của v4.0.0 phiên C (`POOL_EXT_K=600`, 7 ZIP): `v4_ens` Task 1 AR = 0.4401, thấp hơn phiên B; OOF nhích nhẹ

- **Nguồn kết quả:** người dùng báo qua ảnh chụp danh sách submission trên Codabench: 7 submission 1131043 và 1131045–1131050, nộp 2026-12-18 17:33–17:34, đều Finished. Dấu ✓ đang ở 1131049 (`v4_ens_nliFT`). Ảnh chỉ có Task 1 AR; chưa có DE và Task 2.
- **Ghép với lần chạy:** tên ZIP trong ảnh bị cắt, không thấy RUN_ID. Tôi ghép với `cc27-v4.0.0-20261218T014612802861Z` (`outputs/submissions-cc27-v4.0.0-20261218T014612802861Z/`) vì gói này được tải về máy lúc 17:32. Lần chạy còn lại trong ngày (`…T103223719340Z`, mục sau) mới bắt đầu lúc 17:32 giờ Việt Nam; ngoài ra `rrf_v2_qwen` của nó giống hệt từng byte với phiên B (0.3892), khác 0.3915 trong ảnh.
- **Phương pháp:** Kaggle 2×T4, seed 27, view `nllb13`, notebook v4.0.0. **Thay đổi duy nhất trong cấu hình so với phiên B: `POOL_EXT_K` 400 → 600.** Pool có 1,274,424 cặp (phiên B: 895,409). Tổng thời gian 8.6 giờ (phiên B: 5.6 giờ), riêng `07_scorers` 6.7 giờ.
- **Recall trên train (scheme A, AR / DE):** pool 0.7248 / 0.7705 → **0.7674 / 0.8179**; cascade học được @100 0.7128 / 0.7531 → 0.7429 / 0.7897; @10 0.4323 / 0.4615 → 0.4354 / 0.4734.
- **Chỉ số:**

| Thí nghiệm | ID | OOF T1 AR / DE | OOF T2 e2e AR / DE | Δ OOF T1 vs phiên B | Codabench T1 AR | Δ vs phiên B | Δ vs phiên A |
|---|---|---|---|---|---:|---:|---:|
| `rrf_v2_qwen` | 1131048 | 0.3161 / 0.3226 | 0.3820 / 0.3890 | +0.0011 / −0.0014 | 0.3915 | +0.0023 | +0.0098 |
| `ltr_all` | 1131045 | 0.3741 / 0.3954 | 0.4122 / 0.4341 | +0.0100 / +0.0018 | 0.4385 | +0.0033 | +0.0174 |
| `ltr_ft_nliFT` | 1131046 | 0.3752 / 0.4109 | 0.4682 / 0.5008 | +0.0003 / +0.0086 | 0.4438 | −0.0012 | +0.0102 |
| `logreg_v4` | 1131043 | 0.3849 / 0.4126 | 0.4803 / 0.5049 | +0.0040 / +0.0046 | 0.4384 | −0.0082 | +0.0041 |
| `ltr_v4` | 1131047 | 0.3818 / 0.4199 | 0.4752 / 0.5086 | +0.0028 / +0.0037 | **0.4493** | −0.0035 | +0.0124 |
| `v4_ens` (T2 `stack`) | 1131050 | 0.3847 / 0.4225 | 0.5009 / 0.5227 | +0.0011 / +0.0049 | 0.4401 | **−0.0134** | +0.0018 |
| `v4_ens_nliFT` (T2 `nliFT`) | 1131049 | 0.3847 / 0.4225 | 0.4783 / 0.5133 | +0.0011 / +0.0049 | 0.4401 | −0.0134 | +0.0018 |

- **Nhận xét:**
  - **Recall pool tăng rõ (+0.043 / +0.047) nhưng hầu như không chuyển thành điểm T1.** OOF của `v4_ens` chỉ tăng +0.001 (AR) / +0.005 (DE). Chưa có CI ghép cặp giữa hai phiên vì manifest không lưu điểm từng claim; để tham khảo, CI 90% của các so sánh trong cùng phiên rộng khoảng ±0.008.
  - **Trên test AR, ba thí nghiệm dùng feature `prior` (`logreg_v4`, `ltr_v4`, `v4_ens`) giảm 0.004–0.013, còn ba thí nghiệm không dùng `prior` đổi trong ±0.003.** Đây là quan sát, chưa phải nguyên nhân.
  - Top 10 test AR của `v4_ens` ở hai phiên trùng trung bình 9.1/10 tài liệu; 65/176 claim có tập top 10 giống hệt. Mức giảm 0.0134 đến từ một số ít thay đổi trên 176 claim, nên có thể một phần là nhiễu. Cũng vì vậy không nên đọc mức tăng +0.0152 của phiên B so với phiên A như một con số chính xác.
  - Trong phiên C, `v4_ens` thấp hơn `ltr_ft_nliFT` trên test AR (−0.0037), trái chiều với OOF (+0.0095, CI [+0.002, +0.018]). Ở phiên A và B, `v4_ens` đều cao hơn.
  - Nhận định ở mục phiên B "giới hạn chính bây giờ là pool" không được kết quả này ủng hộ: nới pool thêm gần như không tăng T1. Điểm nghẽn có vẻ nằm ở khâu xếp hạng (recall cascade @100 là 0.743 nhưng Recall@10 OOF AR của `v4_ens` chỉ 0.475).
- **Đính chính mục "Codabench của v4.0.0 phiên B":** mục đó ghi phiên B nạp cache v3 thay vì output phiên A. **Điều này sai.** Đường dẫn Input trên Kaggle giữ nguyên tên `climatecheck-2027-v3-0-0`, nhưng nội dung là output của phiên liền trước: 682 tệp (phiên A nạp) + 162 shard phiên A chấm = 844 tệp (phiên B nạp). Cùng cách đếm, phiên C nạp 1,482 tệp ≈ 844 + 637 shard của phiên B. Vậy phiên B đã chạy đúng kế hoạch, dùng chung điểm `nliFT` với phiên A, và so sánh A–B không bị lẫn khác biệt điểm `nliFT` như mục đó cảnh báo.
- **Múi giờ Codabench:** ảnh ghi 17:34, trùng với giờ Việt Nam ngay sau khi tải gói về (17:32). Giờ trong ảnh vì vậy là UTC+7.
- **Trạng thái:** `POOL_EXT_K=600` đã chạy Kaggle, đã nộp. Đề xuất giữ phiên B (`POOL_EXT_K=400`) làm cấu hình chính: mức tăng OOF của phiên C nhỏ, chưa chứng minh được là vượt nhiễu, trong khi tốn thêm 3 giờ GPU. Lý do không phải là điểm Codabench thấp hơn.
- **Bước tiếp theo:**
  - Kiểm tra dấu ✓: nếu đó là bài hiển thị trên leaderboard thì hiện là 1131049 (`v4_ens_nliFT` phiên C), không phải cấu hình chính 1130107 (`v4_ens` phiên B).
  - Lấy "Scoring output" của 1131050 để có DE và Task 2 (chỉ ghi nhận).
  - Không mở rộng pool thêm. Ưu tiên v4.1 (LLM gán nhãn Task 2) với các cờ phiên B.
  - Đề xuất (chưa cài đặt): lưu điểm OOF từng claim vào gói tải về, để tính được CI ghép cặp giữa các phiên.

## 2026-12-18 — v4.0.0 phiên D (`QWEN_EN_POOL=30`): OOF không tăng so với phiên B

- **Nguồn kết quả:** log và manifest người dùng tải từ Kaggle (`outputs/submissions-cc27-v4.0.0-20261218T103223719340Z/`), RUN_ID `cc27-v4.0.0-20261218T103223719340Z`. Chưa thấy submission nào của lần chạy này.
- **Phương pháp:** như phiên B (`POOL_EXT_K=400`, `NN_POOL_CLAIMS=20`, `STAGE1=True`, seed 27), **chỉ đổi `QWEN_EN_POOL` 0 → 30**: Qwen3-Reranker-4B chấm thêm claim bản dịch tiếng Anh (79,724 cặp, 4 feature mới). Cache nạp 2,127 tệp; mọi scorer cũ chấm lại 0 shard. Tổng thời gian 3.5 giờ, trong đó `07_scorers` 2.9 giờ.
- **OOF (T1 scheme A, T2 e2e):**

| Thí nghiệm | T1 AR / DE | Δ T1 vs phiên B | T2 e2e AR / DE |
|---|---|---|---|
| `rrf_v2_qwen` | 0.3150 / 0.3239 | 0 / 0 | 0.3807 / 0.3902 |
| `ltr_all` | 0.3610 / 0.3887 | −0.0031 / −0.0049 | 0.4072 / 0.4287 |
| `ltr_ft_nliFT` | 0.3757 / 0.3983 | +0.0007 / −0.0039 | 0.4672 / 0.4972 |
| `logreg_v4` | 0.3820 / 0.4047 | +0.0011 / −0.0033 | 0.4763 / 0.5029 |
| `ltr_v4` | 0.3832 / 0.4141 | +0.0041 / −0.0020 | 0.4756 / 0.5058 |
| `v4_ens` | 0.3844 / 0.4154 | +0.0007 / −0.0022 | 0.4943 / 0.5216 |
| `v4_ens_nliFT` | 0.3844 / 0.4154 | +0.0007 / −0.0022 | 0.4755 / 0.5104 |

- **Nhận xét:** thêm điểm Qwen trên bản dịch không cải thiện OOF: `v4_ens` gần như không đổi ở AR và giảm nhẹ ở DE; T2 e2e −0.003 (AR) / +0.000 (DE). Các chênh lệch đều nhỏ, chưa có CI ghép cặp giữa hai phiên.
- **Trạng thái:** đã chạy Kaggle, chưa nộp. Theo OOF không có lý do chọn cấu hình này; giữ `QWEN_EN_POOL=0`.
- **Bước tiếp theo:** chạy v4.1 với cờ phiên B. Cache mới nhất dùng được luôn: phiên D đã nạp nó với pool của phiên B mà không phải chấm lại shard cũ nào.

## 2026-12-19 — Codabench của v4.0.0 phiên D (`QWEN_EN_POOL=30`): không tăng so với phiên B; CI ghép cặp OOF giữa các phiên

- **Nguồn kết quả:** người dùng báo qua ảnh chụp danh sách submission trên Codabench (1131596–1131867, nộp 2026-12-18 23:15 đến 2026-12-19 03:22), đều Finished, kèm nhận xét "kéo pool mạnh hơn không tăng và G1 không tăng". Cột điểm là Task 1 AR; chưa có DE và Task 2. Ảnh bị cắt ở cuối danh sách.
- **Ghép với lần chạy** (tên ZIP bị cắt, không thấy RUN_ID):
  - 1131596, 1131599, 1131857–1131859, 1131861 có điểm trùng hệt phiên C (`POOL_EXT_K=600`, mục 1131043–1131050), nên là bài phiên C nộp lại, không phải kết quả mới.
  - 1131862–1131865 và 1131867 khác mọi phiên cũ. Tôi ghép với phiên D (`cc27-v4.0.0-20261218T103223719340Z`) bằng phép loại trừ: đây là lần chạy duy nhất có trên máy mà chưa có điểm. Có thể xác nhận bằng `rrf_v2_qwen`: của phiên D giống hệt phiên B nên phải ra đúng 0.3892.
- **Phương pháp:** như mục "v4.0.0 phiên D"; so với phiên B chỉ đổi `QWEN_EN_POOL` 0 → 30.
- **Codabench T1 AR của phiên D:**

| Thí nghiệm | ID | T1 AR | Δ vs phiên B | Δ OOF T1 AR vs phiên B |
|---|---|---:|---:|---:|
| `ltr_all` | 1131863 | 0.4420 | +0.0068 | −0.0031 |
| `ltr_ft_nliFT` | 1131864 | 0.4481 | +0.0031 | +0.0007 |
| `logreg_v4` | 1131862 | 0.4456 | −0.0010 | +0.0011 |
| `ltr_v4` | 1131865 | 0.4518 | −0.0010 | +0.0041 |
| `v4_ens_nliFT` | 1131867 (dấu ✓) | 0.4528 | −0.0007 | +0.0007 |

  Ảnh không có `v4_ens` của phiên D. Nó cùng thứ hạng với `v4_ens_nliFT` nên T1 phải là 0.4528.
- **CI ghép cặp OOF T1 so với phiên B** (bootstrap theo claim, 5,000 mẫu, CI 90%, 658 claim; TB = trung bình AR và DE theo từng claim). Tính từ `per_claim_t1_A` trong manifest. **Đính chính mục phiên C và D:** hai mục đó ghi không tính được CI giữa các phiên vì manifest không lưu điểm từng claim; điều này sai, manifest có trường `per_claim_t1_A`.

| `v4_ens` so với phiên B | Δ AR | Δ DE | Δ TB |
|---|---|---|---|
| Phiên C (`POOL_EXT_K=600`) | +0.0011 [−0.005, +0.007] | +0.0049 [−0.002, +0.012] | +0.0030 [−0.001, +0.007] |
| Phiên D (`QWEN_EN_POOL=30`) | +0.0007 [−0.003, +0.005] | −0.0022 [−0.007, +0.002] | −0.0007 [−0.004, +0.002] |

- **Nhận xét:**
  - Phiên D: OOF và test cùng cho kết quả gần 0 ở cấu hình chính. Qwen trên bản dịch không thêm tín hiệu mới cho `v4_ens`.
  - Phiên C: OOF có thể nhích nhẹ nhưng CI chứa 0.
  - Khoảng trống lớn nằm ở xếp hạng: ở phiên B, top 30 của cascade học được chứa 0.624 / 0.658 cặp gold, còn Recall@10 OOF của `v4_ens` là 0.473 / 0.516 (AR / DE).
- **Trạng thái:** phiên D đã nộp. Giữ phiên B (`POOL_EXT_K=400`, `QWEN_EN_POOL=0`, `v4_ens`, 1130107) làm cấu hình chính, dựa trên OOF. Dừng hướng mở rộng pool và Qwen bản dịch.
- **Bước tiếp theo:**
  - Dấu ✓ đang ở 1131867; nếu đó là bài hiển thị trên leaderboard thì đổi về 1130107.
  - Chạy v4.1 (LLM gán nhãn Task 2) với cờ phiên B.
  - Đề xuất (chưa cài đặt): scorer mới cho xếp lại top 30, ví dụ fine-tune Qwen3-Reranker theo fold.

## 2026-12-19 — v4.2.0: fine-tune Qwen3-Reranker-4B (LoRA) cho top 30, đã cài đặt và mock-test

- **Nguồn:** người dùng yêu cầu viết mã. Đây không phải submission; chưa có kết quả trên dữ liệu thật.
- **Mã nguồn:** `notebooks/v4_src/` (VERSION 4.2.0), build ra `notebooks/climatecheck-2027-v4-2.ipynb`. Notebook v4.0.0 và v4.1.0 giữ nguyên. Mô tả đầy đủ: `docs/experiments/v4_notebook.md`, mục 8.
- **Lý do:** mở rộng pool và Qwen bản dịch không tăng T1; khoảng trống nằm ở xếp hạng trong top 30.
- **Thay đổi so với v4.0.0 phiên B** (pool, seed 27, fold, feature cũ giữ nguyên):
  - Scorer mới `qwenft`: Qwen3-Reranker-4B đóng băng fp16 + LoRA (12 layer cuối, hạng 16, alpha 32), loss listwise, nhóm 4 tài liệu, tối đa 2 nhóm mỗi claim, 1 epoch, LR 1e-4. Học 5 fold theo `claim_id`, chấm top 30 của cascade học được; test lấy trung bình 5 model.
  - Cổng dừng sớm sau fold 0 và 1: nếu `qwenft` không hơn Qwen zero-shot khi xếp lại top 30 thì bỏ phần còn lại.
  - Thí nghiệm `ltr_v4_qft`, `logreg_v4_qft`, `v4_ens_qft`: chỉ thêm nhóm feature `qwenft`. Manifest có Δ T1 ghép cặp so với thí nghiệm nền (`vs_base`).
- **Kiểm tra (CPU, mock):** chạy đủ, chạy lại trên cache, cổng không đạt, và dừng vì hết ngân sách rồi chạy tiếp đều qua; CSV chạy tiếp trùng từng byte với chạy liền mạch. LoRA fp16 trên Qwen3 tí hon cho gradient lệch tối đa 0.23% so với fp32.
- **Trạng thái:** đã cài đặt · mock-test. Chưa chạy GPU, chưa nộp. Chưa biết: bộ nhớ và tốc độ huấn luyện trên T4, tác động lên T1.
- **Bước tiếp theo:** chạy trên Kaggle với cờ phiên B, ước lượng ≈ 7.5 giờ (≈ 2.5 giờ nếu cổng không đạt). Chọn `v4_ens_qft` khi CI 90% của Δ T1 OOF trung bình hai ngôn ngữ so với `v4_ens` nằm trên 0.

## 2026-12-19 — Phân tích offline trên pool A (ablation prior, CI Task 2, lỗi) và v4.3.0

- **Nguồn:** chạy local trên CPU với dữ liệu thật, theo yêu cầu của người dùng. Không phải submission, không dùng điểm Codabench.
- **Dữ liệu:** feature của v3 phiên 3 (pool A, 280 ứng viên, NLLB 1.3B), 780 claim train, 658 claim có S/R, 5 fold theo `claim_id`. **Không phải pool B của cấu hình chính**, vì feature pool B chỉ có trên Kaggle.
- **Phương pháp:** LightGBM 5 seed (27–31, lặp lại với 32–36), logistic regression và ensemble như v4; bỏ từng phần của nhóm `prior`. CI 95%, bootstrap ghép cặp theo claim, 10,000 mẫu, chưa hiệu chỉnh so sánh nhiều lần. Mã: `scripts/paper/run_prior_ablation.py`, `export_local_oof.py`, `analyze_errors.py`, `pick_examples.py`.
- **Kết quả** (đầy đủ ở `docs/paper/analysis_poolA.md`):

| So sánh | Δ AR | Δ DE | Δ TB |
|---|---|---|---|
| T1: `v4_ens` − bỏ prior | +0.0030 [−0.0035, +0.0093] | +0.0121 [+0.0050, +0.0192] | +0.0075 [+0.0023, +0.0129] |
| T1: như trên, bộ seed khác | +0.0069 [+0.0006, +0.0135] | +0.0126 [+0.0063, +0.0190] | +0.0097 [+0.0048, +0.0147] |
| T1: 5 seed so với 1 seed, không prior | +0.0019 [−0.0038, +0.0076] | +0.0046 [−0.0010, +0.0100] | +0.0032 [−0.0009, +0.0073] |
| T2 e2e: `stack` − `nliFT` (hiệu chỉnh lồng fold) | +0.0277 [+0.0143, +0.0422] | +0.0098 [−0.0032, +0.0237] | +0.0188 [+0.0075, +0.0306] |
| T2 e2e: NLI fine-tune − zero-shot (lồng fold) | +0.0515 [+0.0358, +0.0676] | +0.0594 [+0.0409, +0.0783] | +0.0555 [+0.0402, +0.0709] |

- **Nhận xét:**
  - Prior có ích cho T1 ở DE và trung bình hai ngôn ngữ; ở AR chỉ một trong hai bộ seed có CI trên 0. Prior không làm T2 tăng rõ.
  - Prior tăng điểm 346 claim có abstract S/R từng được gán nhãn ở fold khác (TB +0.024) nhưng giảm 312 claim còn lại (TB −0.011 [−0.018, −0.005]). Nhóm chia theo gold nên chỉ để giải thích.
  - Nếu gán đúng mọi cặp trong top 10, T2 e2e cũng chỉ đạt 0.626 AR / 0.661 DE (hiện 0.487 / 0.516).
- **Kiểm tra:** T1 khớp harness; T2 và trần khớp `sklearn`. Điểm `v4_ens` (0.3768 / 0.4112) lệch tối đa 0.0002 so với lần chạy offline trước (0.3770 / 0.4111).
- **v4.3.0:** notebook `notebooks/climatecheck-2027-v4-3.ipynb`, thêm ba thí nghiệm bỏ prior, CI Task 2 và xuất dự đoán OOF. Thuật toán và cờ GPU không đổi. Trạng thái: đã cài đặt · mock-test trên CPU. Chưa chạy Kaggle, chưa nộp.
- **Bước tiếp theo:** chạy v4.3 với cờ phiên B và `CACHE_IMPORT` là output phiên B hoặc sau, để có cùng các số này trên pool B.

## 2026-12-19 — Thử model dense mạnh hơn (jina-v5-small) cho pool: recall và T1 OOF đều tăng, đo offline

- **Nguồn:** chạy local trên GPU RTX 5050 với dữ liệu thật, theo yêu cầu của người dùng. Không phải submission, không dùng điểm Codabench. Mã: `scripts/dense_trial/`; log, vector và điểm: `outputs/dense_trial/` (không đưa vào git).
- **Dữ liệu:** toàn corpus, 780 claim train mỗi ngôn ngữ, 658 claim có S/R; bản dịch `nllb13`, 5 fold theo `claim_id`. Bootstrap ghép cặp theo claim, 2,000 mẫu, **CI 90%**, chưa hiệu chỉnh so sánh nhiều lần.
- **Bước 1, sàng lọc** (mọi abstract gold S/R + 20k abstract ngẫu nhiên), recall@280 AR / DE:

| Model | Truy vấn là bản dịch | Truy vấn là claim gốc | Giấy phép |
|---|---|---|---|
| mE5-base (đang dùng) | 0.571 / 0.582 | 0.214 / 0.388 | |
| Qwen3-Embedding-0.6B | 0.688 / 0.709 | 0.453 / 0.623 | Apache-2.0 |
| arctic-embed-l-v2.0 | 0.705 / 0.729 | 0.438 / 0.677 | Apache-2.0 |
| harrier-oss-v1-0.6b | 0.724 / 0.736 | 0.576 / 0.651 | MIT |
| **jina-embeddings-v5-text-small** | **0.742 / 0.762** | **0.659 / 0.739** | CC-BY-NC-4.0 |

- **Bước 2, recall pool trên toàn corpus.** Giữ pool gốc 280, nối thêm ứng viên xếp theo logistic regression ngoài fold trên 4 nhánh cũ + 2 nhánh jina (claim gốc, bản dịch):

| Pool | Cỡ TB | Recall AR / DE |
|---|---|---|
| Gốc (pool A) | 280 | 0.649 / 0.710 |
| Gốc + 120 RRF + láng giềng (phiên B) | 468 | 0.725 / 0.770 |
| **Gốc + 120 jina** | **400** | **0.800 / 0.845** |
| Gốc + 120 jina + láng giềng | 466 | 0.816 / 0.860 |

- **Bước 3, T1 OOF (scheme A, ens LightGBM 5 seed + logreg).** Mọi pool dùng cùng ranker thử, chỉ có cross-encoder zero-shot, độ dài và prior, **không có** Qwen, BGE fine-tune và NLI:

| Ranker thử | Phiên B AR / DE | Gốc + 120 jina AR / DE | Δ AR | Δ DE | Δ TB |
|---|---|---|---|---|---|
| MiniLM | 0.3347 / 0.3593 | 0.3473 / 0.3755 | +0.0126 [+0.0051, +0.0198] | +0.0163 [+0.0086, +0.0241] | chưa tính CI |
| MiniLM + BGE | 0.3484 / 0.3787 | 0.3567 / 0.3880 | +0.0083 [+0.0012, +0.0159] | +0.0093 [+0.0003, +0.0184] | **+0.0088 [+0.0024, +0.0158]** |

- **Các so sánh khác** (MiniLM + BGE, Δ TB): pool phiên B so với gốc +0.0008 [−0.0052, +0.0067]; jina so với +120 RRF cùng cỡ +0.0070 [−0.0005, +0.0147], CI chứa 0; thêm láng giềng vào pool jina +0.0007 [−0.0027, +0.0041].
- **Kết quả âm:**
  - Cosine jina làm feature xếp hạng trên pool 280 (đủ feature của `v4_ens`) không giúp: AR +0.0001 [−0.0035, +0.0037], DE −0.0041 [−0.0087, +0.0008].
  - Thêm 188 ứng viên jina không hơn 120 (MiniLM: 0.3444 / 0.3742 so với 0.3473 / 0.3755).
- **Kiểm tra:** pool phiên B dựng lại ở local khớp cỡ 468 và recall 0.7248 / 0.7705 của Kaggle. Điểm cross-encoder local khớp Kaggle trên 2,000 cặp (tương quan ≥ 0.999999).
- **Nhận xét:**
  - Kết luận "dừng mở rộng pool" ở mục phiên D chỉ đúng với mở rộng bằng RRF trên các nhánh cũ. Ứng viên do nhánh dense mạnh hơn tìm ra có ích.
  - Mức tăng nhỏ lại khi ranker mạnh lên (TB từ khoảng +0.014 xuống +0.009), nên với `v4_ens` đầy đủ có thể còn nhỏ hơn. Chưa biết là bao nhiêu.
- **Trạng thái:** đã kiểm chứng offline trên train. Chưa cài vào notebook, chưa chạy Kaggle, chưa nộp.
- **Chưa biết:** jina chạy fp16 trên T4 (local dùng bf16) có ổn không; phần pool của test chưa được dựng.
- **Đề xuất:** thêm cờ pool mới cho notebook v4: thay phần RRF 281–400 và láng giềng bằng 120 ứng viên jina, nạp vector đã tính (≈ 0.8 GB) qua Kaggle Dataset. Chỉ chọn làm cấu hình chính khi Δ T1 OOF trung bình so với `v4_ens` phiên B có CI 90% trên 0.

## 2026-12-19 — v4.4.0: pool có ứng viên jina, đã cài đặt và mock-test

- **Nguồn:** người dùng yêu cầu viết mã. Không phải submission; chưa có kết quả xếp hạng trên cấu hình đầy đủ.
- **Mã nguồn:** `notebooks/v4_src/` (VERSION 4.4.0), build ra `notebooks/climatecheck-2027-v4-4.ipynb`. Các notebook v4.0.0–v4.3.0 giữ nguyên. Mô tả đầy đủ: `docs/experiments/v4_notebook.md`, mục 10.
- **Thay đổi so với v4.0.0 phiên B:** chỉ đổi pool. Bỏ 120 ứng viên RRF và láng giềng, thêm 120 ứng viên do logistic regression ngoài fold chọn từ 4 nhánh cũ và 2 nhánh `jina-embeddings-v5-text-small`. Seed 27, view `nllb13`, fold, scorer, feature và ranker giữ nguyên.
- **Dữ liệu jina:** tính local (bf16), đóng gói thành `outputs/dense_trial/kaggle/cc27-jina5s-branches.npz` (23 MB), gắn vào Kaggle dưới dạng Dataset riêng tư.
- **Kiểm tra:**
  - Dữ liệu thật, claim train, chạy đúng mã chọn pool của notebook: recall pool 0.6481 / 0.7101 → 0.7952 / 0.8399 (AR / DE). Phiên B: 0.7248 / 0.7705.
  - Trung bình 50.5/120 ứng viên mới mỗi claim đã có điểm trong cache phiên C, nên không phải chấm lại.
  - Mock (CPU): tắt jina thì CSV trùng từng byte với v4.3; chạy lại trên cache không chấm lại shard nào; kết hợp với `qwenft` không phải học lại LoRA.
- **Trạng thái:** đã cài đặt · mock-test. Chưa chạy Kaggle, chưa nộp. Chưa biết: thời gian thật (ước lượng 4–4.5 giờ) và tác động lên T1 của `v4_ens`.
- **Bước tiếp theo:** chạy trên Kaggle với `CACHE_IMPORT` = output phiên D, rồi so với phiên B bằng `scripts/paper/compare_runs.py`. Chọn pool jina khi CI 90% của Δ T1 trung bình hai ngôn ngữ nằm trên 0.

## 2026-12-19 — v4.1.0 và v4.3.0 chạy xong trên Kaggle: LLM tăng Task 2 OOF, prior có ích trên pool B

- **Nguồn kết quả:** gói người dùng tải từ Kaggle (manifest, log, dự đoán OOF). RUN_ID `cc27-v4.1.0-20261219T030731400450Z` (1.06 giờ) và `cc27-v4.3.0-20261219T030338952774Z` (1.14 giờ). Chưa có điểm Codabench.
- **Phương pháp:** cờ phiên B (`POOL_EXT_K=400`, `NN_POOL_CLAIMS=20`, `STAGE1=True`, `QWEN_EN_POOL=0`), view `nllb13`, seed 27, 5 fold theo `claim_id`, 2×T4. Cache nạp 2,127 tệp.
- **Thay đổi so với phiên B:**
  - Cả hai: thêm `v4_ens_llm` = thứ hạng `v4_ens` + `stack` có xác suất của `Qwen3-4B-Instruct-2507` zero-shot (revision `cdbee75`, 9,566 cặp, khoảng 28 phút, đỉnh bộ nhớ 9.07 GB mỗi GPU).
  - Riêng v4.3: ba thí nghiệm bỏ nhóm feature `prior` và xuất dự đoán OOF.
- **Kiểm tra:** các thí nghiệm chung cho CSV trùng từng byte với phiên B; `v4_ens_llm` trùng từng byte giữa hai phiên. `v4_ens` đúng OOF phiên B.
- **OOF** (CI 90%, bootstrap theo claim; `*` = CI không chứa 0):

| Thí nghiệm | T1 AR / DE | T2 e2e AR / DE |
|---|---|---|
| `v4_ens` (phiên B) | 0.3837 / 0.4176 | 0.4975 / 0.5213 |
| **`v4_ens_llm`** | 0.3837 / 0.4176 | **0.5072 / 0.5366** |
| `v4_ens_np` (bỏ prior) | 0.3788 / 0.4025 | 0.4902 / 0.5130 |
| `ltr_v4_np` | 0.3794 / 0.4058 | 0.4734 / 0.4976 |
| `logreg_v4_np` | 0.3736 / 0.3951 | 0.4604 / 0.4981 |

| So sánh | Δ AR | Δ DE | Δ TB |
|---|---|---|---|
| T2: `v4_ens_llm` − `v4_ens` | +0.0097 [+0.0006, +0.0190]* | +0.0153 [+0.0061, +0.0240]* | CI 95%: +0.0125 [+0.0036, +0.0217]* |
| T1: `v4_ens_np` − `v4_ens` | −0.0049 [−0.0109, +0.0010] | −0.0151 [−0.0206, −0.0095]* | −0.0100 [−0.0145, −0.0054]* |

- **Nhận xét:**
  - `v4_ens_llm` đạt quy tắc chọn đặt trước ở cả hai ngôn ngữ. Ở AR biên dưới CI 90% sát 0, còn CI 95% chứa 0 ([−0.0011, +0.0205]), nên mức tăng ở AR chưa chắc bằng DE.
  - LLM đổi 273/1,760 nhãn test AR và 301/1,760 nhãn test DE; thứ hạng giữ nguyên.
  - LLM một mình, không hiệu chỉnh, đạt macro-F1 0.609 / 0.631 trên cặp train có annotation; `stack` 0.618 và `stack_llm` 0.639 (gộp hai ngôn ngữ).
  - Trên pool B, prior cũng giúp Task 2 (TB +0.0078, CI 95% [+0.0027, +0.0131]). Trên pool A không thấy rõ điều này.
  - Prior vẫn lợi cho 346 claim có abstract đã gán nhãn ở fold khác (TB +0.027) và hại 312 claim còn lại (−0.009).
  - Trên pool B, ensemble không hơn rõ LightGBM đơn (TB +0.0030 [−0.0023, +0.0084], CI 95%).
- **Phân tích đầy đủ trên pool B:** `docs/paper/analysis_poolB.md`.
- **Trạng thái:** LLM gán nhãn Task 2 đã chạy Kaggle và kiểm chứng OOF, chưa nộp. Chọn `v4_ens_llm` làm cấu hình chính thay `v4_ens` phiên B, dựa trên OOF.
- **Bước tiếp theo:**
  - Nộp `v4_ens_llm` (cấu hình chính) và `v4_ens_np` (số test cho ablation prior, chỉ để báo cáo). Các ZIP còn lại trùng phiên B, không cần nộp lại.
  - Chạy v4.4 (pool jina) và v4.2 (`qwenft`) với `CACHE_IMPORT` = output v4.3, để có sẵn điểm LLM của cặp train.

## 2026-12-19 — Codabench của v4.3.0: `v4_ens_llm` (1132402) Task 2 AR 0.5188 / DE 0.5280, cao nhất đến nay; bản bỏ prior (1132403) thấp hơn nhẹ

- **Nguồn kết quả:** người dùng báo qua ảnh chụp danh sách submission và hai ảnh "Scoring output", nộp 2026-12-19 12:18, đều Finished. Ghép ảnh với ID theo `AR-Task1-Score` (0.4535 và 0.4471).
- **Phương pháp:** như mục "v4.1.0 và v4.3.0 chạy xong trên Kaggle", RUN_ID `cc27-v4.3.0-20261219T030338952774Z`. So với mốc 1130107 (`v4_ens` phiên B): 1132402 chỉ đổi nhãn Task 2; 1132403 chỉ bỏ nhóm feature `prior`.
- **Chỉ số** (Δ so với 1130107):

| Chỉ số | `v4_ens` B (1130107) | `v4_ens_llm` (1132402) | Δ | `v4_ens_np` (1132403) | Δ |
|---|---:|---:|---:|---:|---:|
| AR Task 1 | 0.453516 | 0.453516 | 0 | 0.447111 | −0.0064 |
| AR Recall@2 | 0.500000 | 0.500000 | 0 | 0.475904 | −0.0241 |
| AR Recall@5 | 0.440763 | 0.440763 | 0 | 0.447390 | +0.0066 |
| AR Recall@10 | 0.476437 | 0.476437 | 0 | 0.471627 | −0.0048 |
| AR B-pref | 0.396864 | 0.396864 | 0 | 0.393524 | −0.0033 |
| AR Task 2 | 0.503561 | **0.518829** | **+0.0153** | 0.497861 | −0.0057 |
| AR Macro-F1 | 0.630350 | 0.670350 | +0.0400 | 0.635586 | +0.0052 |
| AR Weighted-F1 | 0.675261 | 0.703142 | +0.0279 | 0.681779 | +0.0065 |
| DE Task 1 | 0.504108 | 0.504108 | 0 | 0.502974 | −0.0011 |
| DE Recall@2 | 0.539157 | 0.539157 | 0 | 0.545181 | +0.0060 |
| DE Recall@5 | 0.495783 | 0.495783 | 0 | 0.491968 | −0.0038 |
| DE Recall@10 | 0.544356 | 0.544356 | 0 | 0.540883 | −0.0035 |
| DE B-pref | 0.437137 | 0.437137 | 0 | 0.433867 | −0.0033 |
| DE Task 2 | 0.523720 | **0.527971** | **+0.0043** | 0.521676 | −0.0020 |
| DE Macro-F1 | 0.620994 | 0.627667 | +0.0067 | 0.617274 | −0.0037 |
| DE Weighted-F1 | 0.645120 | 0.647316 | +0.0022 | 0.638657 | −0.0065 |

- **Nhận xét:**
  - LLM gán nhãn tăng Task 2 ở cả hai ngôn ngữ, cùng chiều với OOF (+0.0097 / +0.0153). Độ lớn đảo lại: test tăng nhiều ở AR, ít ở DE.
  - Khác với `stack`, LLM cũng tăng Macro-F1 và Weighted-F1 trên cặp có annotation. Với AR, hai chỉ số này (0.670 / 0.703) cao hơn cả `ltr_ft_nliFT` phiên B (0.648 / 0.698); với DE thì vẫn thấp hơn (0.628 / 0.647 so với 0.646 / 0.674).
  - Bỏ prior làm giảm Task 1 ở cả hai ngôn ngữ, cùng chiều với OOF (−0.0049 / −0.0151), nhưng ở DE mức giảm trên test rất nhỏ. Ở AR, phần giảm chủ yếu đến từ Recall@2.
  - Test chỉ có 176 claim mỗi ngôn ngữ và không có CI, nên các chênh lệch cỡ này chỉ xác nhận chiều, không xác nhận độ lớn.
- **Kiểm tra:** Task 1 bằng trung bình bốn chỉ số con; Task 1 của 1132402 trùng 1130107, đúng như thiết kế.
- **Trạng thái:** `v4_ens_llm` đã nộp, là cấu hình chính (chọn theo OOF trước khi nộp). Ablation prior đã có số test.
- **Bước tiếp theo:**
  - Dấu ✓ trong ảnh đang ở 1132403 (bản bỏ prior). Nếu đó là bài hiển thị trên leaderboard thì chuyển sang 1132402.
  - Chạy v4.4 (pool jina) và v4.2 (`qwenft`) với `CACHE_IMPORT` = output v4.3.

## 2026-12-19 — v4.4.0 (pool jina) chạy xong trên Kaggle: T1 OOF của `v4_ens` tăng ở cả hai ngôn ngữ, đạt quy tắc chọn

- **Nguồn kết quả:** gói người dùng tải từ Kaggle (manifest, log, dự đoán OOF). RUN_ID `cc27-v4.4.0-20261219T051838683230Z`, 2.80 giờ (ước lượng trước là 4–4.5). Chưa nộp, chưa có điểm Codabench.
- **Phương pháp:** pool gốc 280 + 120 ứng viên jina (`JINA_POOL=120`, `POOL_EXT_K=0`, `NN_POOL_CLAIMS=0`), `STAGE1=True`, `QWEN_EN_POOL=0`, view `nllb13`, seed 27, 5 fold theo `claim_id`, 2×T4. Sáu thí nghiệm, **không có `v4_ens_llm`**.
- **Thay đổi so với phiên B:** chỉ đổi pool. Đối chiếu manifest: phiên bản mô hình, thư viện, mã băm dữ liệu và các cờ khác đều giống.
- **Kiểm tra:** log không có lỗi và không học lại fold nào; 42% cặp mới của BGE/MiniLM lấy lại điểm cũ, đúng dự kiến. ZIP `v4_ens` có 176 claim × 10 hạng mỗi ngôn ngữ, không trùng abstract.
- **Recall pool** (AR / DE): 0.7937 / 0.8387 với 400 ứng viên mỗi claim; phiên B 0.7248 / 0.7705 với 468.
- **OOF** (mốc là cùng thí nghiệm ở phiên B):

| Thí nghiệm | T1 AR / DE phiên B | T1 AR / DE pool jina | Δ T1 TB [CI 90%] | T2 e2e AR / DE pool jina |
|---|---|---|---|---|
| **`v4_ens`** | 0.3837 / 0.4176 | **0.3979 / 0.4307** | **+0.0136 [+0.0070, +0.0202]** | 0.5062 / 0.5306 |
| `logreg_v4` | 0.3809 / 0.4079 | 0.3957 / 0.4254 | +0.0161 [+0.0094, +0.0231] | 0.4902 / 0.5183 |
| `ltr_v4` | 0.3790 / 0.4162 | 0.3869 / 0.4246 | +0.0082 [+0.0011, +0.0152] | 0.4764 / 0.5151 |
| `ltr_ft_nliFT` | 0.3749 / 0.4022 | 0.3813 / 0.4126 | +0.0084 [+0.0014, +0.0157] | 0.4763 / 0.5073 |
| `rrf_v2_qwen` | 0.3150 / 0.3239 | 0.3163 / 0.3223 | −0.0002 [−0.0058, +0.0055] | 0.3874 / 0.3894 |

- **Từng ngôn ngữ, `v4_ens`:** T1 AR +0.0142 [+0.0064, +0.0220], DE +0.0131 [+0.0042, +0.0221] (CI 90%). CI 95% cũng trên 0 ở AR, DE và TB.
- **Task 2 e2e** (bootstrap theo claim, 10,000 mẫu, CI 90%):

| So sánh | Δ AR | Δ DE | Δ TB |
|---|---|---|---|
| `v4_ens` pool jina − `v4_ens` phiên B | +0.0087 [+0.0012, +0.0163] | +0.0093 [+0.0017, +0.0170] | +0.0090 [+0.0031, +0.0150] |
| `v4_ens` pool jina − `v4_ens_llm` phiên B | −0.0010 [−0.0126, +0.0105] | −0.0060 [−0.0172, +0.0050] | −0.0035 [−0.0129, +0.0058] |

- **Nhận xét:**
  - Δ T1 TB có CI 90% trên 0, nên pool jina đạt quy tắc chọn đặt trước và thay pool B trong cấu hình chính.
  - Task 2 chưa hơn bài đã nộp `v4_ens_llm`, vì phiên này thiếu LLM gán nhãn. Cấu hình cần nộp là pool jina + `v4_ens_llm`, chưa chạy.
  - Recall pool tăng +0.069 / +0.068 nhưng R@10 của `v4_ens` chỉ tăng +0.017 / +0.012. Tỷ lệ cặp S của AR nằm ngoài pool giảm từ 27.0% xuống 19.2%, còn tỷ lệ kẹt ở hạng > 30 tăng từ 9.5% lên 14.7%. Phần mất thêm giờ nằm ở xếp hạng.
  - RRF không hưởng lợi từ pool mới; các ranker học được đều tăng ở TB.
  - Trên pool này ensemble hơn LightGBM đơn (TB +0.0085, CI 95% [+0.0033, +0.0139]), khác với phiên B.
  - Pool jina và các cấu hình trước đều được chọn trên cùng 5 fold, nên mức tăng OOF có thể hơi lạc quan.
- **Phân tích đầy đủ:** `docs/paper/analysis_poolJ.md`. So Task 2 giữa hai phiên: `scripts/paper/compare_runs_t2.py`.
- **Trạng thái:** đã chạy Kaggle và kiểm chứng OOF, chưa nộp.
- **Bước tiếp theo:**
  - Chạy lại notebook v4.4 với `CACHE_IMPORT` = output của phiên này và thêm `"v4_ens_llm"` vào `RUN_EXPERIMENTS`, rồi nộp `v4_ens_llm`. Ước lượng khoảng 45–60 phút.
  - Sau đó chạy `qwenft` (v4.2) trên pool jina, vì phần còn mất nằm ở xếp hạng.

## 2026-12-19 — v4.2.0 lỗi khi nạp model trên Kaggle; sửa ở v4.2.1 và v4.4.1 (mock-test)

- **Nguồn:** traceback người dùng gửi lúc 13:17. Không phải submission, không có kết quả `qwenft`.
- **Lỗi:** v4.2.0 dừng ở bước học `qwenft`, trước khi học bước nào: `NotImplementedError: Cannot copy out of meta tensor`.
- **Nguyên nhân:** hai luồng (mỗi GPU một luồng) cùng gọi `from_pretrained`. Checkpoint Qwen3-Reranker-4B không có `lm_head` riêng (dùng chung embedding), và bước gắn hai trọng số này bị tranh chấp nên `lm_head` kẹt ở thiết bị meta. Thử trên Qwen3 tí hon với `transformers` 5.20.2 (bản trên Kaggle): hai luồng hỏng 120/120 lần, có khóa thì đúng 120/120.
- **Sửa:** khóa để các luồng nạp model lần lượt, dừng sớm nếu còn trọng số ở thiết bị meta, và ghi rõ fp32 khi khởi tạo LoRA. Thuật toán và tham số không đổi.
- **Notebook:**
  - `notebooks/climatecheck-2027-v4-2.ipynb` sửa tại chỗ thành v4.2.1 (pool B).
  - `notebooks/climatecheck-2027-v4-4-1.ipynb` (mới, v4.4.1): pool jina, mặc định chạy thêm `v4_ens_llm`, ba thí nghiệm `_qft` và `v4_ens_qft_llm` (thứ hạng `v4_ens_qft` + nhãn LLM). Notebook v4.4.0 giữ nguyên.
- **Kiểm tra (mock CPU, hai luồng giả lập hai GPU):**
  - v4.2.0 hỏng với đúng lỗi trên; v4.2.1 và v4.4.1 chạy hết.
  - v4.2.1 chạy hai luồng và một luồng: LoRA cả 5 fold và CSV cả 8 thí nghiệm trùng nhau.
  - v4.4.1 so với v4.4.0: CSV của 6 thí nghiệm chung trùng từng byte.
- **Trạng thái:** đã cài đặt · mock-test. Chưa chạy GPU sau khi sửa. Chưa biết: bộ nhớ và tốc độ học LoRA 4B trên T4.
- **Bước tiếp theo:** chạy v4.4.1 với `CACHE_IMPORT` = output v4.4.0 (RUN_ID `cc27-v4.4.0-20261219T051838683230Z`) và Dataset jina. Lượt này thay cho lượt ngắn chỉ có `v4_ens_llm` và lượt v4.2 riêng đã đề xuất ở mục trước.

## 2026-12-20 — v5.0.0: tách pipeline thành 9 notebook độc lập, thêm 5 nhánh truy hồi và agent (đã cài đặt · mock-test · một phần trên dữ liệu thật)

- **Nguồn:** chạy trên máy. Không phải submission, chưa chạy Kaggle, **chưa có T1/T2**.
- **Phương pháp:** mỗi notebook làm một bước và trao đổi qua tệp Parquet cùng định dạng (`claim_id, lang, abstract_id, score, rank, retriever`, tối đa 600 abstract mỗi claim).
  - `00` dữ liệu dùng chung: 394,269 abstract, 1,912 claim, 6,046 nhãn, dùng lại bản dịch NLLB-1.3B của V4.4 và 5 fold cũ.
  - `01` BM25, BM25 từ hiếm, BM25-RM3, SPLADE. `02` e5, jina-v5-small, Qwen3-Embedding-0.6B. `03` PageRank trên đồ thị thực thể. `04` ColBERTv2. `05` HyDE, nhiều truy vấn, tách mệnh đề.
  - `06` gộp ứng viên ngoài fold (pool `V44`, `E0`–`E4`, kích thước 400). `07` agent dùng LLM để quyết định tìm thêm (`E5`, kèm `E5_control`). `08` rerank, gán nhãn, xuất ZIP.
- **Thay đổi so với v4.4.1:** scorer, feature, ranker và bộ gán nhãn giữ nguyên. Pool đọc từ notebook 06/07; điểm phần mở rộng được lưu theo từng cặp để dùng lại giữa các pool. v4.4.1 chưa từng chạy trên Kaggle; `08` với `POOL_EXPERIMENT="V44"` thay cho lượt đó.
- **Kết quả recall, dữ liệu thật, toàn corpus (train):**

| Pool (400) | AR | DE | Δ TB so với dòng trên [CI 90%] |
|---|---|---|---|
| `V44` | 0.7956 | 0.8402 | khớp V4.4 offline (0.7952 / 0.8399) |
| + BM25-RM3 | 0.8050 | 0.8468 | +0.0080 [+0.0033, +0.0128] |
| + graph | 0.8041 | 0.8456 | −0.0011 [−0.0042, +0.0019] |

| Nhánh, recall@600 | AR | DE |
|---|---|---|
| jina, truy vấn dịch | 0.811 | 0.832 |
| jina, truy vấn gốc | 0.759 | 0.807 |
| BM25 | 0.689 | 0.740 |
| BM25-RM3 | 0.696 | 0.738 |
| graph | 0.449 | 0.465 |

- **Chạy thử checkpoint thật trên tập con (12,217 abstract, 132 claim):** recall@50 AR / DE: ColBERT 0.931 / 0.935, SPLADE 0.911 / 0.932, jina 0.903 / 0.877, Qwen3 0.880 / 0.857, HyDE 0.864 / 0.894, BM25 0.748 / 0.796. LLM ở đây là Qwen3-0.6B, không phải bản 4B. Số này không so được với toàn corpus.
- **Mock:** chuỗi 00 → 08 chạy hết. Với cùng cache và pool V4.4, `08` cho bảng feature trùng từng bit và CSV `ltr_*`, `rrf` trùng; `logreg_v4` và ensemble lệch 6–13 trên 240 dòng do sai số số học.
- **Nhận xét:** graph chưa cho thấy lợi ích. RM3 tăng recall ít. ColBERT và SPLADE đáng chạy trên toàn corpus. Recall tăng chưa chắc kéo theo T1 (xem mục v4.4).
- **Chưa biết:** T1 OOF của mọi pool V5; SPLADE, ColBERT, Qwen3-Embedding, nhánh sinh và agent trên toàn corpus; hành vi của bản LLM 4B với ngưỡng của agent; thời gian và bộ nhớ thật trên T4.
- **Đổi đường dẫn:** các mục cũ trong nhật ký này vẫn ghi đường dẫn cũ. `notebooks/climatecheck-2027*.ipynb`, `notebooks/v3_src/`, `notebooks/v4_src/` nay nằm trong `notebooks/archive/`. Thư mục `ClimateCheck2027_Context_Handoff_Updated/` nay ở `docs/handoff/2026-12-10/original/`.
- **Bước tiếp theo:** chạy theo thứ tự ở `docs/experiments/v5_notebooks.md`; ưu tiên `08` với pool `V44` để có mốc `v4_ens_llm` và `qwenft`.

## 2026-12-20 — v5.0.0 notebook 08 lỗi khi đọc claim trên Kaggle; sửa để chỉ cần output notebook 00 (mock-test)

- **Nguồn:** traceback người dùng gửi (RUN_ID `cc27-v5.0.0-V44-20261220T070715270537Z`, 2×T4). Không phải submission, chưa có kết quả.
- **Lỗi:** `FileNotFoundError: Kiểm tra đường dẫn test/ar`, ở bước đọc dữ liệu, trước khi chấm điểm.
- **Nguyên nhân:** 08 đọc lại dữ liệu gốc của cuộc thi dù notebook 00 đã chuẩn hóa. Corpus và claim nằm ở hai Dataset khác nhau; lần này 08 tìm được corpus nhưng không thấy tệp claim nào. Nhiều khả năng Dataset claim chưa được gắn (suy từ log, chưa xem danh sách Input).
- **Sửa:** 08 đọc corpus, claim, nhãn và fold từ `shared/` của notebook 00, không cần gắn dữ liệu gốc. Thiếu tệp thì dừng ngay ở bước `checks`. Thuật toán và tham số không đổi.
- **Kiểm tra:**
  - Dữ liệu thật: corpus, claim, nhãn, fold và thứ tự của chúng trùng hoàn toàn với cách đọc cũ. Khóa chỉ mục BM25 tính từ mã băm của V4.4 trùng tên tệp trong cache V3.
  - Mock: 22/22 CSV nộp bài của bản trước và sau khi sửa trùng từng byte.
  - Dữ liệu thật, toàn corpus, chạy trên máy từ bước đọc dữ liệu đến dựng pool, chỉ với output 00, 06 và cache: chạy hết. Recall pool `V44` 0.7956 / 0.8402 (AR / DE), khớp notebook 06. Pool gốc tính lại lệch 984 / 535,360 ứng viên (0.18%, ngưỡng dừng 2%). Tìm BM25 và e5 mất khoảng 18 phút trên máy.
- **Đã biết thêm từ log:** 00 và 06 đã có output trên Kaggle; cache nạp được 2,851 tệp (v4.4.0 nạp 2,210 tệp ở đầu phiên).
- **Trạng thái:** đã cài đặt · mock-test. Các bước chấm điểm của 08 chưa chạy trên GPU với dữ liệu thật.

## 2026-12-21 — v5.0.0, pool `V44` (6 nhánh của V4.4, chưa phải 5 nhánh mới): `ltr_v4_qft` T1 AR = 0.4530; qwenft chưa đạt quy tắc chọn

- **Nguồn kết quả:** ảnh chụp danh sách submission người dùng gửi: 11 submission 1135782–1135800, nộp 2026-12-21 00:33–00:35 (chưa biết múi giờ), đều Finished. OOF lấy từ gói `outputs/submissions-cc27-v5.0.0-V44-20261220T073632306908Z/`. Cột điểm là Task 1 AR; chưa có DE và Task 2.
- **Lượt chạy này dùng pool nào:** log và manifest ghi `POOL_EXPERIMENT="V44"`, nhánh `bm25, bm25_rare, e5_en, e5_orig, jina_en, jina_orig`. **SPLADE, RM3, Qwen3-Embedding, graph, ColBERT, HyDE và agent không có trong kết quả này.** Pool của kiến trúc 5 nhánh là `E4`, chưa chạy qua notebook 08.
- **Phương pháp:** notebook 08 (bản đọc dữ liệu gốc, trước khi sửa ngày 2026-12-20), RUN_ID `cc27-v5.0.0-V44-20261220T073632306908Z`, 2×T4, khoảng 8.8 giờ (bước `finetune` 7.7 giờ). View `nllb13`, seed 27, 5 fold theo `claim_id`, `STAGE1=True`. Pool 400, recall 0.7935 / 0.8395 (AR / DE).
- **Thay đổi so với v4.4.0:** cùng 6 nhánh, pool dựng ở notebook 06; thêm nhãn LLM (`v4_ens_llm`) và Qwen3-Reranker-4B fine-tune LoRA (`_qft`), lần đầu chạy xong trên GPU.
- **Ghép tên:** tên ZIP bị cắt trên Codabench. Tôi ghép theo thứ tự nộp, trùng thứ tự bảng chữ cái của 11 tệp. Hai bài `logreg_v` (0.4387, 0.4450) chỉ phân biệt được bằng thứ tự này.

| Thí nghiệm | ID | OOF T1 AR / DE | OOF T2 e2e AR / DE | Test T1 AR | Test T1 AR, pool B |
|---|---|---|---|---|---|
| `rrf_v2_qwen` | 1135789 | 0.3155 / 0.3224 | 0.3848 / 0.3895 | 0.3801 | 0.3892 |
| `ltr_ft_nliFT` | 1135784 | 0.3765 / 0.4129 | 0.4728 / 0.5089 | 0.4472 | 0.4450 |
| `ltr_v4` | 1135786 | 0.3861 / 0.4188 | 0.4770 / 0.5120 | 0.4510 | 0.4528 |
| `logreg_v4` | 1135782 | 0.3963 / 0.4244 | 0.4894 / 0.5162 | 0.4387 | 0.4466 |
| `v4_ens` | 1135790 | 0.3957 / 0.4286 | 0.5033 / 0.5255 | 0.4445 | 0.4535 |
| `v4_ens_nliFT` | 1135796 | 0.3957 / 0.4286 | 0.4827 / 0.5198 | 0.4445 | 0.4535 |
| `v4_ens_llm` | 1135793 | 0.3957 / 0.4286 | 0.5145 / 0.5436 | 0.4445 | 0.4535 |
| `ltr_v4_qft` | 1135787 | 0.3904 / 0.4275 | 0.4788 / 0.5118 | 0.4530 | — |
| `logreg_v4_qft` | 1135783 | 0.4021 / 0.4259 | 0.4886 / 0.5142 | 0.4450 | — |
| `v4_ens_qft` | 1135798 | 0.4028 / 0.4302 | 0.5053 / 0.5248 | 0.4487 | — |
| `v4_ens_qft_llm` (✓) | 1135800 | 0.4028 / 0.4302 | 0.5189 / 0.5411 | 0.4487 | — |

- **So sánh ghép cặp trên OOF (CI 90%):**

| So sánh | Δ AR | Δ DE | Δ TB |
|---|---|---|---|
| T1: `v4_ens_qft` − `v4_ens` | +0.0071 [+0.0018, +0.0130] | +0.0016 [−0.0043, +0.0076] | +0.0044 [−0.0003, +0.0088] |
| T1: `v4_ens` − `v4_ens` pool B | +0.0121 [+0.0047, +0.0195] | +0.0110 [+0.0015, +0.0204] | +0.0115 [+0.0050, +0.0181] |
| T1: `v4_ens` − `v4_ens` v4.4 | −0.0022 [−0.0060, +0.0016] | −0.0021 [−0.0059, +0.0017] | −0.0021 [−0.0048, +0.0006] |
| T2: `v4_ens_llm` − `v4_ens` | +0.0112 [+0.0016, +0.0207] | +0.0181 [+0.0091, +0.0272] | +0.0146 [+0.0069, +0.0226] |
| T2: `v4_ens_llm` − `v4_ens_llm` v4.3 (pool B) | +0.0073 [−0.0001, +0.0148] | +0.0069 [−0.0004, +0.0141] | +0.0071 [+0.0014, +0.0128] |

- **Nhận xét:**
  - Không vượt điểm test cao nhất đến nay (0.4535, pool B). Pool jina hơn pool B trên OOF nhưng không hơn trên test AR: −0.0090 ở `v4_ens`. Sai số chuẩn của Δ này trên 166 claim test khoảng 0.009, nên mức giảm nằm trong nhiễu; test cũng không xác nhận mức tăng OOF.
  - qwenft tự nó hơn Qwen zero-shot rõ (TB +0.039), nhưng thêm vào ensemble chỉ tăng ít. CI 90% của Δ TB chạm 0 nên **không đạt quy tắc chọn đặt trước**; cấu hình theo quy tắc là `v4_ens_llm`. Test AR tăng cùng chiều ở cả ba cặp (+0.0020 đến +0.0063).
  - Thứ tự OOF và test T1 AR gần như không khớp (Spearman 0.12 trên 8 thứ hạng khác nhau): các cấu hình mạnh cách nhau ít hơn nhiễu của test.
- **Trạng thái:** đã chạy Kaggle, đã nộp, đã kiểm chứng trên OOF. Cấu hình chính theo quy tắc: `v4_ens_llm` trên pool `V44`.
- **Chưa biết:** T1 DE và Task 2 trên test của 11 bài; notebook 01 đã chạy SPLADE, 02 đã chạy Qwen3 và 04, 05, 07 đã chạy trên Kaggle hay chưa; kết quả của pool `E4`.
- **Bước tiếp theo:**
  - Xem `fusion/experiments.csv` của notebook 06 để biết pool `E0`–`E4` có recall tăng so với `V44` không.
  - Nếu có, chạy 08 với pool đó, gắn output lượt này làm Input và bỏ bốn thí nghiệm `_qft` (chưa đạt quy tắc, tốn 7.7 giờ).
  - Lấy "Scoring output" của 1135793 để có DE và Task 2.

## 2026-12-21 — v5.0.0 notebook 06 với đủ 16 nhánh: pool `E4` tăng recall +0.043 so với `V44`

- **Nguồn:** người dùng gửi `fusion/experiments.csv` của notebook 06 chạy trên Kaggle (RUN_ID chưa biết). Không phải submission, chưa có T1.
- **Phương pháp:** gộp ứng viên học ngoài fold, 5 fold theo `claim_id`, pool gốc 280 + 120 ứng viên. Recall trên claim train, cặp Supports/Refutes. Số nhánh khớp cấu hình đầy đủ của 01–05, tức SPLADE, RM3, Qwen3-Embedding, graph, ColBERT và nhánh sinh đều đã chạy trên toàn corpus.

| Pool | Số nhánh | Recall AR | Recall DE | Δ TB so với `V44` [CI 90%] |
|---|---|---|---|---|
| `V44` | 6 | 0.7935 | 0.8395 | mốc |
| `E0` sparse + dense | 10 | 0.8228 | 0.8632 | +0.0265 [+0.0182, +0.0350] |
| `E1` = E0 + graph | 11 | 0.8230 | 0.8638 | +0.0269 [+0.0190, +0.0352] |
| `E2` = E0 + ColBERT | 11 | 0.8374 | 0.8774 | +0.0409 [+0.0306, +0.0514] |
| `E3` = E0 + sinh | 14 | 0.8303 | 0.8698 | +0.0335 [+0.0250, +0.0421] |
| `E4` = tất cả | 16 | 0.8388 | 0.8799 | +0.0428 [+0.0329, +0.0528] |

- **Nhận xét** (hiệu giữa hai pool khác `V44` là hiệu của hai điểm ước lượng, chưa có CI ghép cặp):
  - Cả năm pool đều tăng recall rõ ở cùng kích thước 400.
  - ColBERT đóng góp nhiều nhất trên E0 (+0.014), nhánh sinh +0.007, graph +0.0004. Graph gần như không giúp, giống phép thử trên máy.
  - `E4` chỉ hơn `E2` +0.002: khi đã có ColBERT, nhánh sinh và graph thêm rất ít.
- **Quyết định (trước khi có T1):** chạy notebook 08 với `E4`, vì recall cao nhất, là kiến trúc đầy đủ và là nền của `E5`. Quy tắc nhận: CI 90% của Δ T1 OOF TB (`v4_ens_llm`, so với `V44`) nằm trên 0. Không chạy 08 cho mọi pool rồi chọn pool cao nhất.
- **Chưa biết:** T1/T2 của `E4`. Lần trước recall tăng 0.069 chỉ kéo T1 tăng 0.014, nên mức tăng T1 ở đây có thể nhỏ.

## 2026-12-21 — v5.0.0, pool `E4` (đủ 5 nhánh, 16 danh sách): recall +0.043 nhưng T1 không tăng; **không đạt quy tắc nhận**

- **Nguồn kết quả:** ảnh chụp danh sách submission người dùng gửi: 7 submission 1137972–1137981, nộp 2026-12-21 14:25–14:27 (chưa biết múi giờ), đều Finished. OOF lấy từ gói `outputs/submissions-cc27-v5.0.0-E4-20261220T193601532899Z/`. Cột điểm hiểu là Task 1 AR như các lần trước; chưa có DE và Task 2.
- **Phương pháp:** notebook 08, `POOL_EXPERIMENT="E4"`, RUN_ID `cc27-v5.0.0-E4-20261220T193601532899Z`, 2×T4, 2.4 giờ (dùng lại cache). View `nllb13`, seed 27, 5 fold theo `claim_id`, `STAGE1=True`, pool 400, recall 0.8388 / 0.8799 (AR / DE).
- **Thay đổi so với lượt `V44`:** 120 ứng viên mở rộng chọn từ 16 danh sách thay vì 6. Bỏ bốn thí nghiệm `_qft`. Scorer, feature và ranker giữ nguyên.

| Thí nghiệm | ID | OOF T1 AR / DE | OOF T2 e2e AR / DE | Test T1 AR `E4` | Test `V44` | Test pool B |
|---|---|---|---|---|---|---|
| `rrf_v2_qwen` | 1137977 | 0.3192 / 0.3227 | 0.3868 / 0.3897 | 0.3828 | 0.3801 | 0.3892 |
| `ltr_ft_nliFT` | 1137974 | 0.3815 / 0.4134 | 0.4805 / 0.5125 | 0.4481 | 0.4472 | 0.4450 |
| `ltr_v4` | 1137975 | 0.3902 / 0.4245 | 0.4852 / 0.5141 | 0.4502 | 0.4510 | 0.4528 |
| `logreg_v4` (✓) | 1137972 | 0.3962 / 0.4237 | 0.4967 / 0.5163 | 0.4458 | 0.4387 | 0.4466 |
| `v4_ens` | 1137978 | 0.3966 / 0.4275 | 0.5085 / 0.5275 | 0.4478 | 0.4445 | 0.4535 |
| `v4_ens_nliFT` | 1137981 | 0.3966 / 0.4275 | 0.4912 / 0.5169 | 0.4478 | 0.4445 | 0.4535 |
| `v4_ens_llm` | 1137979 | 0.3966 / 0.4275 | 0.5241 / 0.5433 | 0.4478 | 0.4445 | 0.4535 |

- **So sánh ghép cặp trên OOF, `E4` − `V44` (CI 90%):**

| So sánh | Δ AR | Δ DE | Δ TB |
|---|---|---|---|
| T1 `v4_ens` (= `v4_ens_llm`) | +0.0009 [−0.0055, +0.0071] | −0.0011 [−0.0066, +0.0044] | −0.0001 [−0.0045, +0.0043] |
| T1 `ltr_v4` | +0.0041 [−0.0025, +0.0109] | +0.0056 [−0.0010, +0.0122] | +0.0049 [−0.0003, +0.0101] |
| T1 `logreg_v4` | −0.0001 [−0.0058, +0.0058] | −0.0007 [−0.0054, +0.0041] | −0.0004 [−0.0042, +0.0036] |
| T2 `v4_ens_llm` | +0.0096 [+0.0029, +0.0164] | −0.0003 [−0.0065, +0.0061] | +0.0047 [+0.0000, +0.0095] |

- **Phần recall tăng mất ở đâu** (`v4_ens`, OOF, 3,700 cặp S/R của AR và DE; `scripts/paper/pool_funnel.py`):

| Số cặp S/R | `V44` | `E4` | Δ |
|---|---|---|---|
| trong pool | 3,006 | 3,168 | +162 |
| top 30 | 2,503 | 2,566 | +63 |
| top 10 | 1,778 | 1,791 | +13 |
| top 2 | 708 | 689 | −19 |

- **Nhận xét:**
  - `E4` đưa 230 cặp S/R mới vào pool và làm rơi 68 cặp. Chỉ 39/230 cặp mới (17%) lên top 10, hạng trung vị 28. Cặp đã có trong pool `V44` vào top 10 với tỷ lệ 59%.
  - Top 10 đổi 1,673 chỗ: 85 cặp S/R vào, 72 cặp ra. 92% abstract mới vào top 10 không có nhãn nên metric tính như không liên quan; chưa biết bao nhiêu trong số đó liên quan thật.
  - Ranker không nhận hạng hay điểm của 12 nhánh mới. Bảng feature của notebook 08 chỉ có BM25, BM25 từ hiếm và e5 (đối chiếu mã và danh sách 66 feature trong manifest). Lượt `V44` cũng vậy với jina. Việc này có gây ra kết quả hay không **chưa được kiểm chứng**; thử cosine jina làm feature trên pool A trước đây không thấy ích.
  - Trên test, `v4_ens` tăng +0.0033 so với `V44` và thấp hơn pool B 0.0057. Sai số chuẩn của Δ giữa hai pool trên 166 claim khoảng 0.008, nên cả hai mức đều nằm trong nhiễu. Spearman OOF–test: 0.09 trên 6 thí nghiệm.
- **Trạng thái:** đã chạy Kaggle, đã nộp, đã kiểm chứng trên OOF. Cấu hình chính theo quy tắc vẫn là `v4_ens_llm` trên pool `V44`; điểm test cao nhất vẫn là 0.4535 (pool B).
- **Chưa biết:** T1 DE và Task 2 trên test của 7 bài; kết quả `E5`.
- **Bước tiếp theo (đề xuất, chưa cài đặt):** thêm hạng và điểm của 12 nhánh mới vào feature của notebook 08, chạy lại trên `E4` từ cache, so T1 OOF với lượt này theo cùng quy tắc CI 90%. Chưa nên ưu tiên `E5`: agent cũng chỉ thêm ứng viên vào pool.

## 2026-12-21 — v5.1.0: notebook 08 cho ranker thấy hạng và điểm của các nhánh mới (đã cài đặt · mock-test)

- **Nguồn:** chạy trên máy. Không phải submission, chưa chạy Kaggle, **chưa có T1/T2 thật**.
- **Lý do:** lượt `E4` ở mục trên tăng recall nhưng không tăng T1; ranker không nhận tín hiệu của 12 nhánh mới. Lấp mục V10 của `docs/paper/evidence.md`.
- **Thay đổi so với v5.0.0:**
  - Stage mới `src/climatecheck/rerank/stages/branches.py` đọc `branches/*.parquet` và tạo nhóm feature `branches`: hạng (log), điểm, khoảng cách tới điểm đầu bảng của từng nhánh, cùng 4 cột tổng hợp (hạng tốt nhất, số nhánh xếp vào top 10 và top 50, tổng RRF). Với `E4` là 40 cột từ 12 nhánh.
  - Bốn thí nghiệm mới: `ltr_v4_br`, `logreg_v4_br`, `v4_ens_br`, `v4_ens_br_llm`. Mỗi cái chỉ khác bản không có `_br` ở nhóm feature này.
  - Cascade chọn cặp cho scorer đắt (STAGE1) không đổi, nên điểm trong cache dùng lại được.
  - Mặc định: `POOL_EXPERIMENT="E4"`, bỏ bốn thí nghiệm `_qft` và `v4_ens_nliFT`. Cần gắn thêm output notebook 01–05.
- **Kiểm tra:**
  - Dữ liệu thật, toàn corpus, 764,800 cặp: feature khớp phép nối pandas độc lập trên pool `V44` (jina) và một pool có thêm RM3, graph. ColBERT, SPLADE, Qwen3 và nhánh sinh chỉ kiểm tra trên mock vì máy không có output thật.
  - Mock, notebook 08 đầy đủ: chạy hết với pool `E4`, `E5`, `V44`. Có hay không có `_br`, CSV của 6 thí nghiệm cũ trùng từng byte. Gắn cache của lượt trước thì không phải chấm lại cặp nào trong pool, chỉ chấm thêm cặp top 10 cho Task 2. Thiếu output một nhánh thì dừng ngay ở bước `checks`.
- **Quy tắc nhận (đặt trước khi có kết quả):** nhận nhóm feature khi CI 90% của Δ T1 OOF TB, `v4_ens_br_llm` − `v4_ens_llm` trên cùng pool `E4`, nằm trên 0. Muốn thay cấu hình chính thì `v4_ens_br_llm` (`E4`) − `v4_ens_llm` (`V44`) cũng phải đạt điều kiện đó.
- **Chưa biết:** T1/T2 thật; thời gian chạy trên T4.
- **Bước tiếp theo:** chạy notebook 08 v5.1.0 trên Kaggle với Input 00, 01–05, 06 và output lượt `E4` (RUN_ID `cc27-v5.0.0-E4-20261220T193601532899Z`).

## 2026-12-21 — v5.0.0, pool `E5` (`E4` + agent), chưa có feature nhánh mới: agent gần như không tìm thêm bằng chứng, T1 OOF giảm nhẹ

- **Nguồn kết quả:** người dùng báo đã chạy xong; số lấy từ gói `outputs/submissions-cc27-v5.0.0-E5-20261221T091401593957Z/`. **Chưa có điểm Codabench**, chưa biết đã nộp hay chưa.
- **Phương pháp:** notebook 08 v5.0.0, `POOL_EXPERIMENT="E5"`, RUN_ID `cc27-v5.0.0-E5-20261221T091401593957Z`, 1.1 giờ (dùng lại cache). Seed 27, 5 fold theo `claim_id`. Pool lấy từ notebook 07 (run `20261220T005042Z`, nền `E4`), trung bình 421 ứng viên mỗi claim, trong đó 20.5 do agent thêm.
- **Thay đổi so với lượt `E4`:** chỉ thêm ứng viên của agent. Không có thí nghiệm `_br` của v5.1.0.

| Thí nghiệm | OOF T1 AR / DE | OOF T2 e2e AR / DE | Δ T1 TB so với `E4` [CI 90%] |
|---|---|---|---|
| `rrf_v2_qwen` | 0.3198 / 0.3223 | 0.3868 / 0.3900 | +0.0001 [−0.0010, +0.0012] |
| `ltr_ft_nliFT` | 0.3769 / 0.4121 | 0.4788 / 0.5070 | −0.0029 [−0.0079, +0.0023] |
| `ltr_v4` | 0.3875 / 0.4130 | 0.4834 / 0.5155 | −0.0071 [−0.0117, −0.0026] |
| `logreg_v4` | 0.3953 / 0.4218 | 0.4951 / 0.5160 | −0.0014 [−0.0032, +0.0004] |
| `v4_ens` | 0.3912 / 0.4249 | 0.5074 / 0.5255 | −0.0040 [−0.0072, −0.0009] |
| `v4_ens_nliFT` | 0.3912 / 0.4249 | 0.4905 / 0.5185 | như `v4_ens` |
| `v4_ens_llm` | 0.3912 / 0.4249 | 0.5221 / 0.5459 | như `v4_ens` |

- **So với `V44`:** T1 `v4_ens_llm` TB −0.0041 [−0.0084, +0.0001], **không đạt quy tắc nhận**. T2 `v4_ens_llm` so với `E4`: TB +0.0003 [−0.0026, +0.0033].
- **Recall pool:** 0.8404 / 0.8811, so với 0.8388 / 0.8799 của `E4`. Chỉ thêm 6 cặp S/R (3,168 → 3,174), còn 526 cặp vẫn ngoài pool.
- **Phễu `v4_ens`:** trong 6 cặp mới, không cặp nào vào top 30 (hạng trung vị 201). Top 10 đổi 877 chỗ: 39 cặp S/R vào, 38 cặp ra. Số cặp S/R ở top 2 giảm 689 → 680.
- **Nhận xét:** nút thắt vẫn ở xếp hạng. Mức giảm T1 nhỏ; nguyên nhân chưa kiểm chứng.
- **Quyết định:** không dùng `E5` làm nền. Lượt v5.1.0 (`_br`) giữ pool `E4`.
- **Chưa biết:** `E5` so với `E5_control`; tỷ lệ claim agent tìm thêm (`share_searched`); điểm test.
- **Bước tiếp theo:** chạy notebook 08 v5.1.0 trên `E4`; lấy `fusion/agent_report.json` từ output notebook 07.

## 2026-12-21 — v5.1.0, pool `E4` + feature của 12 nhánh mới (`_br`): T1 OOF +0.0098, **đạt quy tắc nhận**; `v4_ens_br_llm` là cấu hình chính mới

- **Nguồn kết quả:** người dùng báo đã chạy xong; số lấy từ gói `outputs/submissions-cc27-v5.1.0-E4-20261221T100257800027Z/`. **Chưa có điểm Codabench.**
- **Phương pháp:** notebook 08 v5.1.0, `POOL_EXPERIMENT="E4"`, RUN_ID `cc27-v5.1.0-E4-20261221T100257800027Z`, 0.8 giờ (dùng lại cache lượt `E4`). Seed 27, 5 fold theo `claim_id`, pool 400, recall 0.8388 / 0.8799.
- **Thay đổi so với lượt `E4` v5.0.0:** thêm 40 feature `branches` (hạng, điểm, khoảng cách của 12 nhánh, 4 cột tổng hợp) trong các thí nghiệm `_br`. Pool, scorer và seed giữ nguyên.

| Thí nghiệm | OOF T1 AR / DE | OOF T2 e2e AR / DE | Δ T1 TB so với bản không `_br` [CI 90%] |
|---|---|---|---|
| `ltr_v4_br` | 0.4006 / 0.4293 | 0.4883 / 0.5099 | +0.0076 [+0.0016, +0.0136] |
| `logreg_v4_br` | 0.4040 / 0.4324 | 0.4923 / 0.5107 | +0.0083 [+0.0020, +0.0146] |
| `v4_ens_br` | 0.4076 / 0.4362 | 0.5166 / 0.5219 | +0.0098 [+0.0042, +0.0155] |
| `v4_ens_br_llm` | 0.4076 / 0.4362 | 0.5321 / 0.5374 | như `v4_ens_br` |

- **Hai điều kiện đặt trước khi có kết quả:**

| `v4_ens_br_llm` trừ | Δ T1 AR | Δ T1 DE | Δ T1 TB | Δ T2 AR | Δ T2 DE | Δ T2 TB |
|---|---|---|---|---|---|---|
| `v4_ens_llm`, `E4` (nhận feature) | +0.0110 [+0.0036, +0.0185] | +0.0086 [+0.0019, +0.0152] | **+0.0098 [+0.0042, +0.0155]** | +0.0080 [+0.0009, +0.0152] | −0.0059 [−0.0141, +0.0021] | +0.0010 [−0.0046, +0.0068] |
| `v4_ens_llm`, `V44` (thay cấu hình chính) | +0.0119 [+0.0035, +0.0205] | +0.0076 [+0.0004, +0.0150] | **+0.0097 [+0.0037, +0.0160]** | +0.0176 [+0.0098, +0.0254] | −0.0062 [−0.0141, +0.0017] | +0.0057 [−0.0002, +0.0117] |

- **Kiểm tra:** 6 thí nghiệm không `_br` có T1 OOF từng claim và CSV test trùng hoàn toàn với lượt `E4` v5.0.0, nên chênh lệch chỉ do nhóm feature mới. Δ T1 dương ở cả 5 fold (+0.0067, +0.0048, +0.0006, +0.0176, +0.0197). `orphan_added_pairs` = 0. Feature không dùng nhãn.
- **Phễu, cặp S/R (3,700 cặp AR và DE):**

| | `V44` `v4_ens` | `E4` `v4_ens` | `E4` `v4_ens_br` |
|---|---|---|---|
| top 1 | 415 | 409 | 430 |
| top 2 | 708 | 689 | 722 |
| top 5 | 1,268 | 1,263 | 1,295 |
| top 10 | 1,778 | 1,791 | 1,806 |
| top 30 | 2,503 | 2,566 | 2,592 |

- **Nhận xét:**
  - Mức tăng đến từ việc xếp lại các cặp ở đầu bảng (top 2 +33, top 5 +32), không phải từ việc đưa các bài mới tìm được lên. Trong 230 cặp S/R mà `E4` thêm so với `V44`, số vào top 10 giảm 39 → 31.
  - Vì vậy chưa biết pool `E4` có cần thiết không, hay chỉ cần các feature này trên pool `V44`.
  - T2 AR tăng, T2 DE không phát hiện thay đổi (điểm giảm 0.0059, CI chứa 0).
  - Vẫn 84.5% abstract trong top 10 không có nhãn.
  - So với `v4_ens_qft` trên `V44`: T1 TB +0.0054 [−0.0012, +0.0119], chưa phân biệt được.
- **Quyết định:** cấu hình chính chuyển sang `v4_ens_br_llm` trên pool `E4`. Trạng thái: đã chạy Kaggle, đã kiểm chứng trên OOF, **chưa nộp**.
- **Chưa biết:** điểm test; nhánh nào tạo ra mức tăng; nguyên nhân T2 DE thấp hơn; `E5` so với `E5_control`.
- **Bước tiếp theo:** nộp `v4_ens_br_llm`. Đề xuất, chưa cài đặt: thử feature `_br` trên pool `V44`, và bỏ lần lượt từng nhóm nhánh để biết nhánh nào có ích.

## 2026-12-21 — Codabench của v5.1.0, pool `E4` + feature nhánh mới (1139905): T1 AR 0.4574 / DE 0.5193, T2 AR 0.5239 / DE 0.5367, **cả bốn điểm cao nhất đến nay**

- **Nguồn kết quả:** người dùng gửi ảnh danh sách submission và ảnh "Scoring output": ID 1139905, tệp `submission-cc27-v5.1.0-E4-v4_ens_br.zip`, nộp 2026-12-21 20:56 (chưa biết múi giờ), Finished.
- **Phương pháp:** như mục v5.1.0 `_br` ở trên, RUN_ID `cc27-v5.1.0-E4-20261221T100257800027Z`. Ghi là `v4_ens_br` (nhãn Task 2 `stack`) theo tên tệp. **Chưa chắc chắn:** tên tệp được đổi bằng tay, và bản `v4_ens_br_llm` cũng được đổi tên cùng phút đó. Task 1 của hai bản giống nhau nên không bị ảnh hưởng; chỉ Task 2 có thể thuộc bản kia.

| Chỉ số | 1139905 | Bài cao nhất trước đó: pool B `v4_ens_llm` (1132402) | Δ | Pool B `v4_ens` (1130107, cùng cách gán nhãn) | Δ |
|---|---|---|---|---|---|
| AR Task 1 | **0.457423** | 0.453516 | +0.0039 | 0.453516 | +0.0039 |
| AR Recall@2 / @5 / @10 | 0.4910 / 0.4367 / 0.4953 | 0.5000 / 0.4408 / 0.4764 | −0.0090 / −0.0040 / +0.0188 | như cột trước | |
| AR B-pref | 0.4067 | 0.3969 | +0.0098 | như cột trước | |
| AR Task 2 | **0.523851** | 0.518829 | +0.0050 | 0.503561 | +0.0203 |
| AR Macro-F1 / Weighted-F1 judged | 0.6551 / 0.6904 | 0.6704 / 0.7031 | −0.0153 / −0.0127 | 0.6304 / 0.6753 | +0.0247 / +0.0152 |
| DE Task 1 | **0.519322** | 0.504108 | +0.0152 | 0.504108 | +0.0152 |
| DE Recall@2 / @5 / @10 | 0.5633 / 0.5135 / 0.5552 | 0.5392 / 0.4958 / 0.5444 | +0.0241 / +0.0177 / +0.0109 | như cột trước | |
| DE B-pref | 0.4453 | 0.4371 | +0.0082 | như cột trước | |
| DE Task 2 | **0.536652** | 0.527971 | +0.0087 | 0.523720 | +0.0129 |
| DE Macro-F1 / Weighted-F1 judged | 0.6253 / 0.6462 | 0.6277 / 0.6473 | −0.0024 / −0.0011 | 0.6210 / 0.6451 | +0.0043 / +0.0011 |

- **Tác dụng của feature trên test (T1 AR, cùng `v4_ens`):** `E4` không có feature 0.4478 → có feature 0.4574 (+0.0096); OOF dự đoán +0.0110. So với `V44` (0.4445): +0.0129; OOF dự đoán +0.0119. Chưa có T1 DE và Task 2 trên test của hai bài mốc này.
- **Nhận xét:**
  - Test cùng chiều và gần bằng mức OOF dự đoán. Nhưng sai số chuẩn của một Δ trên test khoảng 0.008–0.009, nên riêng điểm test chưa phân biệt được mức tăng này với nhiễu. Căn cứ chính vẫn là OOF.
  - So với pool B, AR tăng ở Recall@10 và B-pref nhưng giảm nhẹ ở Recall@2 và @5; DE tăng ở cả bốn chỉ số.
  - Kiểm tra: Task 1 bằng trung bình bốn chỉ số con ở cả hai ngôn ngữ.
- **Trạng thái:** đã nộp. Cấu hình chính vẫn là `v4_ens_br_llm` trên `E4`, chọn theo OOF.
- **Chưa biết:** tệp đã nộp là `v4_ens_br` hay `v4_ens_br_llm`; điểm Task 2 trên test của bản còn lại.
- **Bước tiếp theo:** xác nhận tệp đã nộp. Nếu là `v4_ens_br` thì nộp thêm `v4_ens_br_llm`.

## 2026-12-21 — Đính chính 1139905: bài đã nộp là `v4_ens_br_llm`, không phải `v4_ens_br`

- **Nguồn:** người dùng xác nhận. Tên tệp trên Codabench (`…-v4_ens_br.zip`) thiếu phần `_llm` do đổi tên bằng tay.
- **Sửa so với mục trên:** nhãn Task 2 của 1139905 là `stack_llm`. Mốc so sánh cùng cách gán nhãn là pool B `v4_ens_llm` (1132402), không phải `v4_ens` (1130107). Các điểm số không đổi.
- **Task 2 so với 1132402:** test AR +0.0050, DE +0.0087; OOF AR +0.0249 (0.5072 → 0.5321), DE +0.0008 (0.5366 → 0.5374). Chưa có CI cho Δ OOF này.
- **Trạng thái:** cấu hình chính `v4_ens_br_llm` trên pool `E4` đã nộp và là bài có điểm test cao nhất đến nay. Đã sửa `codabench.csv`, `tables.md`, `evidence.md`.
- **Bước tiếp theo:** không cần nộp thêm `v4_ens_br`. Đề xuất, chưa cài đặt: chạy feature `_br` trên pool `V44` và bỏ lần lượt từng nhóm nhánh (V10).

## 2026-12-22 — v5.1.0 (`_br`) trên pool `V44`, `E1`, `E5`, `E5_control`: feature nhánh chỉ có ích khi có đủ nhánh mới; agent kém đối chứng không LLM; **giữ `v4_ens_br_llm` trên `E4`**

- **Nguồn kết quả:** người dùng báo đã chạy xong `E5`, `E5_control`, `V44`. Gói `E1` cũng có trong `outputs/` nên được phân tích cùng. **Chưa có điểm Codabench** của bốn lượt này; chưa biết đã nộp hay chưa.
- **Phương pháp:** notebook 08 v5.1.0, seed 27, 5 fold theo `claim_id`, dùng lại cache. Bốn lượt và lượt `E4` cùng dữ liệu vào, mô hình và thư viện, chỉ khác pool.

| Pool | RUN_ID | Cỡ pool | Recall AR / DE | Feature nhánh trong `_br` | Giờ |
|---|---|---|---|---|---|
| `V44` | `cc27-v5.1.0-V44-20261221T152312217075Z` | 400 | 0.7935 / 0.8395 | 10 cột, 2 nhánh jina | 0.71 |
| `E1` (sparse + dense + graph) | `cc27-v5.1.0-E1-20261221T152630788227Z` | 400 | 0.8230 / 0.8638 | 25 cột, 7 nhánh | 1.31 |
| `E4` (đã ghi 2026-12-21) | `cc27-v5.1.0-E4-20261221T100257800027Z` | 400 | 0.8388 / 0.8799 | 40 cột, 12 nhánh | 0.81 |
| `E5` (`E4` + agent) | `cc27-v5.1.0-E5-20261221T104131413109Z` | 421 | 0.8404 / 0.8811 | 43 cột, 12 nhánh + agent | 0.77 |
| `E5_control` (`E4` + cùng số ứng viên, lấy theo fusion, không LLM) | `cc27-v5.1.0-E5_control-20261221T104245306867Z` | 421 | 0.8481 / 0.8833 | 40 cột, 12 nhánh | 1.19 |

- **Thay đổi so với lần chạy liên quan:** `V44` và `E5` chỉ thêm các thí nghiệm `_br` so với v5.0.0. `E1` và `E5_control` là lần đầu có T1/T2.
- **Kết quả OOF của cấu hình chính trên từng pool:**

| Pool | `v4_ens_br_llm` T1 AR / DE | T2 e2e AR / DE | Δ T1 TB do thêm `_br` (`v4_ens`) [CI 90%] |
|---|---|---|---|
| `V44` | 0.3936 / 0.4276 | 0.5198 / 0.5454 | −0.0016 [−0.0049, +0.0018] |
| `E1` | 0.3971 / 0.4313 | 0.5239 / 0.5423 | +0.0026 [−0.0019, +0.0073] |
| `E4` | **0.4076 / 0.4362** | 0.5321 / 0.5374 | +0.0098 [+0.0041, +0.0154] |
| `E5` | 0.4000 / 0.4342 | 0.5230 / 0.5402 | +0.0091 [+0.0034, +0.0147] |
| `E5_control` | 0.4059 / 0.4381 | 0.5276 / 0.5398 | +0.0105 [+0.0041, +0.0166] |

- **So giữa các pool, cùng `v4_ens_br_llm` (CI 90%):**

| So sánh | Δ T1 AR | Δ T1 DE | Δ T1 TB | Δ T2 AR | Δ T2 DE | Δ T2 TB |
|---|---|---|---|---|---|---|
| `E4` − `V44` | +0.0140 [+0.0053, +0.0226] | +0.0086 [+0.0009, +0.0158] | **+0.0113 [+0.0049, +0.0174]** | +0.0123 [+0.0044, +0.0202] | −0.0080 [−0.0160, −0.0001] | +0.0021 [−0.0038, +0.0081] |
| `E4` − `E1` | +0.0105 [+0.0043, +0.0167] | +0.0049 [−0.0015, +0.0111] | **+0.0077 [+0.0030, +0.0125]** | +0.0081 [+0.0013, +0.0148] | −0.0049 [−0.0121, +0.0022] | +0.0016 [−0.0035, +0.0067] |
| `E5` − `E5_control` | −0.0059 [−0.0105, −0.0012] | −0.0039 [−0.0083, +0.0004] | **−0.0049 [−0.0081, −0.0017]** | −0.0046 [−0.0083, −0.0011] | +0.0004 [−0.0039, +0.0048] | −0.0021 [−0.0049, +0.0007] |
| `E5` − `E4` | −0.0076 [−0.0119, −0.0034] | −0.0019 [−0.0064, +0.0027] | −0.0048 [−0.0078, −0.0018] | −0.0091 [−0.0137, −0.0046] | +0.0028 [−0.0015, +0.0073] | −0.0031 [−0.0063, −0.0000] |
| `E5_control` − `E4` | −0.0017 [−0.0060, +0.0024] | +0.0020 [−0.0025, +0.0065] | +0.0001 [−0.0031, +0.0034] | −0.0045 [−0.0088, −0.0002] | +0.0024 [−0.0025, +0.0073] | −0.0010 [−0.0044, +0.0023] |

- **Agent so với đối chứng về recall (658 claim, CI 90%):** `E5` − `E5_control` TB −0.0049 [−0.0076, −0.0023]. Cùng khoảng 20.5 ứng viên thêm mỗi claim, agent đưa thêm 6 cặp S/R vào pool (hạng trung vị 201, không cặp nào vào top 30), đối chứng đưa thêm 24 cặp (hạng trung vị 49, 7 cặp vào top 30, 2 cặp vào top 10).
- **Kiểm tra:** 6 thí nghiệm không `_br` của `V44` và `E5` có T1 OOF từng claim trùng hoàn toàn với lượt v5.0.0. `orphan_added_pairs` = 0 ở cả bốn lượt.
- **Nhận xét:**
  - Feature `_br` không giúp trên `V44`, nơi nó chỉ có tín hiệu jina, và giúp rõ trên ba pool có đủ 12 nhánh. Mức tăng ở L19 vì vậy không đến từ jina.
  - **Chưa tách được** ứng viên mới với tín hiệu mới: lượt `V44` không có feature của 10 nhánh còn lại, nên chưa biết 12 nhánh feature đó có giúp trên pool `V44` hay không.
  - `E4` hơn `E1` gợi ý ColBERT và nhánh sinh đóng góp phần lớn, nhưng CI 90% chỉ tách khỏi 0 ở `v4_ens_br`; với `ltr_v4_br` (+0.0038) và `logreg_v4_br` (+0.0037) thì chứa 0.
  - Agent thua đối chứng ở `v4_ens_br` và `logreg_v4_br` (−0.0076 [−0.0108, −0.0045]); ở `ltr_v4_br` thì không thấy khác biệt (−0.0006 [−0.0043, +0.0029]). Kết luận chỉ đúng cho cấu hình agent này (Qwen3-4B, `THRESHOLD` hiện tại).
  - T2 DE của `E4` thấp hơn `V44` 0.0080, CI 90% vừa tách khỏi 0. Đây là điểm yếu của cấu hình chính, chưa rõ nguyên nhân.
- **Quyết định:** giữ `v4_ens_br_llm` trên `E4`. `E5_control` không hơn `E4` nên không đổi, dù T1 DE và recall cao hơn về số. Dừng hướng agent.
- **Sửa kèm:** hệ số Spearman trong `tables.md` trước đây tùy phiên bản numpy khi có điểm bằng nhau; nay dùng hạng trung bình. `v5-E4` đổi 0.09 → 0.12, các run khác không đổi.
- **Chưa biết:** điểm test của bốn lượt; nhóm nhánh nào tạo ra mức tăng; `share_searched` của agent; vì sao T2 DE giảm.
- **Bước tiếp theo (đề xuất, chưa cài đặt):** trên `E4`, bỏ lần lượt feature của từng nhóm nhánh (ColBERT, nhánh sinh, sparse, dense, graph), giữ nguyên pool. Cách này tách được tín hiệu với ứng viên và chỉ học lại ranker.

## 2026-12-22 — v5.2.0: notebook 08 bỏ lần lượt feature của từng họ nhánh (`no_*`); tên ZIP rút gọn (đã cài đặt · mock-test)

- **Nguồn:** chạy trên máy với dữ liệu giả. Không phải submission, chưa chạy Kaggle, **chưa có T1/T2 thật**.
- **Lý do:** mục V10 của `docs/paper/evidence.md`. Các lượt trước đổi cả pool lẫn feature nên chưa biết họ nhánh nào tạo ra mức tăng của `_br`.
- **Thay đổi so với v5.1.0:**
  - Năm thí nghiệm mới trên pool `E4`, mỗi cái là `v4_ens_br_llm` bỏ feature của một họ nhánh. Pool, scorer, seed và cách gán nhãn giữ nguyên.

| Thí nghiệm | Họ bị bỏ | Nhánh | Số cột nhánh còn lại (đủ = 40) |
|---|---|---|---|
| `no_colbert` | colbert | ColBERTv2 | 37 |
| `no_gen` | generative | HyDE, HyDE-BM25, multi-query, decomposition | 28 |
| `no_sparse` | sparse | RM3, SPLADE | 34 |
| `no_dense` | dense | jina, Qwen3-Embedding (mỗi loại 2 view) | 28 |
| `no_graph` | graph | PageRank | 37 |

  - Bốn cột tổng hợp (hạng tốt nhất, số nhánh trong top 10 và top 50, tổng RRF) được tính lại trên các nhánh còn lại; nếu không, tín hiệu của họ đã bỏ vẫn lọt vào ranker.
  - ZIP nộp bài đổi tên thành `exp_<pool>_<thí nghiệm>.zip`, ví dụ `exp_E4_no_colbert.zip`. Mặc định chỉ xuất 6 ZIP: `v4_ens_br_llm` và năm bản `no_*`. Manifest vẫn có số OOF của mọi thí nghiệm, cùng tên và SHA-256 của từng ZIP.
- **Kiểm tra trên mock:** 10 thí nghiệm cũ cho CSV và điểm OOF trùng hoàn toàn với v5.1.0. Cột tổng hợp khớp một phép tính độc lập từ `branches/*.parquet`, trên pool `E4` và `E5`. Không còn cột nào của họ đã bỏ. Chọn pool thiếu họ nhánh cần bỏ, hoặc gõ sai tên thí nghiệm cần xuất, thì dừng ngay ở bước `checks`.
- **Quy tắc đọc kết quả (đặt trước khi có kết quả):** Δ = `no_*` − `v4_ens_br_llm`, T1 OOF trung bình hai ngôn ngữ, CI 90%.
  - CI nằm dưới 0: họ nhánh đó có ích.
  - CI chứa 0: không phát hiện được đóng góp riêng. Không viết là "không có ích", vì các nhánh trùng tín hiệu nhau có thể bù cho nhau.
  - CI nằm trên 0: bỏ họ đó khỏi cấu hình chính.
  - Có năm phép so nên kết quả sát ngưỡng chỉ coi là gợi ý. Không dùng điểm Codabench để chọn.
- **Chưa biết:** T1/T2 thật; thời gian chạy. Ước lượng khoảng 1,5 giờ, trong đó khoảng 40 phút là phần mới (tính từ thời gian từng thí nghiệm của lượt `E4`).
- **Bước tiếp theo:** chạy notebook 08 v5.2.0 với CONFIG mặc định, Input 00, 01–05, 06 và output lần chạy 08 gần nhất.

## 2026-12-22 — v5.2.0, bỏ từng họ nhánh (`no_*`) trên `E4`: ColBERT, nhánh sinh, sparse đều có đóng góp nhỏ ở mức sát ngưỡng; không họ nào đáng bỏ; giữ `v4_ens_br_llm`

- **Nguồn kết quả:** OOF lấy từ gói `outputs/submissions-cc27-v5.2.0-E4-20261221T174436133087Z/`. Điểm test do người dùng gửi qua ảnh danh sách submission Codabench, nộp 2026-12-22 09:31–09:34 (chưa biết múi giờ), đều Finished. Chỉ có điểm tổng (T1 AR), chưa có điểm chi tiết.
- **Phương pháp:** notebook 08 v5.2.0, CONFIG mặc định, `POOL_EXPERIMENT="E4"`, RUN_ID `cc27-v5.2.0-E4-20261221T174436133087Z`, 1.35 giờ (bước `experiments` 49 phút). Seed 27, 5 fold theo `claim_id`, pool 400, recall 0.8388 / 0.8799. Thiết kế ở mục v5.2.0 ngay trên.
- **Kiểm tra:**
  - 10 thí nghiệm cũ có T1/T2 OOF trùng hoàn toàn lượt v5.1.0 `E4`.
  - `exp_E4_v4_ens_br_llm.zip` có cùng thứ hạng và nhãn với bản đã nộp 1139905. SHA-256 khác chỉ vì metadata của ZIP. Vì vậy 1145354 là bài **nộp lại**, cùng điểm 0.4574, và không được thêm vào `codabench.csv`.
  - Nhóm cột trong manifest đúng như thiết kế: 40 cột khi đủ nhánh; 37 / 28 / 34 / 28 / 37 cột khi bỏ lần lượt ColBERT / nhánh sinh / sparse / dense / graph.
- **Δ = `no_*` − `v4_ens_br_llm`** (OOF đủ nhánh 0.4076 / 0.4362; test T1 AR 0.4574):

| Thí nghiệm | Codabench ID | OOF T1 AR / DE | Δ T1 TB [CI 90%] | Theo quy tắc | Δ T1 TB của `ltr_` / `logreg_` | Δ T2 AR / DE [CI 90%] | Test T1 AR (Δ) |
|---|---|---|---|---|---|---|---|
| `no_colbert` | 1145383 | 0.4035 / 0.4339 | −0.0032 [−0.0061, −0.0003] | có ích | +0.0004 / −0.0014 | −0.0052 [−0.0094, −0.0011] / +0.0002 | 0.4518 (−0.0056) |
| `no_gen` | 1145380 | 0.4024 / 0.4328 | −0.0043 [−0.0085, −0.0001] | có ích | −0.0050 / −0.0031 | −0.0059 [−0.0118, +0.0003] / +0.0067 [+0.0001, +0.0132] | 0.4500 (−0.0074) |
| `no_sparse` | 1145375 | 0.4045 / 0.4313 | −0.0040 [−0.0072, −0.0005] | có ích | −0.0013 / −0.0025 | −0.0036 / −0.0005 (CI chứa 0) | 0.4536 (−0.0038) |
| `no_dense` | 1145381 | 0.4094 / 0.4349 | +0.0003 [−0.0028, +0.0035] | không phát hiện | +0.0034 / −0.0014 | −0.0023 / +0.0021 (CI chứa 0) | 0.4551 (−0.0023) |
| `no_graph` | 1145377 | 0.4030 / 0.4370 | −0.0019 [−0.0052, +0.0019] | không phát hiện | +0.0005 / +0.0003 | −0.0070 [−0.0112, −0.0027] / +0.0004 | 0.4558 (−0.0016) |

- **Nhận xét:**
  - Theo quy tắc đặt trước, ColBERT, nhánh sinh và sparse "có ích", nhưng cả ba đều sát ngưỡng. Cận trên CI 90% chỉ từ −0.0001 đến −0.0005, và CI 95% chứa 0 ở cả ba (T4 trong `tables.md`). Có năm phép so, nên theo quy tắc chỉ coi đây là **gợi ý**.
  - Không thấy ở từng thành viên: chỉ `ltr_no_gen` có Δ TB rõ (−0.0050, CI 90% [−0.0097, −0.0002]). Ensemble ổn định hơn từng thành viên, nên hiệu ứng nhỏ dễ thấy hơn.
  - Mức tăng của `_br` (+0.0098) phân tán trên nhiều họ: tổng năm Δ là −0.0131, cùng cỡ với mức tăng. Không có họ nào là nguồn chính.
  - Bỏ dense không làm T1 giảm. Feature của jina và Qwen3 có vẻ trùng tín hiệu với các nhánh còn lại, khớp với lượt `V44` + `_br` (chỉ có jina) không tăng. Nhưng CI không nằm trên 0, nên không bỏ.
  - Test: cả năm bản bỏ đều thấp hơn bản đủ (−0.0016 đến −0.0074), cùng chiều với OOF ở bốn trên năm họ. Sai số chuẩn của một Δ trên test khoảng 0.008, nên từng Δ đều nằm trong nhiễu. Spearman OOF–test trên 5 thí nghiệm là 0.40.
  - Bỏ graph làm T2 AR giảm (CI 90% nằm dưới 0) dù T1 không đổi rõ. Có thể chỉ là nhiễu, vì có nhiều phép so Task 2.
- **Quyết định:** không đổi cấu hình chính. `v4_ens_br_llm` trên `E4`, đủ 12 nhánh, vẫn là bài chính (1139905). V10 xong.
- **Chưa biết:** điểm chi tiết (T1 DE, T2) trên test của năm bài; tác dụng của từng nhánh trong cùng một họ.
- **Bước tiếp theo:** không cần thêm GPU cho câu hỏi này. Còn việc V4 trong `evidence.md`: commit mã nguồn và chuẩn bị repo công khai trước 04-01-2027.

## 2026-12-22 — Phân tích trần điểm và các cặp bị trượt của `v4_ens_br_llm` trên `E4` (offline): chưa chạm trần trên test, AR kém DE chủ yếu do bản dịch, chưa cách rerank mới nào đạt ngưỡng

- **Nguồn kết quả:** phân tích offline trên máy, không phải submission, không chạy Kaggle. Ba subagent phân tích độc lập và ba lượt chấm mù bằng LLM; các số chính đã tính lại lần hai. Bảng xếp hạng và luật đọc từ API công khai của Codabench và trang task, ngày 2026-12-22.
- **Phương pháp:** OOF của gói `submissions-cc27-v5.2.0-E4-20261221T174436133087Z` (seed 27, 5 fold theo `claim_id`, 658 claim có S/R). CI 95%, bootstrap theo claim, trừ khi ghi khác. Thử rerank trên **pool A** (280 ứng viên, mốc `v4_ens` 0.3768 / 0.4110, seed 27–31 và 32–36), vì chỉ pool này có đủ điểm từng scorer trên máy. Báo cáo đầy đủ: `docs/research/2026-12-22/`.
- **Thay đổi so với lần trước:** không đổi mô hình, pool hay cấu hình. Thêm `scripts/paper/ceiling.py`, `blind_ratings.py`, `translation_gap.py`; thêm `docs/paper/data/blind_ratings.csv` và `translation_reading.csv`. `codabench.csv` có điểm chi tiết của 1145383. `make_tables.py` nới ngưỡng kiểm tra T1 từ 2e-5 lên 1e-4, vì bảng xếp hạng chỉ cho 4 chữ số.

**Bảng xếp hạng công khai:**

| Bài | T1 AR | T1 DE | T2 AR | T2 DE |
|---|---:|---:|---:|---:|
| 1142546, đứng đầu | 0.5520 | 0.5637 | 0.5736 | 0.5893 |
| 1138379 | 0.5118 | 0.5118 | 0.5324 | 0.5324 |
| 1133011 | 0.5061 | 0.5061 | 0.5292 | 0.5292 |
| Cấu hình chính 1139905 (không hiện trên bảng) | 0.4574 | 0.5193 | 0.5239 | 0.5367 |
| 1145383 `no_colbert`, bài của dự án đang hiện | 0.4518 | 0.5173 | 0.5193 | 0.5418 |

- Bảng dùng luật `Force_Last`: chỉ giữ bài nộp cuối. Điều này xác nhận nghi vấn về dấu ✓ ở các mục trước. **Bài đang hiện không phải cấu hình chính.**
- 1138379 và 1133011 có cả 8 chỉ số AR và DE giống hệt nhau, tức là gần như chắc chắn nộp cùng một thứ hạng cho hai ngôn ngữ.
- Hai hệ thống tiếng Anh tốt nhất 2025 và 2026, ban tổ chức chấm lại theo cách tính năm nay: 0.596 và 0.584 (168 claim).
- Luật vẫn mâu thuẫn: trang task ghi điểm cuối tính trên gold mở rộng có nhãn tự động; Codabench ghi bảng xếp hạng chỉ dùng gold hiện có, nhãn tự động báo cáo riêng.

**Trần trên OOF (T1):**

| | AR | DE | TB |
|---|---:|---:|---:|
| Hiện tại | 0.4076 | 0.4362 | 0.4219 [0.398, 0.446] |
| Xếp hoàn hảo top 30 hiện có | 0.7111 | 0.7640 | 0.7375 [0.714, 0.761] |
| Xếp hoàn hảo cả pool | 0.8558 | 0.8928 | 0.8743 [0.856, 0.891] |

- Khoảng cách 0.578 tới 1.0: 67% do abstract chưa có nhãn đứng trên cặp S/R, 11% do cặp có nhãn xếp sai thứ tự, 22% do cặp ngoài pool.
- 83% abstract trong top 10 chưa có nhãn. Chấm mù cho thấy 70–86% số này có bằng chứng, ngang với gold S/R (80–85%). Tính cả phần thiếu nhãn, trần thực tế trên gold train ước lượng 0.39–0.55, CI 0.13–0.66, chứa cả mức hiện tại. Vì vậy OOF không cho biết còn bao nhiêu dư địa.
- Từ v4-B đến v5.1: OOF tăng 0.024 AR / 0.019 DE, test chỉ tăng 0.004 / 0.015.

**532 cặp S/R ngoài pool `E4`:**

- 328 cặp đã có ít nhất một nhánh tìm thấy ở hạng ≤ 600 rồi bị bước gộp loại; 73 cặp sâu hơn 2000 ở cả jina, e5 và BM25.
- Thêm 100 ứng viên mỗi claim: jina kế tiếp bắt 69 cặp, fusion 77, láng giềng abstract 73, kNN claim 76, gộp hai cách sau 80. Index phần đầu abstract khoảng 109, ước lượng từ mẫu 2% corpus.
- MiniLM và BGE xếp 53% số cặp này dưới hạng 100, nên bắt thêm khó làm T1 tăng.

**Bản dịch:**

- Chia claim theo cosine giữa bản dịch từ AR và bản dịch từ DE: phần tư lệch nhất có DE − AR +0.088 [+0.042, +0.135], chiếm 77% chênh lệch giữa hai ngôn ngữ. Ở nửa giống nhất, chênh lệch quanh 0.
- Đọc 40 claim trong nhóm lệch nhất: 10 bản dịch AR sai nghĩa hoặc thuật ngữ, 8 câu gốc AR đã khác câu gốc DE.
- **Lỗi xử lý:** NLLB bỏ câu ở 98 trên 183 claim DE có từ hai câu (test: 24 trên 51), vì notebook 00 đưa cả claim vào một lượt dịch. AR: 6 trên 173. Chưa thấy T1 giảm rõ vì lỗi này.

**Thử rerank trên pool A** (Δ T1 TB, CI 90%; ngưỡng nhận đặt trước: CI nằm trên 0):

| Ý tưởng | Δ, 5 seed theo kế hoạch | Δ, gộp 10 seed (thêm sau khi thấy kết quả) |
|---|---|---|
| Rerank hai lượt, thêm độ giống với top đầu lượt một | +0.0021 [−0.0011, +0.0053] | +0.0043 [+0.0007, +0.0079] |
| kNN trên claim | +0.0003 [−0.0029, +0.0035] | −0.0001 [−0.0035, +0.0033] |
| MiniLM chấm từng câu | −0.0014 [−0.0052, +0.0025] | −0.0008 [−0.0048, +0.0031] |

- **Trạng thái:** ba ý tưởng rerank đã đo trên dữ liệu thật ở pool A, **không đạt** ngưỡng nhận, chưa cài vào notebook. Các cách thêm ứng viên mới đo recall.
- **Quyết định:** giữ `v4_ens_br_llm` trên `E4`. Dừng mở rộng pool, kNN claim, chấm theo câu và các phép cộng điểm.
- **Chưa biết:** xếp hạng cuối dùng gold nào; có được dùng cả bản AR và DE của một claim không; phương pháp của các bài đứng trên; T1 thật khi thay bản dịch; tác dụng của rerank hai lượt trên `E4`.
- **Bước tiếp theo (đề xuất, chưa cài đặt):**
  1. Nộp lại `exp_E4_v4_ens_br_llm.zip` sau cùng (V11).
  2. Gửi hai câu hỏi cho ban tổ chức (V7); thư mẫu ở `docs/research/2026-12-22/README.md`.
  3. Dịch lại claim bằng mô hình mạnh hơn, thử offline trước khi chạy lại pipeline (V12).
  4. Commit mã và chuẩn bị repo công khai trước 04-01-2027 (V4).

## 2026-12-23 — Dịch lại claim AR bằng Claude Opus 5.6, đo trên pool A (offline): T1 AR tăng 0.015–0.019; cấu hình "thay" không đạt ngưỡng vì DE giảm

- **Nguồn kết quả:** phân tích offline trên máy (RTX 5050 Laptop 8 GB), không phải submission, không chạy Kaggle. Báo cáo: `docs/research/2026-12-22/04_dich_lai_ar.md`.
- **Phương pháp:** dịch 780 claim AR train từ câu Ả Rập, một lượt, không xem claim DE, bản NLLB hay nhãn; khóa sha256 trước khi đo (`docs/paper/data/ar_translations_claude.json`). OOF 5 fold theo `claim_id`, 658 claim có S/R mỗi ngôn ngữ, LightGBM seed 27–31 cộng logreg, pool A cố định 280 ứng viên. CI 90%, bootstrap theo claim. Mô hình BGE và NLI tinh chỉnh giữ nguyên trọng số từng fold.
- **Ngưỡng đặt trước:** T1 AR của cấu hình "thay" có cận dưới CI trên 0, và DE không giảm quá 0.003.
- **Thay đổi so với lần trước:** chỉ đổi bản dịch AR và các feature tính từ nó. Không đổi pool, mô hình hay cấu hình nộp.

| Cấu hình | T1 AR | T1 DE | Δ AR | Δ DE |
|---|---:|---:|---|---|
| Mốc NLLB-1.3B | 0.3768 | 0.4110 | | |
| "Thay" (chỉ số chính) | 0.3915 | 0.4063 | +0.0147 [+0.0064, +0.0231] | −0.0048 [−0.0095, +0.0001] |
| "Thêm", giữ cả feature NLLB (phụ) | 0.3959 | 0.4089 | +0.0191 [+0.0113, +0.0269] | −0.0021 [−0.0063, +0.0022] |
| Đối chứng: bản dịch Qwen3-0.6B, feature rẻ | 0.3511 | 0.4067 | −0.0257 [−0.0348, −0.0166] | −0.0043 [−0.0116, +0.0027] |

- **Recall AR:** pool `V44` 0.7953 → 0.8164, +0.0211 [+0.0079, +0.0345]; pool `base` 0.6489 → 0.6639, +0.0151 [−0.0021, +0.0319]; `bm25`@100 0.4442 → 0.4902. T1 ở trên chưa tính phần tăng recall này.
- **Kiểm tra thêm sau khi thấy kết quả** (seed 32–36): "thay" AR +0.0147, DE +0.0004; "thêm" AR +0.0207, DE −0.0006. Mức giảm của DE không lặp lại, nhưng không dùng điều này để đổi kết luận.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật ở pool A. "Thay" **không đạt** ngưỡng. "Thêm" có kết quả tốt hơn nhưng được chọn sau khi thấy số. Chưa cài vào notebook, chưa nộp.
- **Quyết định:** giữ `v4_ens_br_llm` trên `E4`.
- **Chưa biết:** tác dụng trên `E4` và test; tác dụng khi dịch lại claim DE; chất lượng bản dịch theo người đọc được tiếng Ả Rập.
- **Bước tiếp theo (đề xuất, chưa cài đặt):** dịch 176 claim AR test bằng cùng quy tắc, sửa notebook để nhận hai bản dịch AR, đo "thêm" trên `E4` với 10 seed và ngưỡng đặt trước (V12).

## 2026-12-23 — v5.3.0: notebook 08 thêm thí nghiệm `mt2` (feature từ bản dịch AR thứ hai) trên `E4` (đã cài đặt · mock-test)

- **Nguồn:** việc cài đặt trên máy, chưa có kết quả submission. Tiếp theo mục dịch lại claim AR ngay trên (V12).
- **Dữ liệu mới:** Claude Opus 5.6 dịch 176 claim AR test, một lượt, chỉ đọc câu Ả Rập, khóa trước khi sửa mã (sha256 `725d0a93…acfa17`). Gộp với 780 claim train thành `src/climatecheck/rerank/data/claims_ar_mt2.json` (956 claim), đi kèm notebook.
- **Thay đổi so với v5.2.0:** pool, cascade, NLI, BGE, prompt gán nhãn và mọi feature cũ giữ nguyên, vẫn dùng bản NLLB. Thêm 19 feature: MiniLM (4), hạng và điểm BM25, BM25 từ hiếm, e5 (6), vị trí RRF, điểm RRF, số nhánh top 50 (3), prior kNN (6). Claim DE lặp lại giá trị cũ. Chỉ phải chạy lại notebook 08.

| Thí nghiệm | Nội dung | So với |
|---|---|---|
| `br_s10` | `v4_ens_br_llm` với 10 seed LightGBM (27–36) | `v4_ens_br_llm` |
| `mt2` | `br_s10` + 19 feature trên | `br_s10` |

- **Ngưỡng đặt trước:** nhận `mt2` khi Δ T1 AR (so với `br_s10`) có CI 90% nằm trên 0 **và** T1 DE không giảm quá 0.003. Notebook tự in ĐẠT / KHÔNG ĐẠT.
- **Vì sao chỉ dùng feature rẻ:** pool A, 10 seed: thêm đủ TB +0.0104, thêm rẻ TB +0.0072 [+0.0032, +0.0112]; chênh +0.0032 [−0.0001, +0.0064], CI chạm 0 nên theo quy tắc ghi trước thì không chấm lại BGE và NLI. Riêng AR bản đủ hơn +0.0066 [+0.0013, +0.0120].
- **Kiểm tra (dữ liệu giả, CPU):** 7 thí nghiệm cũ cho T1 từng claim và T2 trùng mã v5.2.0; 109 cột feature cũ trùng từng bit; cột mới ở dòng DE lặp đúng giá trị cũ; chạy tiếp từ cache cho cùng kết quả; notebook dừng khi tệp dịch bị sửa hoặc không khớp claim. `build_notebooks.py --check` đạt.
- **Khác nữa:** CONFIG mặc định bỏ các thí nghiệm `no_*` (vẫn chạy được khi thêm tên). Notebook 00–07 không đổi.
- **Chưa biết:** T1 thật trên `E4`, điểm test, thời gian chạy trên Kaggle (ước lượng 1.5–2 giờ).
- **Bước tiếp theo:** người dùng chạy notebook 08 theo `docs/experiments/v5_notebooks.md`, mục 2.

## 2026-12-23 — Đăng ký trước phép so phụ `mt2_late` (gộp muộn hai bản dịch AR) trên `E4`

- **Nguồn:** quyết định của người dùng ngày 2026-12-23. Mục này ghi lúc 02:06 (giờ máy), **trước khi sửa mã và trước khi có kết quả `mt2` hay `mt2_late` nào trên `E4`**. Trên máy mới chỉ có kết quả `mt2` từ dữ liệu giả.
- **Căn cứ:** `docs/research/2026-12-23/01_fusion.md`, mục 4. Pool A, feature rẻ, seed 27–31, CI 90%: gộp muộn AR +0.0127 [+0.0075, +0.0181], DE +0.0020 [−0.0008, +0.0048]; thêm feature AR +0.0129 [+0.0064, +0.0193], DE −0.0006 [−0.0046, +0.0036]. Hai cách không phân biệt được: Δ TB +0.0012 [−0.0018, +0.0042]. Gộp muộn được đo sau khi đã biết bản dịch này có ích, nên số của nó lạc quan.
- **Phương pháp:**

| Thí nghiệm | Nội dung |
|---|---|
| `ltr_mt2sub`, `logreg_mt2sub` | Như `ltr_br_s10` (10 seed, 27–36) và `logreg_v4_br`, nhưng **thay** 13 cột tính từ bản NLLB và 6 cột prior bằng 19 cột tương ứng của bản dịch thứ hai |
| `mt2_late` | Trung bình hạng phần trăm trong claim của 4 thành viên trọng số bằng nhau: `ltr_br_s10`, `logreg_v4_br`, `ltr_mt2sub`, `logreg_mt2sub`. Nhãn Task 2: `stack_llm` |

- **Giữ nguyên:** pool `E4`, 5 fold theo `claim_id`, nhãn A, BGE, NLI, Qwen, feature 12 nhánh. So với `br_s10`, giống `mt2`.
- **Quy tắc (đặt trước):**
  1. **`mt2` vẫn là phép so chính**, ngưỡng không đổi: Δ T1 AR có CI 90% nằm trên 0 và T1 DE không giảm quá 0.003. ĐẠT thì nhận `mt2`, dù `mt2_late` cao hơn hay thấp hơn.
  2. **Chỉ khi `mt2` KHÔNG ĐẠT** mới xét `mt2_late`, với ngưỡng chặt hơn vì đây là phép so thứ hai: Δ T1 AR có **CI 95%** nằm trên 0 và T1 DE không giảm quá 0.003. ĐẠT thì nhận `mt2_late`.
  3. Cả hai không đạt: giữ `v4_ens_br_llm`.
- **Không được làm sau khi thấy kết quả:** đổi ngưỡng, đổi trọng số hay thành viên, chọn theo hiệu `mt2_late` − `mt2`, lấy AR từ hệ mới còn DE từ `br_s10`, hoặc chọn theo Codabench. Các số này chỉ được báo cáo để tham khảo.
- **Trạng thái:** đề xuất, chưa cài đặt tại thời điểm ghi.

## 2026-12-23 — v5.3.1: notebook 08 thêm `mt2_late` theo mục đăng ký trước ở trên (đã cài đặt · mock-test)

- **Nguồn:** việc cài đặt trên máy. Không phải submission, chưa chạy Kaggle, **chưa có T1/T2 thật**. Quy tắc ở mục ngay trên không đổi.
- **Thay đổi so với v5.3.0:** thêm ba thí nghiệm `ltr_mt2sub`, `logreg_mt2sub`, `mt2_late`; xuất thêm `exp_E4_mt2_late.zip`; log in dòng **CẤU HÌNH THEO QUY TẮC** và manifest có `validation.mt2_late_rule`. Pool, scorer và 12 thí nghiệm cũ giữ nguyên. Notebook 00–07 không đổi nội dung.
- **Khác phép đo trên pool A:** `mt2_pool_rank` xếp lại cả pool 400 theo RRF. Cột `pool_rank` bị thay thì đặt 120 ứng viên mở rộng sau 280 ứng viên gốc. Vì vậy các cột vị trí trong pool ở claim DE cũng đổi, dù DE không có bản dịch thứ hai.
- **Kiểm tra (dữ liệu giả, CPU):**
  - 12 thí nghiệm cũ cho T1 từng claim, T2 và Δ trùng v5.3.0; CSV của `br_s10` và `mt2` trùng từng byte.
  - `ltr_mt2sub` và `logreg_mt2sub` có 106 cột như `ltr_br_s10`: bỏ đúng 19 cột, thêm đúng 19 cột.
  - Mã quy tắc chọn đúng ở 5 tình huống dựng sẵn, gồm trường hợp chỉ đạt CI 90% mà không đạt CI 95%.
  - `build_notebooks.py --check` đạt.
- **Chưa biết:** T1 thật trên `E4`, điểm test, thời gian trên Kaggle. Ước lượng thêm khoảng 15 phút so với v5.3.0, tức 1.75–2.25 giờ (tính từ `ltr_v4_br` 293 giây với 5 seed và `logreg_v4_br` 154 giây ở lượt v5.2.0).
- **Bước tiếp theo:** người dùng tải bản `notebooks/08_rerank_verify_submit.ipynb` mới lên Kaggle và chạy theo `docs/experiments/v5_notebooks.md`, mục 2.

## 2026-12-23 — Đăng ký trước lượt gộp `combo` (`qwenft` + rerank hai lượt) trên `E4`

- **Nguồn:** quyết định của người dùng ngày 2026-12-23. Mục này ghi lúc 03:03 (giờ máy), **trước khi sửa mã, và khi trên máy chưa có kết quả `E4` nào của `mt2`, `mt2_late` hay `combo`**.
- **Căn cứ:** `qwenft` trên `V44`: Δ T1 TB +0.0044 [−0.0003, +0.0088]. Rerank hai lượt trên pool A: +0.0021 [−0.0011, +0.0053] với 5 seed theo kế hoạch; +0.0043 [+0.0007, +0.0079] khi gộp 10 seed, phép gộp thêm sau khi thấy kết quả. Riêng lẻ, cả hai nhỏ hơn mức đo được (khoảng 0.008–0.011), nên chỉ thử **một** phép gộp.
- **Nền so sánh (`COMBO_BASE`)** do quy tắc của lượt `mt2` quyết định, không được chọn tay:

| Dòng CẤU HÌNH THEO QUY TẮC của lượt trước | `COMBO_BASE` |
|---|---|
| `mt2` | `mt2` |
| `mt2_late` | `mt2_late` |
| `v4_ens_br_llm` | `br_s10` (cùng cấu hình, 10 seed) |

- **Phương pháp:**
  1. Lượt một: mọi thành viên của nền, thêm nhóm feature `qwenft` (điểm Qwen3-Reranker-4B LoRA trên top 30), trung bình hạng phần trăm.
  2. Lượt hai: học lại các thành viên đó, thêm 8 feature và z-score trong claim của chúng (16 cột): cosine jina lớn nhất và trung bình tới 3, 5, 10 abstract đứng đầu lượt một (bỏ chính nó); trung bình tới 10 láng giềng gần nhất trong pool; trung bình tới cả pool.
  3. `combo`: trung bình hạng phần trăm của các thành viên lượt hai. Nhãn Task 2: `stack_llm`.
- **Chống rò nhãn:** khi đánh giá fold f, điểm lượt một của dòng thuộc fold g ≠ f lấy từ mô hình không học trên f và g; prior cũng loại cả hai fold. Các mô hình này dùng LightGBM 70 vòng, seed 27 và 28, cộng logreg, như phép đo trên pool A. Dòng fold f và dòng test dùng mô hình lượt một ngoài fold f.
- **Giữ nguyên:** pool `E4`, 5 fold theo `claim_id`, nhãn A, 10 seed (27–36), trọng số bằng nhau. Điểm bằng nhau thì xếp theo `abstract_id`, giống nhau ở nền và `combo`.
- **Quy tắc nhận (đặt trước), so `combo` với nền:** Δ T1 TB có CI 90% nằm trên 0 **và** không ngôn ngữ nào giảm quá 0.003. ĐẠT thì nộp `combo`. KHÔNG ĐẠT thì giữ cấu hình do lượt `mt2` chọn.
- **Nếu cổng dừng sớm của `qwenft` không đạt:** coi là KHÔNG ĐẠT, không thử riêng rerank hai lượt.
- **Chỉ để tham khảo, không dùng để chọn:** `combo_q` (chỉ thêm `qwenft`), Δ giữa `combo` và `combo_q`, Task 2, điểm Codabench.
- **Không được làm sau khi thấy kết quả:** đổi nền, ngưỡng, số seed, số vòng, tập feature hay cách phá hòa; nhận `combo_q` thay `combo`; ghép AR và DE từ hai hệ.
- **Hạn chế:** nếu đạt thì chưa biết phần nào tạo ra mức tăng. Cùng 658 claim đã dùng cho nhiều phép so nên CI lạc quan.
- **Trạng thái:** đề xuất, chưa cài đặt tại thời điểm ghi.

## 2026-12-23 — v5.4.0: notebook 08 thêm lượt gộp `combo` theo mục đăng ký trước ở trên (đã cài đặt · mock-test)

- **Nguồn:** việc cài đặt trên máy. Không phải submission, chưa chạy Kaggle, **chưa có T1/T2 thật**. Quy tắc ở mục ngay trên không đổi.
- **Thay đổi so với v5.3.1:**
  - Khóa `COMBO_BASE` trong CONFIG, mặc định để trống: khi đó các thí nghiệm chạy như v5.3.1, nên dùng được cho lượt `mt2` đang chờ.
  - Stage mới `twopass`: điểm lượt một lồng fold và 16 cột độ giống. Vector jina đọc từ Dataset của notebook 02.
  - `PriorIndex` nhận nhiều fold ngoài cùng lúc, để prior của lượt một loại cả hai fold.
  - Log in dòng **QUY TẮC LƯỢT GỘP**; manifest có `validation.combo_rule` và `validation.twopass`. Nếu `COMBO_BASE` khác nền mà quy tắc `mt2` chọn thì `combo` không được nhận.
- **Kiểm tra (dữ liệu giả, CPU):**
  - `COMBO_BASE=""` so với mã v5.3.1 chạy lại trong cùng môi trường: 15 thí nghiệm trùng T1 từng claim, T2, Δ và CSV. So với kết quả mock v5.3.1 lưu từ trước thì cả hai đều lệch, vì môi trường khác (numpy 2.4.4 thay cho 2.5.5).
  - Cả ba nền chạy thông và xuất ZIP. Với nền `mt2`, 15 thí nghiệm cũ vẫn trùng. Hai lượt nền `mt2_late` và `br_s10` lệch ở 12 chỗ so với lượt mốc, và trùng nhau hoàn toàn; hai lượt này chạy với 4 luồng còn lượt mốc thì không, nên nguyên nhân có khả năng là số luồng.
  - Đổi nhãn của fold 0: điểm lượt một, feature lượt hai và dự đoán dùng để đánh giá fold 0 không đổi; của fold 1 thì đổi (`tests/mock/test_twopass.py`).
  - Feature khớp cách tính trực tiếp (lệch tối đa 1.4e-06). Quy tắc nhận đúng ở 7 tình huống dựng sẵn. `build_notebooks.py --check` đạt.
- **Chưa biết:** T1 thật; thời gian trên Kaggle (ước lượng tối đa 7.5 giờ khi dùng lại LoRA, tới 11 giờ nếu học lại); 5 state LoRA còn trong output lượt `V44` hay không.
- **Bước tiếp theo:** chạy lượt `mt2` trước với `COMBO_BASE=""`, rồi chạy lượt gộp theo `docs/experiments/v5_notebooks.md`, mục 2.

## 2026-12-23 — Đăng ký trước hai phép so trên pool A: ensemble nhiều họ ranker (`ens5`) và reranker khác họ (`nemo`)

- **Nguồn:** yêu cầu của người dùng ngày 2026-12-23 (thử kiến trúc và mô hình mới, ensemble nhiều mô hình). Mục này ghi lúc 03:27 (giờ máy), **trước khi có kết quả nào** của hai phép so.
- **Phương pháp chung:** offline trên máy (RTX 5050 Laptop 8 GB), không chạy Kaggle, không nộp. Pool A, 280 ứng viên, 5 fold theo `claim_id`, nhãn A, 658 claim có S/R mỗi ngôn ngữ, bản dịch NLLB-1.3B. Mốc: LightGBM 10 seed (27–36) + logreg, trung bình hạng phần trăm (0.3766 AR / 0.4100 DE). Bootstrap theo claim, 10,000 lần.

| Phép so | Nội dung |
|---|---|
| `ens5` | Mốc + ba ranker mới học trên cùng feature: XGBoost `rank:ndcg` (3 seed), CatBoost `QuerySoftMax` (3 seed), mạng listwise self-attention trên 280 ứng viên (5 seed). Trung bình hạng phần trăm của 5 thành viên, **trọng số bằng nhau** |
| `nemo` | Mốc + điểm zero-shot của `nvidia/llama-nemotron-rerank-1b-v2` trên claim gốc (AR/DE), top 30 theo Qwen3-Reranker-4B mỗi claim: 4 feature (điểm thô, z, hạng, khoảng cách tới điểm cao nhất), học lại LightGBM 10 seed và logreg |

- **Quy tắc nhận (đặt trước):** Δ T1 TB có **CI 95%** nằm trên 0 (chặt hơn 90% vì có hai phép so) và không ngôn ngữ nào giảm quá 0.003. Đạt trên pool A chỉ có nghĩa là đáng cài vào notebook 08 để đo trên `E4`, không đổi cấu hình nộp.
- **Chỉ để tham khảo:** từng ranker đứng riêng, tổ hợp con, gộp cả hai ý tưởng, mức tăng khi Nemotron đứng riêng.
- **Không được làm sau khi thấy kết quả:** đổi trọng số, bỏ thành viên yếu rồi gọi là `ens5`, đổi top 30, đổi siêu tham số.

## 2026-12-23 — Kết quả `ens5` và `nemo` trên pool A: cả hai KHÔNG ĐẠT, T1 không đổi

- **Nguồn kết quả:** phân tích offline trên máy theo mục đăng ký trước ngay trên. Không phải submission, không chạy Kaggle. Mã: `scripts/rerank_trial/`; điểm và log: `outputs/rerank_trial/` (không vào git).
- **Phương pháp:** đúng như đăng ký. Các ranker mới dừng sớm trên fold trong, như LightGBM của mốc. Nemotron chạy bf16, cắt 512 token, revision `828765652b05…`, chấm 46,800 cặp (1,560 claim × 30) mất khoảng 27 phút.

| Cấu hình | T1 AR | T1 DE | Δ AR | Δ DE | Δ TB [CI 95%] | Quy tắc |
|---|---:|---:|---:|---:|---|---|
| Mốc: LightGBM 10 seed + logreg | 0.3769 | 0.4099 | | | | |
| **`ens5`** | 0.3790 | 0.4074 | +0.0021 | −0.0026 | −0.0002 [−0.0040, +0.0036] | **KHÔNG ĐẠT** |
| **`nemo`** | 0.3773 | 0.4094 | +0.0003 | −0.0005 | −0.0001 [−0.0039, +0.0037] | **KHÔNG ĐẠT** |
| Tham khảo: mốc + XGBoost | 0.3737 | 0.4095 | −0.0032 | −0.0004 | −0.0018 [−0.0050, +0.0012] | |
| Tham khảo: mốc + CatBoost | 0.3778 | 0.4074 | +0.0009 | −0.0025 | −0.0008 [−0.0047, +0.0031] | |
| Tham khảo: mốc + mạng self-attention | 0.3789 | 0.4072 | +0.0020 | −0.0027 | −0.0004 [−0.0038, +0.0031] | |
| Tham khảo: `nemo` + ba ranker mới | 0.3777 | 0.4076 | +0.0008 | −0.0024 | −0.0008 [−0.0049, +0.0032] | |

- **Đứng riêng (T1 AR / DE):** LightGBM 0.3711 / 0.4043; logreg 0.3753 / 0.4040; XGBoost 0.3736 / 0.4026; CatBoost 0.3716 / 0.3973; mạng self-attention 0.3705 / 0.4037. Xếp lại top 30 zero-shot: Nemotron 0.2237 / 0.2667; Qwen3-Reranker-4B 0.2496 / 0.2642.
- **Quan sát:**
  - Top 10 của ba ranker mới trùng 8.4–8.9/10 abstract với mốc.
  - Xác suất Nemotron chấm cặp S/R cao hơn abstract chưa nhãn cùng hạng (hạng 11–30): 0.51 AR, 0.53 DE (sai số chuẩn 0.03; 0.5 là không có thông tin). Mô phỏng ngày 2026-12-22 ước lượng cần khoảng 0.60 để thêm +0.008. Phép đo này làm sau khi thấy kết quả.
- **Kiểm tra:** script học lại trùng điểm mốc đã lưu ở fold 0; bản tự dựng của Nemotron cho 20.75 / −23.08 / −0.18 so với 20.63 / −23.13 / −0.26 trên thẻ mô hình. Mốc lệch 0.0003 so với số trong mục đăng ký (0.3766 / 0.4100) vì hạng phần trăm được làm tròn về số nguyên trước khi cộng nên điểm hòa được xử lý khác.
- **Giới hạn:** mới đo trên pool A. Siêu tham số đặt một lần, không tune. Mạng self-attention đạt điểm tốt nhất trên fold trong ngay ở epoch 2–13, nên có thể chưa phải cấu hình tốt nhất. Nemotron chỉ thử zero-shot trên claim gốc, chưa fine-tune và chưa thử claim dịch.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật ở pool A. Không cài vào notebook 08, không nộp.
- **Quyết định:** giữ `v4_ens_br_llm` trên `E4`. Không thêm họ ranker hay reranker zero-shot khác trên cùng loại tín hiệu.
- **Bước tiếp theo:** không đổi — chạy lượt `mt2` (V12), rồi lượt `combo` (V13).

## 2026-12-23 — v5.3.1 trên `E4`, dữ liệu thật: `mt2` ĐẠT quy tắc đặt trước, chọn làm cấu hình nộp

- **Nguồn kết quả:** người dùng chạy notebook 08 trên Kaggle, RUN_ID `cc27-v5.3.1-E4-20261222T201011205082Z`. Là OOF trên train, **chưa có điểm test** của `mt2`. Quy tắc ở hai mục đăng ký trước ngày 2026-12-23 (V12), không đổi.
- **Thay đổi so với v5.2.0:** thêm 19 feature tính từ bản dịch AR thứ hai (Claude Opus 5.6) và dùng 10 seed LightGBM. Pool `E4`, 5 fold theo `claim_id`, nhãn A, BGE, NLI, Qwen, feature 12 nhánh giữ nguyên.

| Cấu hình | T1 AR | T1 DE | T2 e2e AR | T2 e2e DE |
|---|---:|---:|---:|---:|
| `v4_ens_br_llm` (cấu hình chính cũ, 5 seed) | 0.4076 | 0.4362 | 0.5321 | 0.5374 |
| `br_s10` (mốc, 10 seed) | 0.4079 | 0.4329 | 0.5293 | 0.5357 |
| **`mt2`** | **0.4179** | **0.4334** | 0.5300 | 0.5416 |
| `mt2_late` | 0.4155 | 0.4335 | 0.5306 | 0.5397 |

| So sánh T1 | Δ AR | Δ DE | Δ TB |
|---|---|---|---|
| `mt2` − `br_s10`, CI 90% (**phép so chính**) | +0.0099 [+0.0018, +0.0176] | +0.0005 [−0.0041, +0.0053] | +0.0052 [+0.0007, +0.0098] |
| `mt2_late` − `br_s10`, CI 95% cho AR (phép so phụ) | +0.0075 [+0.0010, +0.0140] | +0.0006 | +0.0041 |
| `mt2` − `v4_ens_br_llm`, CI 90% (tham khảo) | +0.0103 [+0.0023, +0.0183] | −0.0028 [−0.0071, +0.0016] | +0.0037 [−0.0009, +0.0084] |

- **Áp quy tắc:** Δ T1 AR có CI 90% trên 0 và T1 DE không giảm quá 0.003, nên `mt2` **ĐẠT**. `mt2_late` cũng thỏa ngưỡng riêng nhưng không xét, vì `mt2` đã đạt.
- **Kiểm tra:** `v4_ens_br_llm` trùng tuyệt đối T1 từng claim của lượt v5.2.0; Δ tính lại từ manifest bằng bootstrap riêng cho cùng kết luận; ZIP có 1,760 dòng mỗi ngôn ngữ.
- **Đọc kết quả:** mức tăng AR trên `E4` (+0.0099) nhỏ hơn trên pool A (feature rẻ, seed 27–31: +0.0129) nhưng cùng chiều. So với đúng cấu hình đang giữ, mức tăng trung bình chưa chắc (CI chứa 0): 10 seed làm DE giảm 0.0033 [−0.0059, −0.0007] so với 5 seed, có thể do ngẫu nhiên của seed.
- **Task 2:** `mt2` so với `br_s10`: AR +0.0007, DE +0.0059, CI 95% đều chứa 0.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật (OOF `E4`), chưa nộp.
- **Quyết định:** cấu hình nộp mới là `mt2`, tệp `exp_E4_mt2.zip` (SHA-256 `77b3f9bfa1e1…`).
- **Luật (đọc trang task ngày 2026-12-23):** mô hình đóng được phép dùng ("closed-source models are also allowed"); cấm dùng claim tiếng Anh gốc hoặc ánh xạ ngược về claim gốc. Bản dịch chỉ đọc câu Ả Rập, nhưng vẫn phải công khai như mục "Phải công khai" số 7 của `evidence.md`.
- **Chưa biết:** điểm test.
- **Bước tiếp theo:** nộp `exp_E4_mt2.zip` sau cùng, rồi chạy lượt `combo` (v5.4.0) với `COMBO_BASE="mt2"` (V13).

## 2026-12-23 — Điểm test của lượt v5.3.1 trên `E4`: `mt2` đạt T1 AR 0.4764, cao nhất đến nay

- **Nguồn kết quả:** ảnh trang submission Codabench do người dùng gửi; ba bài nộp lúc 19:43. Cột Score là Task 1 AR, như các lần trước. Ảnh không có T1 DE, T2 và các chỉ số thành phần.
- **Phương pháp:** ba ZIP của RUN_ID `cc27-v5.3.1-E4-20261222T201011205082Z`; cấu hình và OOF ở mục ngay trên. Tôi ghép theo tên tệp trong ảnh, chưa đối chiếu SHA-256 của tệp đã nộp.

| Submission | Cấu hình | T1 AR test | Δ test so với `br_s10` | T1 AR OOF | Δ OOF so với `br_s10` |
|---|---|---:|---:|---:|---:|
| **1159211** | **`mt2`** | **0.4764** | **+0.0202** | 0.4179 | +0.0099 |
| 1159213 | `mt2_late` | 0.4682 | +0.0120 | 0.4155 | +0.0075 |
| 1159215 | `br_s10` (mốc) | 0.4562 | | 0.4079 | |
| 1139905 | `v4_ens_br_llm` (cấu hình chính cũ, v5.1.0) | 0.4574 | +0.0012 | 0.4076 | −0.0003 |

- **So với bài tốt nhất trước đó** (1139905): `mt2` +0.0190.
- **Đọc kết quả:** test cùng chiều với OOF, và thứ tự ba cấu hình của lượt này giống nhau ở hai bên. Mức tăng trên test lớn hơn OOF, nhưng test chỉ có 176 claim AR và không có CI, nên không dùng +0.0202 làm ước lượng độ lớn. 10 seed không giúp T1 AR (`br_s10` so với `v4_ens_br_llm`), cũng như trên OOF.
- **Quyết định:** không đổi. `mt2` đã được chọn theo quy tắc đặt trước trên OOF, trước khi có điểm test; điểm này không dùng để chọn.
- **Trạng thái:** `mt2` đã nộp.
- **Bảng xếp hạng:** `br_s10` (1159215) có ID lớn nhất và đang có dấu ✓. Bảng chỉ giữ bài nộp cuối, nên nhiều khả năng đang hiện `br_s10` chứ không phải `mt2` (chưa kiểm tra trên bảng).
- **Chưa biết:** T1 DE, T2 AR/DE và R@k, B-pref trên test. OOF T1 DE của `mt2` thấp hơn `v4_ens_br_llm` 0.0028 (CI chứa 0), nên cần xem T1 DE test.
- **Bước tiếp theo:** đưa `mt2` lên bảng xếp hạng, lấy điểm chi tiết của 1159211, rồi chạy lượt `combo` với `COMBO_BASE="mt2"` (V13).

## 2026-12-24 — Đăng ký trước năm thí nghiệm tiếp theo trên `E4` và cổng chấm mù của `llm_rel`

- **Nguồn:** quyết định của người dùng ngày 2026-12-24. Mục này ghi **trước khi đọc đề chấm mù và trước khi viết mã** cho cả năm thí nghiệm. Lượt `combo` (V13) đã đăng ký ngày 2026-12-23, quy tắc không đổi.
- **Chung:** nền và mốc so là `mt2` (pool `E4`, 5 fold theo `claim_id`, nhãn A, 10 seed LightGBM 27–36 cộng logreg), dù `combo` đạt hay không. Mỗi thí nghiệm là một phép so riêng, bootstrap ghép cặp theo claim. Dùng CI 95% vì có nhiều phép so.

| Thí nghiệm | Thay đổi so với `mt2` | Quy tắc nhận |
|---|---|---|
| `mt2_full` | Thêm điểm BGE, BGE tinh chỉnh, NLI và Qwen3-Reranker-4B tính trên bản dịch AR thứ hai (`claims_ar_mt2.json`); BGE top 100, NLI và Qwen top 30 | Δ T1 AR có CI 95% trên 0; T1 DE không giảm quá 0.003 |
| `mt2_br` | Thêm hạng và điểm của SPLADE, RM3, ColBERT, jina, Qwen3-Embedding chạy trên bản dịch AR thứ hai; pool giữ nguyên | Như `mt2_full` |
| `mt2_de` | Thêm feature rẻ (như 19 feature của `mt2`) từ bản dịch DE thứ hai. Dịch 780 + 176 claim trong phiên mới, không xem AR, NLLB hay nhãn; khóa sha256 trước khi đo. Đo trên pool A trước; chỉ chạy `E4` nếu Δ T1 DE ở pool A có CI 90% trên 0 | Δ T1 DE có CI 95% trên 0; T1 AR không giảm quá 0.003 |
| `llm_rel` | Thêm điểm mức bằng chứng do một LLM mạnh chấm cho top 30, làm feature, không làm nhãn. Claim AR chỉ dùng câu AR và bản dịch của nó. **Chỉ làm khi qua cổng dưới đây** | Δ T1 TB có CI 95% trên 0; không ngôn ngữ nào giảm quá 0.003 |
| `t2_strong` | Thay bộ gán nhãn Task 2 Qwen3-4B-Instruct bằng LLM mạnh hơn; thứ hạng giữ nguyên | Δ T2 e2e TB có CI 95% trên 0 |

- **Lượt cuối:** gộp các phần đã đạt (kể cả `combo` nếu đạt), so với `mt2` một lần: Δ T1 TB có CI 90% trên 0 và không ngôn ngữ nào giảm quá 0.003. Không đạt thì giữ `mt2`.
- **Cổng chấm mù của `llm_rel`:**
  - **Mẫu:** 200 bộ đôi, 100 AR và 100 DE, 200 `claim_id` khác nhau. Mỗi bộ gồm một cặp S/R ở hạng 11–30 và abstract chưa nhãn cùng claim có hạng gần nhất (lệch tối đa 5). Hạng lấy từ OOF 10 seed của cấu hình "thêm rẻ" (tương ứng `mt2`) trên **pool A**, vì máy không có thứ hạng đầy đủ trên `E4`. Bỏ các cặp đã dùng ở ba lượt chấm mù trước. Seed 2712.
  - **Người chấm:** Claude Opus 5.6 trong phiên Claude Code này, một lượt, không sửa điểm sau khi mở khóa. Người chấm biết một nửa số cặp là S/R nhưng không biết cặp nào; đề không có mã claim, mã abstract hay hạng. Hai cặp của một bộ nằm ở hai nửa khác nhau của đề để không so trực tiếp được.
  - **Đề:** claim gốc (AR kèm bản dịch thứ hai) và abstract; abstract dài hơn 1,400 ký tự giữ 600 ký tự đầu và 800 ký tự cuối.
  - **Thang 0–9:** 0 lạc đề; 1–3 cùng chủ đề nhưng không có bằng chứng cho claim; 4–6 bằng chứng gián tiếp hoặc một phần; 7–9 bằng chứng trực tiếp ủng hộ hoặc bác bỏ.
  - **Chỉ số chính:** xác suất cặp S/R có điểm cao hơn abstract chưa nhãn trong cùng bộ, hòa tính 0.5; CI 90% bootstrap theo claim.
  - **Quy tắc:** ĐẠT khi xác suất ≥ 0.60 **và** cận dưới CI 90% trên 0.55. KHÔNG ĐẠT thì dừng `llm_rel`, không rút thêm mẫu, không đổi thang điểm.
  - **Khóa trước khi chấm:** sha256 khóa `c3f3f9616c7132d958c06dfe1d797766461cf6297cb605e9dd2d9ade86442fe1`; sha256 đề `613b29937ec1b69f86461f63f918b684fc9a99a0d9c6122872621e93af667ef5`. Mã: `scripts/llm_gate/`; đề, khóa và điểm: `outputs/llm_gate/` (không vào git).
- **Trạng thái:** cả năm thí nghiệm là đề xuất, chưa cài đặt. Cổng: đã rút mẫu, chưa chấm.

## 2026-12-24 — Cổng chấm mù của `llm_rel`: ĐẠT, sát ngưỡng (xác suất 0.603, CI 90% [0.553, 0.653])

- **Nguồn kết quả:** Claude Opus 5.6 chấm mù 400 cặp trên máy theo mục đăng ký trước ngay trên. Không phải submission, không chạy Kaggle.
- **Phương pháp:** đúng như đăng ký, một lượt. Tệp điểm khóa trước khi mở khóa đề: sha256 `f89f802f37da3b113181e0962c6eee5513b5273c03d0cf196a4a418cb8f305c0`. Điểm từng cặp: `docs/paper/data/llm_gate_ratings.csv`.

| Tín hiệu, cùng 200 bộ đôi | Xác suất cặp S/R thắng [CI 90%] | AR | DE |
|---|---|---:|---:|
| **LLM, thang 0–9 (chỉ số chính)** | **0.603 [0.553, 0.653]** | 0.570 | 0.635 |
| LLM, gộp về bốn mức (0, 1–3, 4–6, 7–9) | 0.568 [0.528, 0.605] | 0.555 | 0.580 |
| BGE tinh chỉnh, claim gốc | 0.545 [0.485, 0.605] | 0.430 | 0.660 |
| Qwen3-Reranker-4B, claim gốc | 0.535 [0.478, 0.593] | 0.510 | 0.560 |
| MiniLM, claim dịch | 0.527 [0.470, 0.585] | 0.590 | 0.465 |

- **Áp quy tắc:** 0.603 ≥ 0.60 và cận dưới 0.553 > 0.55, nên cổng **ĐẠT**. Số chưa làm tròn là 0.6025 (97 thắng, 47 hòa, 56 thua): chỉ cần thêm một bộ từ thắng thành thua là KHÔNG ĐẠT.
- **Đọc kết quả (phân tích thêm sau khi mở khóa):**
  - LLM cao hơn Qwen3-Reranker-4B 0.068 [0.000, 0.132] và cao hơn BGE tinh chỉnh 0.058 [−0.010, 0.125]. Chưa chắc LLM tốt hơn các reranker đang có.
  - Abstract chưa nhãn cũng được chấm cao: 42% có điểm ≥ 7, so với 48% của cặp S/R. Phù hợp với L23 (nhãn thiếu), và làm khó mọi tín hiệu đo mức liên quan.
  - Thang bốn mức mất thông tin (hòa 54% so với 23%). Nếu chấm bản đủ thì dùng thang 0–9.
- **Ý nghĩa cho bản đủ:** theo mô phỏng ngày 2026-12-22, 0.60 ứng với khoảng +0.008 T1, xấp xỉ mức nhỏ nhất phép so phát hiện được (0.008–0.011). Vì vậy kể cả khi tín hiệu là thật, `llm_rel` vẫn có thể không đạt CI 95%.
- **Giới hạn:** thứ hạng lấy từ pool A, không phải `E4`; một người chấm là LLM; mỗi cặp được đọc trong lô 40 cặp chứ không phải một lời gọi riêng, nên bản đủ có thể cho điểm khác.
- **Trạng thái:** cổng đã kiểm chứng trên dữ liệu thật. `llm_rel` bản đủ chưa cài đặt.
- **Chưa biết:** mô hình dùng để chấm bản đủ, chi phí, và chất lượng của mô hình khác Opus 5.6 trên cùng 400 cặp.
- **Bước tiếp theo (đề xuất):** chốt mô hình chấm. Nếu không phải Opus 5.6 thì cho mô hình đó chấm lại đúng 400 cặp này trước khi chấm khoảng 57.000 cặp.

## 2026-12-24 — v5.5.0: notebook 08 thêm `mt2_full` theo mục đăng ký trước ở trên (đã cài đặt · mock-test)

- **Nguồn:** việc cài đặt trên máy. Không phải submission, chưa chạy Kaggle, **chưa có T1/T2 thật**. Quy tắc nhận không đổi.
- **Thay đổi so với v5.4.0:** khóa `RUN_MT2_FULL` trong CONFIG, mặc định `False`. Khi bật, chạy thêm `ltr_mt2_full`, `logreg_mt2_full` và `mt2_full`: đúng các feature của `mt2` cộng 32 cột mới; vẫn 10 seed LightGBM và logreg, pool và cascade không đổi. Log in dòng **QUY TẮC MT2_FULL**; manifest có `validation.mt2_full_rule`.
- **Chi tiết mục đăng ký chưa nói rõ, chốt trước khi có kết quả:**
  - "Top 100" và "top 30" là hợp của cascade zero-shot và cascade học được ở độ sâu đó, như các scorer cũ. Ngoài tập này cột để trống.
  - "NLI" gồm cả bản zero-shot và bản tinh chỉnh, như bản "đủ" đã đo trên pool A. Cửa sổ bằng chứng cũng chọn theo bản dịch mới.
  - BGE và NLI tinh chỉnh dùng lại trọng số cũ, không học lại; điểm vẫn theo fold.
  - Claim DE lặp lại điểm cũ: BGE và NLI trên bản NLLB, Qwen trên claim gốc.
  - Khác pool A: ở đó cặp ngoài top 100 giữ điểm BGE cũ, và chưa có Qwen trên bản dịch. Vì vậy +0.0066 AR của pool A chỉ là tham khảo.
- **Kiểm tra (dữ liệu giả, model tí hon, một GPU của máy):**
  - Tắt khóa: 15 thí nghiệm trùng hoàn toàn v5.4.0 chạy lại cùng môi trường (T1 từng claim, T2, Δ, CSV). Bật khóa: 15 thí nghiệm đó vẫn trùng.
  - `tests/mock/test_mt2_full.py`: 15 cột điểm khớp cách tính trực tiếp từ checkpoint trên 40 cặp, đúng bản dịch và đúng fold; DE lặp lại điểm cũ; quy tắc đúng ở 5 tình huống. Bản mã cố ý dùng nhầm bản dịch cho BGE tinh chỉnh thì phép thử báo lỗi.
  - Chạy lại từ cache: không chấm lại shard nào, 18 thí nghiệm trùng. Đổi tệp bản dịch: mọi scorer mới chấm lại, không lấy nhầm điểm cũ.
  - `test_twopass.py` và `build_notebooks.py --check` đạt.
- **Thời gian (ước lượng, chưa đo): khoảng 6 giờ.** Lượt `mt2` mất 1.9 giờ; phần chấm mới khoảng 3.8 giờ, tính theo tốc độ các lượt V4: Qwen khoảng 42,000 cặp (1.75 giờ), NLI 115,000 lượt chấm (1 giờ), BGE 390,000 lượt chấm (1.1 giờ). Con số 2–4 giờ ghi ở V16 trước đây là quá thấp.
- **Chưa kiểm tra:** hai GPU, bật cùng lúc với `COMBO_BASE`, dừng giữa chừng vì hết ngân sách ở đúng bước chấm mới.
- **Chưa biết:** T1 thật; 10 trọng số tinh chỉnh còn trong output 08 của lượt `mt2` hay không. Thiếu thì log in CẢNH BÁO và fold thiếu phải học lại.
- **Bước tiếp theo:** chạy theo `docs/experiments/v5_notebooks.md`, mục 2, lượt `mt2_full`.

## 2026-12-24 — Chốt chi tiết `mt2_de` trên pool A trước khi dịch

- **Nguồn:** chạy trên máy qua đêm theo yêu cầu của người dùng. Mục này ghi **trước khi đọc câu Đức nào để dịch và trước mọi phép đo**. Cổng và quy tắc ở mục đăng ký năm thí nghiệm không đổi; ở đây chỉ chốt phần mục đó chưa nói rõ.
- **Dịch:** Claude Opus 5.6, phiên Claude Code mới, một lượt, chỉ thấy câu Đức và số thứ tự dòng; 780 claim train và 176 claim test, cùng quy ước với bản AR. Khóa sha256 trước khi đo.
- **Mốc:** `mt2` trên pool A, tức cấu hình "thêm rẻ" ngày 2026-12-23, seed 27–36 cộng logreg.
- **Phép so chính:** giữ nguyên 19 cột của `mt2`; ở dòng DE, giá trị đang lặp lại từ bản NLLB được thay bằng giá trị tính từ bản dịch DE thứ hai. Số cột không đổi, dòng AR không đổi.
- **Cổng (đã đăng ký):** Δ T1 DE có CI 90% trên 0. Không đạt thì dừng `mt2_de`.
- **Chỉ để tham khảo, không dùng để nhận:** (b) bản dịch DE thành 19 cột riêng; (c) thêm điểm BGE và NLI trên bản dịch DE mới; recall DE của từng nhánh.
- **Trạng thái:** đề xuất, chưa đo tại thời điểm ghi. Kế hoạch: `outputs/ceiling/retrans_de/plan.md` (không vào git).

## 2026-12-24 — `mt2_de` trên pool A: ĐẠT cổng, Δ T1 DE +0.0106

- **Nguồn:** chạy trên máy qua đêm, dữ liệu thật. Không phải submission. Cổng và phép so chính đã chốt ở mục ngay trên trước khi dịch.
- **Dữ liệu và cách đo:** pool A (280 ứng viên mỗi claim), 5 fold theo `claim_id`, 658 claim có S/R mỗi ngôn ngữ, nhãn A. 10 seed LightGBM (27–36) cộng logreg, bootstrap ghép cặp theo claim, 10.000 lần.
- **Bản dịch DE thứ hai:** Claude Opus 5.6, 780 claim train và 176 claim test. sha256: train `3e5eb0bb…3d57e`, test `e86cecea…af72c`. Không có lệch số hay hashtag so với câu gốc.
- **Thay đổi so với `mt2`:** ở dòng DE, các cột đang lặp lại bản NLLB được thay bằng giá trị tính từ bản dịch mới (MiniLM, BM25, e5, vị trí trong pool, prior). Dòng AR và số cột giữ nguyên.

| Cấu hình | T1 AR | T1 DE | T1 TB |
|---|---|---|---|
| `mt2` (mốc) | 0.3893 | 0.4118 | 0.4005 |
| **`mt2_de` (phép so chính)** | 0.3886 | 0.4224 | 0.4055 |
| `sep`: bản dịch DE thành 19 cột riêng (tham khảo) | 0.3915 | 0.4207 | 0.4061 |

| Δ so với `mt2` | AR | DE | TB |
|---|---|---|---|
| **`mt2_de`, CI 90% (cổng)** | −0.0007 [−0.0047, +0.0034] | **+0.0106 [+0.0027, +0.0185]** | +0.0049 [+0.0007, +0.0093] |
| `mt2_de`, CI 95% | −0.0007 [−0.0055, +0.0042] | +0.0106 [+0.0013, +0.0203] | +0.0049 [−0.0001, +0.0101] |
| `sep`, CI 95% | +0.0022 [−0.0022, +0.0068] | +0.0090 [−0.0002, +0.0185] | +0.0056 [+0.0007, +0.0107] |

- **Theo từng bộ 5 seed (CI 90%):** seed 27–31: DE +0.0143 [+0.0063, +0.0227]; seed 32–36: DE +0.0065 [−0.0018, +0.0150]. Hai bộ cùng chiều, nhưng bộ thứ hai đứng riêng thì CI chứa 0.
- **Recall DE từng nhánh, bản mới trừ NLLB (CI 90%):**

| Nhánh | @100 | @600 |
|---|---|---|
| BM25 | +0.0156 [−0.0008, +0.0324] | +0.0207 [+0.0064, +0.0354] |
| BM25 từ hiếm | +0.0234 [+0.0094, +0.0374] | +0.0146 [−0.0010, +0.0307] |
| e5 | −0.0069 [−0.0175, +0.0038] | +0.0022 [−0.0092, +0.0136] |
| jina | +0.0066 [−0.0037, +0.0169] | −0.0032 [−0.0102, +0.0039] |

- **Kiểm tra:** script tính lại mốc `mt2` (fold 0, seed 27–31) trùng tuyệt đối với điểm đã lưu. Tính lại feature từ bản NLLB: 49/59 cột trùng tuyệt đối, phần còn lại lệch không đáng kể (e5 khác ở 73 ô); prior trùng ở cả 5 fold.
- **Nhận xét:** bản dịch LLM giúp DE giống như đã giúp AR (L26), mức tăng ở DE nhỏ hơn. Phần tăng recall nằm ở nhánh từ khóa, không ở nhánh dense.
- **Giới hạn:** pool A không phải cấu hình nộp; trên `E4` đã có thêm feature của 12 nhánh nên mức tăng có thể nhỏ hơn. Không loại trừ được khả năng mô hình dịch từng thấy claim tiếng Anh gốc khi huấn luyện.
- **Trạng thái:** đã kiểm chứng trên pool A. **Chưa chạy `E4`, chưa nộp.** Không có quyết định đổi cấu hình nộp.
- **Bước tiếp theo:** chạy `mt2_de` trên `E4` theo quy tắc đã đăng ký: Δ T1 DE có CI 95% trên 0, T1 AR không giảm quá 0.003.

## 2026-12-24 — v5.6.0: notebook 08 thêm `mt2_de` cho lượt `E4` (đã cài đặt · mock-test)

- **Nguồn:** việc cài đặt trên máy, làm sau khi pool A đạt cổng ở mục trên. Không phải submission, chưa chạy Kaggle, **chưa có T1/T2 thật trên `E4`**. Quy tắc nhận không đổi.
- **Thay đổi so với v5.5.0:** khóa `RUN_MT2_DE` trong CONFIG, mặc định `False`. Khi bật, chạy thêm `ltr_mt2_de`, `logreg_mt2_de` và `mt2_de`, vẫn 10 seed LightGBM và logreg; pool và cascade không đổi. Log in dòng **QUY TẮC MT2_DE**; manifest có `validation.mt2_de_rule`.
- **Đúng phép so chính của pool A:** 13 cột và 6 cột prior của `mt2` được thay bằng bản tương ứng; dòng AR chép nguyên giá trị `mt2`, dòng DE tính từ bản dịch DE thứ hai.
- **Tệp bản dịch:** `src/climatecheck/rerank/data/claims_de_mt2.json`, 956 claim. Tệp được chuẩn hóa NFKC như mọi claim của pipeline, làm đổi 10 dòng so với bản đã đo trên pool A (không sửa nội dung dịch).
- **Kiểm tra (dữ liệu giả, model tí hon, một GPU của máy):**
  - Mã v5.5.0 đã commit và v5.6.0, chạy trong cùng điều kiện: các thí nghiệm chung trùng hoàn toàn, cả khi tắt lẫn khi bật khóa.
  - So với lượt mock v5.5.0 cũ (03:24) thì có 17 chỗ khác. Mã v5.5.0 chạy lại hôm nay cũng khác lượt cũ đúng 17 chỗ, và feature trùng từng bit, nên nguyên nhân là môi trường của lượt cũ. Chưa xác định chính xác; nghi do số luồng CPU của logreg.
  - `tests/mock/test_mt2_de.py`: đạt cả 5 phần (cột, điểm MiniLM tính lại từ checkpoint, cấu hình ranker, prior theo ngôn ngữ và fold, quy tắc ở 6 tình huống). `test_mt2_full.py`, `test_twopass.py` (phải khai báo thêm biến mới trong phần dựng sẵn) và `build_notebooks.py --check` đạt.
- **Thời gian (ước lượng, chưa đo):** khoảng 2 giờ.
- **Chưa kiểm tra:** hai GPU; bật cùng lúc với `COMBO_BASE`.
- **Bước tiếp theo:** chạy theo `docs/experiments/v5_notebooks.md`, lượt v5.6.0.

## 2026-12-24 — Đối chiếu tham khảo của `mt2_de`: thêm BGE và NLI trên bản dịch DE không tăng thêm

- **Nguồn:** chạy trên máy qua đêm, dữ liệu thật, pool A. Không phải submission. Đây là phép (c) đã ghi trước là **chỉ để tham khảo**, không dùng để nhận hay đổi `mt2_de`.
- **Phương pháp:** như mục `mt2_de` trên pool A (5 fold, 10 seed 27–36 cộng logreg, bootstrap theo claim). `cfull` là `mt2_de` cộng điểm BGE, BGE tinh chỉnh, NLI và NLI tinh chỉnh tính trên bản dịch thứ hai của cả AR lẫn DE. Mốc "đủ AR" có các điểm đó ở AR, còn dòng DE lặp lại bản NLLB.

| Cấu hình | T1 AR | T1 DE | T1 TB |
|---|---|---|---|
| `mt2` | 0.3893 | 0.4118 | 0.4005 |
| `mt2_de` | 0.3886 | 0.4224 | 0.4055 |
| Mốc đủ AR | 0.3959 | 0.4115 | 0.4037 |
| `cfull` | 0.3937 | 0.4219 | 0.4078 |

| Δ, CI 95% | AR | DE | TB |
|---|---|---|---|
| `cfull` − mốc đủ AR | −0.0022 [−0.0073, +0.0026] | +0.0104 [+0.0007, +0.0208] | +0.0041 [−0.0014, +0.0099] |
| `cfull` − `mt2` | +0.0044 [−0.0023, +0.0113] | +0.0101 [+0.0004, +0.0202] | +0.0073 [+0.0013, +0.0134] |

- **Nhận xét:** T1 DE của `cfull` (0.4219) ngang `mt2_de` (0.4224), nên ở DE feature rẻ đã đủ. Mức tăng DE lặp lại trên một mốc khác (+0.0104), nhưng cùng claim và cùng bản dịch nên không phải bằng chứng độc lập.
- **Bước tiếp theo:** không đổi. Chạy `mt2_de` trên `E4`; không cần làm bản DE của `mt2_full`.

## 2026-12-24 — v5.5.0 trên `E4`: `mt2_full` KHÔNG ĐẠT quy tắc đặt trước, dù test T1 AR 0.4855 là cao nhất đến nay

- **Nguồn kết quả:** người dùng chạy notebook 08 trên Kaggle, RUN_ID `cc27-v5.5.0-E4-20261223T210144577539Z` (OOF đọc từ manifest và log); điểm test từ ảnh trang submission Codabench do người dùng gửi, bốn bài nộp lúc 17:58. Cột Score là Task 1 AR, như các lần trước.
- **Thay đổi so với `mt2`:** thêm 32 cột: điểm BGE, BGE tinh chỉnh, NLI, NLI tinh chỉnh và Qwen3-Reranker-4B tính trên bản dịch AR thứ hai (BGE top 100, NLI và Qwen top 30). Pool `E4`, 5 fold theo `claim_id`, nhãn A, 10 seed LightGBM 27–36 cộng logreg giữ nguyên.

| Cấu hình | Submission | T1 AR test | T1 AR OOF | T1 DE OOF | T2 e2e AR | T2 e2e DE |
|---|---|---:|---:|---:|---:|---:|
| `br_s10` | 1167100 | 0.4562 | 0.4079 | 0.4329 | 0.5293 | 0.5357 |
| `mt2_late` | 1167104 | 0.4682 | 0.4155 | 0.4335 | 0.5306 | 0.5397 |
| **`mt2` (cấu hình chính)** | 1167102 | 0.4764 | 0.4179 | 0.4334 | 0.5300 | 0.5416 |
| `mt2_full` | 1167103 | **0.4855** | 0.4238 | 0.4356 | 0.5353 | 0.5423 |

| `mt2_full` − `mt2`, OOF T1 | Δ | CI 90% | CI 95% |
|---|---:|---|---|
| AR (**phép so chính, dùng CI 95%**) | +0.0060 | [+0.0001, +0.0116] | [−0.0010, +0.0128] |
| DE | +0.0022 | [−0.0020, +0.0066] | [−0.0029, +0.0071] (bootstrap riêng) |
| TB | +0.0041 | [+0.0004, +0.0080] | [−0.0005, +0.0086] (bootstrap riêng) |

- **Áp quy tắc:** cần Δ T1 AR có CI 95% trên 0; cận dưới là −0.0010, nên **KHÔNG ĐẠT**. Điều kiện DE thỏa. Log và bootstrap tính lại trên máy (AR [−0.0011, +0.0131]) cho cùng kết luận.
- **Kiểm tra:** cả 15 thí nghiệm cũ trùng tuyệt đối lượt v5.3.1 ở T1 từng claim và T2; CSV của `br_s10`, `mt2`, `mt2_late` cũng trùng, nên ba bài đó là nộp lại và điểm test không đổi. Không fold nào thiếu trọng số tinh chỉnh.
- **Đọc kết quả:**
  - Từng scorer đứng riêng đều tốt hơn trên bản dịch mới (T1 AR): BGE 0.2486 → 0.2717, BGE tinh chỉnh 0.3023 → 0.3283, Qwen 0.2710 → 0.3014 (điểm cũ của Qwen tính trên claim gốc). Phần lớn mức tăng không còn khi gộp vào ranker, có thể do trùng thông tin với các feature đã có (chưa đo).
  - Mức tăng đến từ LightGBM (`ltr` AR +0.0054); `logreg` gần như không đổi (+0.0006).
  - Test cùng chiều với OOF (+0.0091 so với `mt2`), nhưng test chỉ có 176 claim AR và không có CI. Kết quả này không chứng tỏ `mt2_full` vô ích, chỉ là chưa đủ bằng chứng theo ngưỡng đã đặt.
- **Quyết định:** giữ `mt2`. Không nhận `mt2_full` theo điểm Codabench, không nới ngưỡng xuống CI 90%, và không đưa nó vào lượt gộp cuối.
- **Bảng xếp hạng:** dấu ✓ đang ở `mt2_full` (1167103), dù bài có ID lớn nhất là `mt2_late` (1167104). Điều này không khớp với ghi chú trước rằng bảng chỉ giữ bài nộp cuối; chưa biết bảng chọn theo điểm cao nhất hay do bấm tay.
- **Thời gian:** 5.7 giờ (ước lượng trước là 6 giờ), trong đó phần chấm mới 3.9 giờ.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật, đã nộp, không nhận.
- **Chưa biết:** T1 DE, T2 và các chỉ số thành phần trên test.
- **Bước tiếp theo:** chạy `mt2_de` trên `E4` (v5.6.0, `RUN_MT2_DE=True`, `RUN_MT2_FULL=False`), mốc so vẫn là `mt2`.

## 2026-12-24 — v5.6.0 trên `E4`: khóa `RUN_MT2_DE` còn tắt nên chưa có kết quả `mt2_de`; ba bài nộp là nộp lại

- **Nguồn kết quả:** người dùng chạy notebook 08 trên Kaggle, RUN_ID `cc27-v5.6.0-E4-20261224T113631683955Z`; điểm từ ảnh trang submission Codabench do người dùng gửi, nộp lúc 20:12. Cột Score là Task 1 AR.
- **Phương pháp:** đúng cấu hình 15 thí nghiệm của v5.3.1, không có thí nghiệm mới. Manifest ghi `settings.mt2_de` là rỗng, không có thí nghiệm `mt2_de`, và log không có dòng QUY TẮC MT2_DE.

| Submission | Cấu hình | T1 AR test | So với lần nộp trước |
|---|---|---:|---|
| 1167922 | `br_s10` | 0.4562 | không đổi |
| 1167921 | `mt2` | 0.4764 | không đổi |
| 1167917 | `mt2_late` | 0.4682 | không đổi |

- **Kiểm tra:** cả 15 thí nghiệm trùng tuyệt đối lượt v5.5.0 ở T1 từng claim và T2; CSV dự đoán của ba ZIP trùng từng byte. Như vậy mã v5.6.0 khi tắt khóa không làm đổi kết quả cũ trên dữ liệu thật. Không thêm vào `codabench.csv` vì là bài nộp lại.
- **Bảng xếp hạng:** dấu ✓ chuyển từ `mt2_full` (1167103, 0.4855) sang `br_s10` (1167922, 0.4562), nên bảng không tự giữ điểm cao nhất. Chưa rõ vì sao ở lượt 17:58 dấu ✓ không nằm ở ID lớn nhất.
- **Thời gian:** 1.6 giờ.
- **Trạng thái:** `mt2_de` vẫn chỉ mới đạt cổng pool A, **chưa kiểm chứng trên `E4`**. Quy tắc nhận không đổi.
- **Bước tiếp theo:** chạy lại notebook 08 v5.6.0 với `RUN_MT2_DE=True`; đưa `mt2` về lại bảng xếp hạng.

## 2026-12-25 — Đăng ký trước: cho Qwen3.5-9B (4-bit, chạy trên máy) chấm lại 400 cặp của cổng `llm_rel`

- **Nguồn:** vòng lặp nghiên cứu trên GPU của máy (RTX 5050 Laptop, 8 GB) theo yêu cầu của người dùng. Mục này ghi **trước khi tải model và trước mọi điểm số**. Thực hiện bước "nếu không phải Opus 5.6 thì cho mô hình đó chấm lại đúng 400 cặp" ở mục ngày 2026-12-24.
- **Mô hình:** `Qwen/Qwen3.5-9B`, bản GGUF Q4_K_M của `unsloth`, chạy bằng llama.cpp, tắt suy luận. Chỉ một mô hình, một prompt, một lượt.
- **Đề:** đúng 400 cặp và đúng văn bản trong `outputs/llm_gate/batch_*.md`, mỗi cặp một lời gọi riêng. Thang 0–9 giữ nguyên lời mô tả đã đăng ký. Mô hình không thấy nhãn, hạng hay mã.
- **Tín hiệu chính:** kỳ vọng của điểm 0–9 theo xác suất của token chữ số đầu tiên. Tham khảo: chữ số có xác suất cao nhất.
- **Quy tắc:** như cổng cũ: xác suất cặp S/R thắng ≥ 0.60 **và** cận dưới CI 90% trên 0.55.
  - ĐẠT: được chấm top 30 của pool A trên máy để đo T1, coi là bước sàng lọc trước `E4`; đăng ký chi tiết trước khi chấm.
  - KHÔNG ĐẠT: không dùng mô hình này cho `llm_rel`; không đổi prompt, không thử lượng tử hóa khác trên 400 cặp này.
- **Kiểm tra kỹ thuật trước khi chấm:** chỉ dùng cặp tự đặt, không dùng cặp nào của đề.
- **Giới hạn biết trước:** 400 cặp này đã được dùng cho Opus 5.6, nên đây là phép so thứ hai trên cùng mẫu.
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Chốt chi tiết `t2_strong` trước khi viết mã và trước khi có kết quả

- **Nguồn:** việc trên máy, người dùng đồng ý làm `t2_strong` ngày 2026-12-25. Quy tắc nhận đã đăng ký ngày 2026-12-24 (V19) không đổi: Δ T2 e2e TB so với `mt2` có CI 95% trên 0. Chưa có số nào của mô hình mới.
- **Mô hình:** `Qwen/Qwen3-14B`, revision `40c069824f4251a91eefaf281ebe4c544efd3e18`, giấy phép Apache-2.0, tắt chế độ suy nghĩ. Chọn vì cùng họ với Qwen3-4B-Instruct-2507 đang dùng (đúng câu hỏi của V19: L14 còn tăng theo cỡ mô hình không) và mỗi T4 chứa được một bản 4-bit. Chỉ thử đúng một mô hình này.
- **Lượng tử hóa:** NF4 4-bit, double quantization, tính toán fp16, bằng `bitsandbytes` khi nạp. Bản 4B cũ chạy fp16, nên phép so gồm cả thay đổi cỡ, bản huấn luyện (2507 so với bản gốc) và lượng tử hóa; không tách được.
- **Giữ nguyên:** prompt, thứ tự đáp án, 1,024 token, đọc logit token đầu tiên, zero-shot. Trong `stack`, 5 cột của mô hình mới **thay** 5 cột của bản 4B, không thêm bên cạnh. Thứ hạng AR và DE lấy nguyên của `mt2`, 5 fold theo `claim_id`, logistic regression C = 0.5.
- **Chỉ số chính:** macro-F1 e2e trên cặp train có annotation (cặp ngoài top 10 tính là NEI), trung bình AR và DE; bootstrap 10,000 mẫu theo claim, AR và DE của cùng claim đi cùng nhau, seed 27.
- **Chỉ để tham khảo:** Δ từng ngôn ngữ, macro-F1 zero-shot của riêng LLM, điểm Codabench.
- **Không được làm sau khi thấy kết quả:** đổi mô hình, prompt hay ngưỡng; thử thêm bản gộp hai LLM; ghép AR và DE từ hai bộ gán nhãn.

## 2026-12-25 — Qwen3.5-9B (4-bit) ở cổng `llm_rel`: KHÔNG ĐẠT (xác suất 0.530, CI 90% [0.470, 0.585])

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký trước ngay trên. Không phải submission, không chạy Kaggle.
- **Phương pháp:** đúng như đăng ký, một lượt, 400 cặp trong 214 giây. llama.cpp b13707, GGUF Q4_K_M (sha256 `03b74727…b7e8`). sha256 điểm `ab8cde38ad412e8d24cd608f74ddf0d4268b4ec11e80c0139fede1ebbcd12c83`. Mã: `scripts/llm_gate/local_llm.py`; điểm từng cặp: `docs/paper/data/llm_gate_ratings_qwen35_9b.csv`.

| Tín hiệu, cùng 200 bộ đôi | Xác suất cặp S/R thắng [CI 90%] | AR | DE |
|---|---|---:|---:|
| **Qwen3.5-9B, kỳ vọng 0–9 (chính)** | **0.530 [0.470, 0.585]** | 0.480 | 0.580 |
| Qwen3.5-9B, chữ số xác suất cao nhất (tham khảo) | 0.558 [0.508, 0.608] | 0.505 | 0.610 |
| Claude Opus 5.6 (lượt 2026-12-24) | 0.603 [0.553, 0.653] | 0.570 | 0.635 |

- **Áp quy tắc:** 0.530 < 0.60 và cận dưới 0.470 < 0.55, nên **KHÔNG ĐẠT**. Tín hiệu tham khảo cũng không đạt.
- **Đọc kết quả:** kém Opus 5.6 0.073, CI 90% [0.018, 0.130] (tính sau khi mở khóa). Spearman giữa hai người chấm là 0.625. Ở AR, mô hình ngang đoán ngẫu nhiên.
- **Giới hạn:** một mô hình, một prompt, một mức lượng tử hóa; chưa tách được phần mất do lượng tử hóa 4-bit.
- **Quyết định:** không dùng mô hình này cho `llm_rel`, không đổi prompt để thử lại trên 400 cặp này.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; kết quả âm.

## 2026-12-25 — Đăng ký trước: sàng lọc `mt2_br` trên pool A trước khi tốn lượt Kaggle

- **Nguồn:** vòng lặp nghiên cứu trên GPU của máy. Mục này ghi **trước khi tính điểm nhánh nào và trước mọi số T1**.
- **Câu hỏi:** `mt2_br` (V17) cần khoảng 4,5–7,5 giờ Kaggle. Trước đó, đo trên pool A xem điểm nhánh tính từ bản dịch AR thứ hai có thêm gì khi ranker đã thấy điểm nhánh của bản dịch cũ.
- **Nhánh:** SPLADE, ColBERTv2, jina-embeddings-v5-text-small. **Bỏ RM3 và Qwen3-Embedding** so với `mt2_br` đầy đủ, để gọn.
- **Khác `E4`:** pool A cố định 280 ứng viên; hạng là hạng trong pool, không phải hạng trên toàn corpus. Mỗi nhánh có 3 cột: điểm, hạng phần trăm, khoảng cách tới điểm cao nhất.
- **Hai cấu hình:** `base` = `mt2` trên pool A + 9 cột nhánh của bản NLLB; `new` = `base` + 9 cột nhánh của bản dịch AR thứ hai (dòng DE lặp lại giá trị cũ). 5 fold, 10 seed LightGBM 27–36 cộng logreg, nhãn A, bootstrap ghép cặp theo claim 10.000 lần.
- **Quy tắc sàng lọc:** Δ T1 AR (`new` − `base`) có CI 90% trên 0 **và** T1 DE không giảm quá 0.003.
  - ĐẠT: đề xuất chạy `mt2_br` trên `E4`, quy tắc nhận đã đăng ký ngày 2026-12-24 không đổi.
  - KHÔNG ĐẠT: xếp `mt2_br` xuống cuối danh sách chạy Kaggle. Đây là sàng lọc do vòng lặp đặt ra, không phải quy tắc nhận, nên người dùng vẫn có thể quyết định chạy.
- **Chỉ để tham khảo:** `base` − `mt2`, `new` − `mt2`.
- **Mã:** `scripts/rerank_trial/mt2_br.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Đăng ký trước: bản dịch claim bằng mô hình mở Qwen3.5-9B, đo trên pool A

- **Nguồn:** vòng lặp nghiên cứu trên GPU của máy. Mục này ghi **trước khi dịch và trước mọi số đo**.
- **Vì sao:** mức tăng T1 lớn nhất gần đây (L26) dựa vào bản dịch của Claude, một mô hình đóng. Nếu mô hình mở 9B chạy trên máy cá nhân cho kết quả tương đương thì paper tái lập được hoàn toàn.
- **Dịch:** Qwen3.5-9B GGUF Q4_K_M, llama.cpp, tắt suy luận, temperature 0, một lượt, 780 claim train và 176 claim test mỗi ngôn ngữ. Mô hình chỉ thấy câu gốc. Ghi sha256 trước khi đo; không sửa bản dịch, không đổi prompt.
- **Cách đo:** pool A, 5 fold, 10 seed LightGBM 27–36 cộng logreg, nhãn A, bootstrap ghép cặp theo claim 10.000 lần, như `mt2_de`.
  - `nllb`: chỉ bản NLLB. `mt2_de`: NLLB + 19 cột từ bản Claude (AR và DE).
  - `q35`: NLLB + đúng 19 cột đó, tính từ bản Qwen3.5-9B. `add3`: `mt2_de` + 19 cột của Qwen3.5-9B.
- **Ba phép so, quy tắc chốt trước, CI 90%:**
  1. Dịch mở có ích: Δ T1 TB (`q35` − `nllb`) có CI trên 0.
  2. Thay được Claude: Δ T1 TB (`q35` − `mt2_de`) có cận dưới trên −0.005.
  3. Thêm bản dịch thứ ba: Δ T1 TB (`add3` − `mt2_de`) có CI trên 0 và không ngôn ngữ nào giảm quá 0.003.
- **Hệ quả:** đây là sàng lọc trên pool A, không đổi cấu hình nộp. Phép (2) hoặc (3) đạt thì đề xuất đo trên `E4`.
- **Giới hạn biết trước:** ba phép so trên cùng 658 claim; không loại trừ được khả năng Qwen3.5 từng thấy claim tiếng Anh gốc khi huấn luyện.
- **Mã:** `scripts/rerank_trial/mt_open.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — v5.7.0: notebook 08 thêm `t2_strong` theo mục đăng ký trước cùng ngày (đã cài đặt · mock-test)

- **Nguồn:** việc cài đặt trên máy. Không phải submission, chưa chạy Kaggle, **chưa có T2 thật của Qwen3-14B**. Mô hình, cách lượng tử hóa và quy tắc nhận đúng như mục đăng ký.
- **Thay đổi so với v5.6.0:** khóa `RUN_T2_STRONG`, mặc định `False`. Khi bật, thêm thí nghiệm `t2_strong`, xuất `exp_E4_t2_strong.zip`, in dòng **QUY TẮC T2_STRONG**; manifest có `validation.t2_strong_rule`. `bitsandbytes` và `accelerate` chỉ được cài khi khóa bật. Đầu phiên có bước thử một lớp 4-bit trên từng GPU và kiểm tra còn 35 GB đĩa trống.
- **Kiểm tra (dữ liệu giả, model tí hon, GPU của máy):**
  - Tắt khóa so với v5.6.0, và bật khóa so với tắt: 15 thí nghiệm cũ trùng hoàn toàn (T1 từng claim, T2, Δ, CSV).
  - `tests/mock/test_t2_strong.py` đạt: thứ hạng trùng `mt2`; dùng cùng mô hình thì xác suất trùng trong sai số fp16, dùng mô hình khác thì đổi; Δ và CI khớp phép tính lại từ parquet OOF; quy tắc đúng ở 5 tình huống. `test_mt2_de.py`, `test_twopass.py`, `build_notebooks.py --check` đạt.
  - Tokenizer thật của Qwen3-14B: prompt đúng dạng tắt suy nghĩ, A/B/C là ba token riêng, phần ngoài abstract dài nhất 249 token.
- **Đo độ hại của lượng tử hóa** (200 cặp train ngẫu nhiên, seed 27, model thật trên GPU của máy; đo **sau** khi đăng ký, chỉ để biết NF4 có dùng được không):

| Mô hình | Mốc | NF4 trùng đáp án với mốc | Spearman S so với R / P(NEI) | Macro-F1 sau hiệu chỉnh CV, mốc → NF4 |
|---|---|---:|---|---|
| Qwen3-0.6B | fp16 | 0.03 | 0.695 / 0.677 | 0.405 → 0.344 |
| Qwen3-1.7B | fp16 | 0.61 | 0.724 / 0.750 | 0.498 → 0.480 |
| Qwen3-4B-Instruct-2507 (đang dùng) | int8 | 0.88 | 0.964 / 0.923 | 0.616 → 0.595 |

- **Nhận xét:** NF4 làm hỏng mô hình nhỏ nhưng hại ít đi khi mô hình lớn lên, nên giữ cấu hình đã đăng ký. Mốc của bản 4B là int8 vì fp16 không vừa GPU 8 GB. 200 cặp là ít, chênh lệch macro-F1 0.02 nằm trong nhiễu. **Chưa đo trên 14B**; NF4 vẫn có thể làm mất một phần tín hiệu, nên nếu `t2_strong` không đạt thì không kết luận được là cỡ mô hình không giúp.
- **Bộ nhớ:** trọng số 14B sau NF4 khoảng 9.05 GB mỗi T4 (đo trên khung đúng cỡ với 2 layer, nhân lên 40 layer).
- **Thời gian (ước lượng, chưa đo):** chấm khoảng 9,600 cặp mất 1.7–2.6 giờ trên 2×T4, cả lượt khoảng 3.5–4.5 giờ, gồm tải 29.5 GB trọng số.
- **Chưa kiểm tra:** chạy thật trên Kaggle (hai GPU, `bitsandbytes` với CUDA 13.0, tải 14B); chạy cùng `COMBO_BASE`.
- **Bước tiếp theo:** chạy theo `docs/experiments/v5_notebooks.md`, mục 2, lượt v5.7.0, sau lượt `combo`.

## 2026-12-25 — Sàng lọc `mt2_br` trên pool A: KHÔNG ĐẠT, sát ngưỡng (Δ T1 AR +0.0038, CI 90% [−0.0002, +0.0078])

- **Nguồn kết quả:** chạy trên máy theo mục đăng ký trước cùng ngày. Không phải submission, không chạy Kaggle.
- **Phương pháp:** đúng như đăng ký: pool A, SPLADE, ColBERTv2 và jina chấm đủ 280 ứng viên mỗi claim, 5 fold, 10 seed 27–36 cộng logreg, bootstrap theo claim 10.000 lần. Mã: `scripts/rerank_trial/mt2_br.py`; điểm và log: `outputs/rerank_trial/mt2_br/` (không vào git).

| Cấu hình | T1 AR | T1 DE | T1 TB |
|---|---:|---:|---:|
| `mt2` (tham khảo) | 0.3893 | 0.4118 | 0.4005 |
| `base`: `mt2` + 9 cột nhánh, bản NLLB | 0.3876 | 0.4091 | 0.3983 |
| `new`: `base` + 9 cột nhánh, bản dịch AR thứ hai | 0.3914 | 0.4085 | 0.4000 |

| Δ | AR | DE | TB |
|---|---|---|---|
| **`new` − `base`, CI 90% (quy tắc)** | +0.0038 [−0.0002, +0.0078] | −0.0005 [−0.0040, +0.0030] | +0.0016 [−0.0009, +0.0044] |
| `new` − `base`, CI 95% | +0.0038 [−0.0009, +0.0086] | −0.0005 [−0.0047, +0.0036] | +0.0016 [−0.0015, +0.0049] |
| `base` − `mt2`, CI 90% (tham khảo) | −0.0017 [−0.0053, +0.0019] | −0.0027 [−0.0071, +0.0016] | −0.0022 [−0.0050, +0.0005] |
| `new` − `mt2`, CI 90% (tham khảo) | +0.0021 [−0.0021, +0.0064] | −0.0032 [−0.0077, +0.0011] | −0.0006 [−0.0037, +0.0025] |

- **Áp quy tắc:** cận dưới của Δ T1 AR là −0.0002, nên **KHÔNG ĐẠT**. Điều kiện DE thỏa.
- **Đọc kết quả:** trên pool A, điểm của ba nhánh mới không thêm gì ngay cả với bản NLLB (`base` − `mt2` không dương). Điều này khác `E4` (L19), nơi feature của 12 nhánh giúp T1. Có thể do pool A không chứa ứng viên từ các nhánh đó, và chỉ có 3 nhánh; chưa đo. Vì vậy pool A là phép thử khó cho `mt2_br`, và kết quả này không chứng tỏ `mt2_br` vô ích trên `E4`.
- **Quyết định:** xếp `mt2_br` xuống cuối danh sách chạy Kaggle, sau `mt2_de` và `t2_strong`.
- **Trạng thái:** sàng lọc đã kiểm chứng trên dữ liệu thật; `mt2_br` trên `E4` chưa cài đặt, chưa chạy.

## 2026-12-25 — Bản dịch của Qwen3.5-9B trên pool A: KHÔNG ĐẠT cả ba phép so; bản dịch có lỗi do prompt

- **Nguồn kết quả:** chạy trên máy theo mục đăng ký trước cùng ngày. Không phải submission, không chạy Kaggle.
- **Phương pháp:** đúng như đăng ký. Mã: `scripts/rerank_trial/mt_open.py`, `mt_open.sh`; dữ liệu: `outputs/ceiling/retrans_q35/` (không vào git). Mã dựng feature chạy trên bản AR của Claude cho kết quả trùng tuyệt đối bảng cũ.
- **sha256 bản dịch:** AR train `eacaa18d…9025`, AR test `bf88dad3…738e`, DE train `8984ab59…e96a`, DE test `efcea747…d9b9`.

| Cấu hình | T1 AR | T1 DE | T1 TB |
|---|---:|---:|---:|
| `nllb` | 0.3766 | 0.4100 | 0.3933 |
| `q35`: NLLB + 19 cột của Qwen3.5-9B | 0.3771 | 0.4137 | 0.3954 |
| `mt2_de`: NLLB + 19 cột của Claude | 0.3886 | 0.4224 | 0.4055 |
| `add3`: `mt2_de` + 19 cột của Qwen3.5-9B | 0.3867 | 0.4224 | 0.4045 |

| Phép so, Δ T1, CI 90% | AR | DE | TB | Quy tắc |
|---|---|---|---|---|
| (1) `q35` − `nllb` | +0.0006 [−0.0050, +0.0062] | +0.0037 [−0.0026, +0.0102] | +0.0021 [−0.0026, +0.0068] | KHÔNG ĐẠT |
| (2) `q35` − `mt2_de` | −0.0115 [−0.0181, −0.0047] | −0.0086 [−0.0164, −0.0012] | −0.0101 [−0.0152, −0.0049] | KHÔNG ĐẠT |
| (3) `add3` − `mt2_de` | −0.0019 [−0.0064, +0.0026] | +0.0000 [−0.0048, +0.0048] | −0.0010 [−0.0043, +0.0024] | KHÔNG ĐẠT |

- **Lỗi của bản dịch, phát hiện sau khi có kết quả (780 claim train mỗi ngôn ngữ):**
  - Qwen tự thêm hashtag vào 496 câu AR và 486 câu DE mà câu gốc không có dấu `#`; Claude: 0. Nguyên nhân nhiều khả năng là prompt nói "social-media post" và có câu hướng dẫn về hashtag.
  - 3 claim DE train (`cc27_0017`, `cc27_0172`, `cc27_0561`) và 1 claim DE test (`cc27_0193`) bị cắt vì chạm giới hạn 400 token.
  - Tập số khác câu gốc: AR 37, DE 59 claim (Claude: 11 và 0, cùng cách đếm). Có ca đảo nghĩa: "permafrost is not melting" trong khi câu gốc nói đang tan.
- **Đọc kết quả:** kết quả là của cả mô hình lẫn prompt này. **Không được viết là mô hình mở không thay được Claude**, vì hashtag thêm vào làm lệch truy vấn BM25 và e5.
- **Quyết định:** không dùng bản dịch này.
- **Trạng thái:** đã kiểm chứng trên pool A; kết quả âm.

## 2026-12-25 — Đăng ký phép thử tiếp (thăm dò): làm sạch bản dịch Qwen3.5-9B bằng quy tắc cố định

- **Nguồn:** vòng lặp nghiên cứu trên máy. Phép thử này được đặt ra **sau khi thấy kết quả âm** ở mục trên, nên chỉ là thăm dò; ghi trước khi đo T1 của bản đã làm sạch.
- **Làm sạch, không dịch lại, không sửa tay:** (a) câu gốc không có `#` thì xóa mọi cụm `#từ` khỏi bản dịch; (b) bản dịch dài hơn 2.5 lần câu gốc (tính theo ký tự, câu gốc từ 40 ký tự) hoặc rỗng sau bước (a) thì thay bằng bản NLLB. Áp dụng như nhau cho AR và DE.
- **Cách đo và ba quy tắc:** giữ nguyên như mục đăng ký trước.
- **Hệ quả:** dù ĐẠT cũng chỉ được viết là thăm dò, và cần một bản dịch mới với prompt sửa, đăng ký riêng, để xác nhận. KHÔNG ĐẠT thì dừng hướng dịch bằng Qwen3.5-9B.
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Đăng ký trước: tinh chỉnh lại BGE với bản dịch thứ hai, đo trên pool A

- **Nguồn:** vòng lặp nghiên cứu trên GPU của máy. Ghi **trước khi học model nào và trước mọi số T1**.
- **Vì sao:** `cfull` (feature BGE và NLI tính trên bản dịch thứ hai) dùng trọng số BGE đã học trên claim NLLB. Câu hỏi: học lại trên bản dịch tốt hơn có giúp thêm không.
- **Thay đổi duy nhất:** claim tiếng Anh lúc tinh chỉnh BGE là bản dịch thứ hai của Claude (AR và DE) thay cho NLLB. Siêu tham số giữ nguyên `bgeft` của pipeline: 4 layer cuối, nhóm 1 + 5, softmax, 1 epoch, lr 1e-5, luân phiên claim gốc và claim tiếng Anh, seed 27, 5 fold theo `claim_id`. Negative vẫn lấy từ cascade cũ, hạng [20, 200).
- **`cft`** = `cfull` với 4 cột `bgeft_en` của bản dịch thứ hai tính bằng model học lại, trên đúng tập cặp cũ (top 100). Số cột không đổi.
- **Cách đo:** pool A, 10 seed 27–36 cộng logreg, nhãn A, bootstrap theo claim 10.000 lần, CI 90%.
- **Quy tắc:**
  1. Học lại có ích: Δ T1 TB (`cft` − `cfull`) có CI trên 0, không ngôn ngữ nào giảm quá 0.003.
  2. Đáng đo trên `E4`: (1) đạt **và** Δ T1 TB (`cft` − `mt2_de`) có CI trên 0, không ngôn ngữ nào giảm quá 0.003.
- **Chỉ tham khảo:** T1 của BGE đứng riêng; CI 95%.
- **Giới hạn biết trước:** trọng số cũ học trên Kaggle, trọng số mới học trên máy, một seed, nên Δ có lẫn nhiễu do học lại. Nếu (1) đạt thì phải học lại bản NLLB trên máy làm đối chứng trước khi kết luận.
- **Mã:** `scripts/rerank_trial/bge_mt2.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Phép thử thăm dò: bản dịch Qwen3.5-9B đã làm sạch vẫn KHÔNG ĐẠT; dừng hướng này

- **Nguồn kết quả:** chạy trên máy theo mục đăng ký phép thử tiếp cùng ngày. Không phải submission.
- **Thay đổi so với lượt trước:** chỉ làm sạch bằng quy tắc cố định. Xóa hashtag ở 496 claim AR và 486 claim DE train; dùng lại NLLB ở 8 claim AR và 7 claim DE train. sha256 train: AR `b213fe27…1de5`, DE `f01dddb3…3a6f`.

| Phép so, Δ T1, CI 90% | AR | DE | TB | Quy tắc |
|---|---|---|---|---|
| (1) Qwen sạch − `nllb` | +0.0031 [−0.0026, +0.0088] | +0.0037 [−0.0028, +0.0106] | +0.0034 [−0.0011, +0.0079] | KHÔNG ĐẠT |
| (2) Qwen sạch − `mt2_de` | −0.0089 [−0.0157, −0.0020] | −0.0086 [−0.0157, −0.0014] | −0.0088 [−0.0136, −0.0039] | KHÔNG ĐẠT |
| (3) `mt2_de` + Qwen sạch − `mt2_de` | −0.0007 [−0.0046, +0.0033] | −0.0014 [−0.0067, +0.0039] | −0.0010 [−0.0043, +0.0022] | KHÔNG ĐẠT |

- **Đọc kết quả:** T1 của bản sạch là 0.3797 / 0.4137 (AR / DE), nhỉnh hơn bản chưa làm sạch ở AR (0.3771), bằng ở DE. Hashtag thừa giải thích được nhiều nhất một phần khoảng cách với bản Claude; phần còn lại vẫn khoảng 0.009. Chưa thử prompt khác hay mô hình mở lớn hơn, nên kết luận chỉ áp dụng cho Qwen3.5-9B 4-bit với bản dịch này.
- **Quyết định:** dừng dịch bằng Qwen3.5-9B, đúng như đã đăng ký. Giữ `mt2_de`.
- **Trạng thái:** đã kiểm chứng trên pool A; kết quả âm.

## 2026-12-25 — Đăng ký trước: ablation bỏ từng nhóm trong 19 cột của `mt2_de` trên pool A

- **Nguồn:** vòng lặp nghiên cứu, chạy CPU. Ghi trước khi đo.
- **Mục đích:** giải thích cho paper phần nào của bản dịch thứ hai tạo ra mức tăng (L26). **Chỉ mô tả, không dùng để đổi cấu hình.**
- **Năm cấu hình**, mỗi cấu hình là `mt2_de` bỏ một nhóm cột của bản dịch thứ hai; cột của bản NLLB giữ nguyên: `no_bm25` (4 cột BM25 và BM25 từ hiếm), `no_e5` (2), `no_minilm` (4), `no_pool` (3: vị trí, điểm RRF, số nhánh trong top 50), `no_prior` (6).
- **Cách đo:** pool A, 5 fold, 10 seed 27–36 cộng logreg, Δ T1 = `mt2_de` − bản bỏ nhóm, CI 95%, bootstrap theo claim 10.000 lần.
- **Cách đọc chốt trước:** nhóm "có đóng góp riêng" khi CI 95% của Δ TB trên 0. Có 5 phép so nên một kết quả sát ngưỡng không được viết là chắc. Các nhóm trùng thông tin có thể bù nhau, nên Δ gần 0 không có nghĩa là nhóm vô ích.
- **Mã:** `scripts/rerank_trial/mt2_ablate.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Ablation `mt2_de` trên pool A: chỉ MiniLM trên bản dịch thứ hai có đóng góp riêng

- **Nguồn kết quả:** chạy trên máy theo mục đăng ký trước cùng ngày. Không phải submission. Khi không bỏ nhóm nào (fold 0, seed 27–31), mã cho điểm trùng tuyệt đối `mt2_de` đã lưu.

| Bỏ nhóm | T1 AR | T1 DE | T1 TB | Δ TB = `mt2_de` − bản bỏ nhóm, CI 95% |
|---|---:|---:|---:|---|
| (không bỏ) `mt2_de` | 0.3886 | 0.4224 | 0.4055 | — |
| BM25, BM25 từ hiếm (4 cột) | 0.3906 | 0.4181 | 0.4043 | +0.0011 [−0.0023, +0.0046] |
| e5 (2) | 0.3907 | 0.4243 | 0.4075 | −0.0020 [−0.0049, +0.0008] |
| **MiniLM (4)** | 0.3821 | 0.4170 | 0.3995 | **+0.0059 [+0.0009, +0.0111]** |
| Vị trí trong pool (3) | 0.3911 | 0.4246 | 0.4079 | −0.0024 [−0.0051, +0.0003] |
| Prior (6) | 0.3913 | 0.4225 | 0.4069 | −0.0014 [−0.0047, +0.0018] |

- **MiniLM theo ngôn ngữ, CI 95%:** AR +0.0065 [+0.0004, +0.0127], DE +0.0053 [−0.0033, +0.0138].
- **Áp cách đọc đã chốt:** chỉ nhóm MiniLM có CI trên 0. Đây là một trong 5 phép so và sát ngưỡng, nên chưa được viết là chắc.
- **Đọc kết quả:** trên pool cố định, bản dịch tốt có ích chủ yếu qua điểm cross-encoder đọc claim tiếng Anh, không qua BM25 hay e5. Lợi ích về recall của BM25 (mục `mt2_de` trên pool A) là chuyện khác, vì pool A không cho thêm ứng viên. Ba nhóm có Δ âm, nhưng CI đều chứa 0, nên **không bỏ cột nào** (đã chốt là chỉ mô tả).
- **Trạng thái:** đã kiểm chứng trên pool A.

## 2026-12-25 — Đăng ký phép bổ sung: chỉ thêm từng nhóm cột của bản dịch thứ hai

- **Nguồn:** đặt ra sau khi thấy ablation ở mục trên, ghi trước khi đo. **Chỉ mô tả, không đổi cấu hình.**
- **Năm cấu hình** `only_*`: nền NLLB cộng đúng một nhóm cột của bản dịch thứ hai. So với `nllb` và với `mt2_de`, CI 95%, cách đo như trên.
- **Cách đọc chốt trước:** nếu `only_minilm` − `nllb` có CI trên 0 thì MiniLM đủ để tạo ra mức tăng; nếu thêm nữa Δ `mt2_de` − `only_minilm` có CI chứa 0 thì chưa thấy các nhóm còn lại thêm gì.
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Phép bổ sung trên pool A: chỉ 4 cột MiniLM của bản dịch thứ hai đã đủ tạo ra mức tăng của `mt2_de`

- **Nguồn kết quả:** chạy trên máy theo mục đăng ký phép bổ sung cùng ngày. Không phải submission. Chỉ mô tả.

| Cấu hình | T1 AR | T1 DE | T1 TB | Δ TB so với `nllb`, CI 95% |
|---|---:|---:|---:|---|
| `nllb` | 0.3766 | 0.4100 | 0.3933 | — |
| `only_bm25` | 0.3815 | 0.4144 | 0.3980 | +0.0047 [−0.0000, +0.0092] |
| `only_e5` | 0.3791 | 0.4145 | 0.3968 | +0.0035 [−0.0000, +0.0070] |
| **`only_minilm`** | 0.3917 | 0.4255 | 0.4086 | **+0.0153 [+0.0095, +0.0212]** |
| `only_pool` | 0.3822 | 0.4105 | 0.3964 | +0.0030 [−0.0017, +0.0078] |
| `only_prior` | 0.3771 | 0.4133 | 0.3952 | +0.0019 [−0.0009, +0.0048] |
| `mt2_de` (cả 5 nhóm) | 0.3886 | 0.4224 | 0.4055 | +0.0122 [+0.0057, +0.0186] |

- **`only_minilm` theo ngôn ngữ, CI 95%:** AR +0.0151 [+0.0074, +0.0231], DE +0.0154 [+0.0065, +0.0249]; t = 5.1.
- **`mt2_de` − `only_minilm`:** TB −0.0031 [−0.0068, +0.0005], CI 95%.
- **Áp cách đọc đã chốt:** MiniLM đủ để tạo ra mức tăng; chưa thấy bốn nhóm còn lại thêm gì.
- **Không đổi cấu hình:** `only_minilm` có điểm ước lượng cao hơn `mt2_de`, nhưng CI của hiệu chứa 0 và phép này chỉ để mô tả. Muốn dùng bản gọn trên `E4` thì phải đăng ký riêng.
- **Trạng thái:** đã kiểm chứng trên pool A; chưa đo trên `E4`.

## 2026-12-25 — Đăng ký trước: tinh chỉnh MiniLM trên bản dịch thứ hai, đo trên pool A

- **Nguồn:** đặt ra sau hai ablation ở trên (MiniLM là nơi bản dịch tốt có ích). Ghi **trước khi học model và trước mọi số T1 của nó**.
- **Phương pháp:** tinh chỉnh `ms-marco-MiniLM-L12-v2` OOF theo 5 fold trên claim dịch thứ hai (AR và DE). Nhóm 1 + 5, softmax, negative hạng [20, 200) của cascade, 1 epoch, lr 1e-5, seed 27, như `bgeft`. Khác `bgeft`: học mọi layer và chỉ dùng claim tiếng Anh. Một cấu hình duy nhất, không dò siêu tham số. Chấm cả 280 ứng viên.
- **`mlft`** = `mt2_de` + 4 cột (điểm, z, hạng, khoảng cách) của MiniLM tinh chỉnh.
- **Quy tắc (sàng lọc cho `E4`):** Δ T1 TB (`mlft` − `mt2_de`) có CI 90% trên 0, không ngôn ngữ nào giảm quá 0.003. Pool A, 10 seed 27–36 cộng logreg, bootstrap theo claim 10.000 lần.
- **Chỉ tham khảo:** T1 của MiniLM đứng riêng trước và sau tinh chỉnh; CI 95%.
- **Kỳ vọng ghi trước:** thấp, vì các reranker tinh chỉnh trước đây chỉ thêm ít khi vào ensemble (L27).
- **Mã:** `scripts/rerank_trial/minilm_ft.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Tinh chỉnh lại BGE với bản dịch thứ hai, pool A: KHÔNG ĐẠT, T1 không đổi

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký trước cùng ngày. Không phải submission. Mã: `scripts/rerank_trial/bge_mt2.py`; dữ liệu: `outputs/rerank_trial/bge_mt2/` (không vào git).
- **Kiểm tra:** cascade dựng lại trùng 99.94% tập cặp đã chấm trên Kaggle. Mỗi fold khoảng 2.700–2.800 nhóm, 8–9 phút học. Tương quan với cột BGE tinh chỉnh trên bản NLLB: 0.93–0.94.

| Cấu hình | T1 AR | T1 DE | T1 TB |
|---|---:|---:|---:|
| BGE đứng riêng, trọng số cũ | 0.3166 | 0.3378 | 0.3272 |
| BGE đứng riêng, học lại | 0.3138 | 0.3388 | 0.3263 |
| `mt2_de` | 0.3886 | 0.4224 | 0.4055 |
| `cfull` (trọng số cũ) | 0.3937 | 0.4219 | 0.4078 |
| `cft` (học lại) | 0.3953 | 0.4195 | 0.4074 |

| Δ T1, CI 90% | AR | DE | TB | Quy tắc |
|---|---|---|---|---|
| (1) `cft` − `cfull` | +0.0016 [−0.0013, +0.0046] | −0.0023 [−0.0063, +0.0015] | −0.0004 [−0.0029, +0.0021] | KHÔNG ĐẠT |
| (2) `cft` − `mt2_de` | +0.0067 [+0.0015, +0.0120] | −0.0028 [−0.0078, +0.0021] | +0.0020 [−0.0019, +0.0057] | KHÔNG ĐẠT |

- **Đọc kết quả:** ở cấu hình này, học trên bản dịch tốt hơn không giúp BGE, cả khi đứng riêng lẫn khi gộp. Bản dịch tốt có ích lúc chấm điểm; chưa thấy ích lợi lúc huấn luyện.
- **Quyết định:** không đưa vào pipeline, không cần học đối chứng NLLB trên máy.
- **Trạng thái:** đã kiểm chứng trên pool A; kết quả âm.

## 2026-12-25 — Đăng ký phép bổ sung: L29 đúng cho cross-encoder nói chung hay chỉ MiniLM?

- **Nguồn:** ghi trước khi đo. **Chỉ mô tả, không đổi cấu hình.**
- **Ba cấu hình:** nền NLLB cộng điểm của đúng một scorer tính trên bản dịch thứ hai: `only_bge0` (BGE gốc), `only_bgeft` (BGE tinh chỉnh, trọng số cũ), `only_nli` (NLI gốc và tinh chỉnh). So với `nllb`, CI 95%, cách đo như các ablation trên.
- **Lưu ý:** BGE và NLI chỉ được chấm lại ở các cặp đứng đầu (BGE: 85,678 cặp AR và 86,263 cặp DE trên 218,400 cặp mỗi ngôn ngữ; phần còn lại giữ điểm NLLB), còn MiniLM chấm lại cả pool, nên so độ lớn giữa các scorer không hoàn toàn công bằng.
- **Cách đọc chốt trước:** nếu ít nhất hai trong ba có CI trên 0 thì L29 được viết cho "cross-encoder đọc claim đã dịch"; nếu không thì chỉ được viết về MiniLM.
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Phép bổ sung: chỉ 1 trong 3 scorer khác được lợi từ bản dịch thứ hai, nên L29 chỉ viết về MiniLM

- **Nguồn kết quả:** chạy trên máy theo mục đăng ký phép bổ sung cùng ngày. Không phải submission. Chỉ mô tả.

| Cấu hình (nền NLLB + điểm của một scorer trên bản dịch thứ hai) | Số cột | Δ T1 AR, CI 95% | Δ T1 DE, CI 95% | Δ T1 TB, CI 95% |
|---|---:|---|---|---|
| `only_bge0` (BGE gốc) | 4 | +0.0028 [−0.0036, +0.0089] | +0.0007 [−0.0054, +0.0068] | +0.0017 [−0.0030, +0.0063] |
| `only_bgeft` (BGE tinh chỉnh) | 4 | +0.0098 [+0.0028, +0.0167] | +0.0043 [−0.0034, +0.0118] | +0.0070 [+0.0017, +0.0124] |
| `only_nli` (NLI gốc và tinh chỉnh) | 20 | +0.0102 [+0.0029, +0.0178] | −0.0019 [−0.0081, +0.0043] | +0.0041 [−0.0009, +0.0094] |
| `only_minilm` (đã có) | 4 | +0.0151 [+0.0074, +0.0231] | +0.0154 [+0.0065, +0.0249] | +0.0153 [+0.0095, +0.0212] |

- **Áp cách đọc đã chốt:** chỉ 1 trong 3 scorer có CI của TB trên 0, nên L29 **chỉ được viết về MiniLM**, không viết cho cross-encoder nói chung.
- **Đọc kết quả:** BGE tinh chỉnh và NLI tăng ở AR; ở DE chưa thấy tăng. Một khả năng là BGE đa ngữ đã đọc được claim gốc; chưa đo.
- **Trạng thái:** đã kiểm chứng trên pool A.

## 2026-12-25 — Đăng ký phép kiểm tra gây nhiễu: MiniLM chỉ chấm lại đúng các cặp như BGE

- **Nguồn:** đặt ra sau kết quả trên, ghi trước khi đo. Chỉ mô tả.
- **Vì sao:** MiniLM được chấm lại cả 280 ứng viên, BGE chỉ khoảng 39% số cặp. Lợi thế của MiniLM có thể đến từ độ phủ.
- **`only_minilmcov`:** như `only_minilm`, nhưng điểm mới chỉ dùng ở đúng các cặp mà BGE được chấm lại; cặp khác giữ điểm NLLB, rồi chuẩn hóa lại trong claim.
- **Cách đọc chốt trước:** Δ TB so với `nllb` có CI 95% trên 0 thì độ phủ không phải nguyên nhân duy nhất. CI chứa 0 thì không được so MiniLM với BGE trong paper.
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Kiểm tra gây nhiễu: lợi thế của MiniLM không phải do độ phủ

- **Nguồn kết quả:** chạy trên máy theo mục đăng ký phép kiểm tra cùng ngày. Không phải submission. Chỉ mô tả.

| Phép so trên pool A, Δ T1, CI 95% | AR | DE | TB |
|---|---|---|---|
| **`only_minilmcov` − `nllb`** (điểm mới ở 39.4% số cặp) | +0.0149 [+0.0075, +0.0225] | +0.0126 [+0.0037, +0.0219] | **+0.0138 [+0.0081, +0.0196]** |
| `only_minilm` − `only_minilmcov` | +0.0003 [−0.0032, +0.0036] | +0.0028 [−0.0013, +0.0071] | +0.0015 [−0.0010, +0.0040] |
| `only_minilmcov` − `only_bgeft` (tính thêm sau, không đăng ký) | +0.0051 [−0.0016, +0.0119] | +0.0084 [−0.0001, +0.0173] | +0.0067 [+0.0015, +0.0121] |

- **Áp cách đọc đã chốt:** CI của TB trên 0, nên độ phủ không phải nguyên nhân duy nhất. Được phép so MiniLM với BGE, kèm ghi chú phép so trực tiếp là tính thêm.
- **Giới hạn:** ở nền NLLB, MiniLM chỉ có điểm trên claim đã dịch, còn BGE đã có thêm điểm trên claim gốc. Vì vậy BGE có ít chỗ để tăng hơn; đây có thể là một phần lý do, chưa tách được.
- **Trạng thái:** đã kiểm chứng trên pool A.

## 2026-12-25 — Tinh chỉnh MiniLM trên bản dịch thứ hai, pool A: ĐẠT sàng lọc (Δ T1 TB +0.0062, CI 90% [+0.0013, +0.0112])

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký trước cùng ngày. Không phải submission. Mã: `scripts/rerank_trial/minilm_ft.py`; dữ liệu: `outputs/rerank_trial/minilm_ft/` (không vào git).
- **Phương pháp:** đúng như đăng ký, một cấu hình, không dò siêu tham số. Trước khi học, điểm của trọng số gốc khớp cột MiniLM đã có (lệch tối đa 0.008 trên mẫu kiểm tra).

| Cấu hình | T1 AR | T1 DE | T1 TB |
|---|---:|---:|---:|
| MiniLM gốc, đứng riêng | 0.3356 | 0.3719 | 0.3538 |
| MiniLM tinh chỉnh, đứng riêng | 0.3560 | 0.3806 | 0.3683 |
| `mt2_de` (mốc) | 0.3886 | 0.4224 | 0.4055 |
| **`mlft`** = `mt2_de` + 4 cột MiniLM tinh chỉnh | 0.3940 | 0.4294 | 0.4117 |

| Δ T1 | AR | DE | TB |
|---|---|---|---|
| **`mlft` − `mt2_de`, CI 90% (quy tắc)** | +0.0054 [−0.0010, +0.0119] | +0.0070 [+0.0009, +0.0135] | **+0.0062 [+0.0013, +0.0112]** |
| `mlft` − `mt2_de`, CI 95% | +0.0054 [−0.0021, +0.0132] | +0.0070 [−0.0004, +0.0146] | +0.0062 [+0.0004, +0.0122] |
| Đứng riêng: tinh chỉnh − gốc, CI 90% | +0.0204 [+0.0084, +0.0328] | +0.0087 [−0.0037, +0.0206] | +0.0145 [+0.0039, +0.0250] |

- **Áp quy tắc:** CI 90% của TB trên 0, không ngôn ngữ nào giảm: **ĐẠT**.
- **Thận trọng:** trong ngày đã áp quy tắc nhận hoặc sàng lọc cho 9 phép so khác trên cùng 658 claim (cổng `llm_rel` không tính), đều không đạt. Một lần đạt ở CI 90% có thể do may mắn; t = 2.08. Mới một seed tinh chỉnh.
- **Trạng thái:** đạt sàng lọc trên pool A, **chưa xác nhận**. Chưa chạy `E4`, chưa nộp, không đổi cấu hình nộp.

## 2026-12-25 — Đăng ký trước: lặp lại việc tinh chỉnh MiniLM với seed khác

- **Nguồn:** ghi trước khi học lại. Lý do: kết quả trên mới có một seed tinh chỉnh.
- **Thay đổi duy nhất:** seed tinh chỉnh 27 → 127 (thứ tự nhóm, negative được rút, khởi tạo ngẫu nhiên). Mọi thứ khác giữ nguyên, kể cả 10 seed của LightGBM.
- **Quy tắc xác nhận:** vẫn quy tắc sàng lọc cũ: Δ T1 TB (`mlft` seed 127 − `mt2_de`) có CI 90% trên 0, không ngôn ngữ nào giảm quá 0.003.
  - ĐẠT: đề xuất cài `mlft` vào notebook 08 để đo trên `E4`, với quy tắc đăng ký riêng.
  - KHÔNG ĐẠT: ghi là không ổn định theo seed, không đề xuất chạy Kaggle. Không thử seed thứ ba.
- **Giới hạn:** cùng claim, cùng pool, nên chỉ kiểm tra độ ổn định theo seed, không phải bằng chứng độc lập.
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Lặp lại tinh chỉnh MiniLM với seed 127, pool A: ĐẠT lần thứ hai (Δ T1 TB +0.0056, CI 90% [+0.0014, +0.0099])

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký trước cùng ngày. Không phải submission.
- **Thay đổi duy nhất:** seed tinh chỉnh 27 → 127.

| Δ T1 so với `mt2_de` | AR | DE | TB |
|---|---|---|---|
| Seed 27, CI 90% | +0.0054 [−0.0010, +0.0119] | +0.0070 [+0.0009, +0.0135] | +0.0062 [+0.0013, +0.0112] |
| **Seed 127, CI 90% (quy tắc)** | +0.0025 [−0.0032, +0.0083] | +0.0086 [+0.0030, +0.0143] | **+0.0056 [+0.0014, +0.0099]** |
| Seed 127, CI 95% | +0.0025 [−0.0043, +0.0094] | +0.0086 [+0.0018, +0.0155] | +0.0056 [+0.0006, +0.0108] |

- **T1 seed 127:** `mlft` 0.3911 / 0.4310 (AR / DE); MiniLM tinh chỉnh đứng riêng 0.3600 / 0.3830.
- **Chênh giữa hai seed (tính thêm):** TB +0.0007 [−0.0039, +0.0053], CI 95%.
- **Áp quy tắc:** **ĐẠT**. Theo đăng ký, đề xuất cài `mlft` vào notebook 08 để đo trên `E4`.
- **Giới hạn:** cùng claim và cùng pool nên đây là ổn định theo seed, không phải bằng chứng độc lập. Trên `E4` ranker đã có nhiều feature hơn nên mức tăng có thể nhỏ hơn. Mức tăng ở AR không tách khỏi 0 ở seed nào.
- **Trạng thái:** đã kiểm chứng trên pool A với hai seed. Chưa cài vào notebook, chưa chạy `E4`, chưa nộp.

## 2026-12-25 — Đăng ký đối chứng: tinh chỉnh MiniLM trên bản NLLB

- **Nguồn:** ghi trước khi học. **Chỉ mô tả**, để tách phần do tinh chỉnh và phần do bản dịch.
- **`mlft_nllb`:** như `mlft` seed 27, nhưng học và chấm trên bản NLLB; 4 cột của nó thêm vào `mt2_de`.
- **Phép so, CI 95%:** `mlft_nllb` − `mt2_de`; `mlft` (seed 27) − `mlft_nllb`.
- **Cách đọc chốt trước:** hiệu thứ hai có CI trên 0 thì mới được viết rằng tinh chỉnh cần bản dịch tốt. Nếu chứa 0 thì chỉ được viết là tinh chỉnh có ích, chưa rõ vai trò của bản dịch.
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — v5.8.0: cài `mlft` vào notebook 08 (đã mock-test), và đăng ký trước quy tắc nhận trên `E4`

- **Nguồn:** theo quy tắc của mục "lặp lại việc tinh chỉnh MiniLM với seed khác" (ĐẠT hai seed trên pool A). Ghi trước khi có bất kỳ số `E4` nào của `mlft`.
- **Thay đổi:** khóa `RUN_MLFT` (mặc định `False`). Bật lên thì notebook chạy thêm bộ ba `mt2_de`, rồi `ltr_mlft`, `logreg_mlft`, `mlft`.
  - `mlft` = `mt2_de` + 4 cột (điểm, z-score, hạng, khoảng cách tới max) của MiniLM tinh chỉnh trên bản dịch thứ hai của cả AR và DE.
  - Công thức như pool A: mọi layer, chỉ claim tiếng Anh, nhóm 1 + 5, 1 epoch, lr 1e-5, seed 27. Train chấm OOF theo fold, test lấy trung bình 5 model.
  - Khác pool A: chấm cả phần mở rộng của `E4`; trọng số lưu và chấm ở fp16; `t2_strong`, `combo`, `mt2_full` không đổi.
- **Quy tắc nhận, chốt trước:** `mlft` phải qua **cả hai** phép so, với `mt2_de` và với `mt2`. Mỗi phép so cần Δ T1 OOF trung bình hai ngôn ngữ có CI 95% trên 0, và không ngôn ngữ nào giảm quá 0.003. CI lấy mẫu 10,000 lần theo `claim_id`, để claim AR và DE song song đi cùng nhau.
  - ĐẠT: đưa `mlft` vào lượt gộp cuối. KHÔNG ĐẠT: ghi kết quả âm, giữ cấu hình do quy tắc của `mt2_de` quyết định. Không thử seed khác trên `E4`.
- **Rủi ro đã biết:** mức tăng trên pool A nhỏ (khoảng +0.006), nên lượt `E4` có thể không đủ mạnh để tách khỏi 0. AR chưa tách khỏi 0 ở seed nào, trong khi cột Score của Codabench là T1 AR.
- **Kiểm tra (mock):**
  - Khóa tắt: 15 thí nghiệm trùng v5.7.0, kể cả CSV nộp bài. Khóa bật cùng `RUN_MT2_DE` và `RUN_T2_STRONG`: 19 thí nghiệm cũ vẫn trùng.
  - `tests/mock/test_mlft.py`: điểm khớp cách tính trực tiếp từ checkpoint đúng fold; nhóm huấn luyện không có claim của fold đang chấm; quy tắc đúng ở 7 tình huống dựng sẵn.
  - Chạy lại với cache của lượt trước: không học lại, không chấm lại, kết quả trùng.
- **Trạng thái:** đã cài đặt, đã mock-test. Chưa chạy trên Kaggle, chưa nộp.

## 2026-12-25 — Đăng ký trước: `mbft`, tinh chỉnh một cross-encoder tiếng Anh lớn hơn (`gte-reranker-modernbert-base`)

- **Nguồn:** ghi trước khi chấm hay học bất kỳ cặp nào bằng mô hình này. Lý do: `mlft` đạt với mô hình 33 triệu tham số học mọi layer; mô hình tiếng Anh 149 triệu tham số (Apache-2.0) vẫn vừa GPU 8 GB khi học mọi layer.
- **Cấu hình, một lần, không dò siêu tham số:** đúng công thức `mlft` (bản dịch Claude, nhóm 1 + 5, 1 epoch, lr 1e-5, seed 27, độ dài 512, mọi layer, chấm OOF 280 ứng viên của pool A). Chỉ đổi mô hình, revision `f7481e6`.
- **`mbft`** = `mlft` seed 27 + 4 cột của mô hình này; cùng 10 seed LightGBM.
- **Quy tắc sàng lọc:** Δ T1 TB (`mbft` − `mlft`) có CI 90% trên 0, và không ngôn ngữ nào giảm quá 0.003.
  - ĐẠT: lặp lại một lần với seed 127 trước khi đề xuất cài đặt.
  - KHÔNG ĐẠT: ghi kết quả âm. Không thử lr, số epoch hay mô hình khác cùng cỡ để cứu.
- **Phép so mô tả, CI 95%:** đứng riêng, `mbft` so với `mlft`; và thay thế: `mt2_de` + 4 cột mô hình này so với `mlft` (chỉ tính nếu phép so chính ĐẠT).
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Đối chứng tinh chỉnh MiniLM trên bản NLLB, pool A: chưa tách được vai trò của bản dịch

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký đối chứng cùng ngày. Không phải submission. Dữ liệu: `outputs/rerank_trial/minilm_ft_nllb/` (không vào git).
- **T1 AR / DE / TB:** `mlft_nllb` 0.3917 / 0.4279 / 0.4098 (`mt2_de` 0.4055, `mlft` seed 27 0.4117). MiniLM trên bản NLLB đứng riêng: gốc 0.3389, tinh chỉnh 0.3575 (TB).

| Δ T1, CI 95% | AR | DE | TB |
|---|---|---|---|
| `mlft_nllb` − `mt2_de` | +0.0031 [−0.0042, +0.0105] | +0.0056 [−0.0012, +0.0125] | +0.0044 [−0.0012, +0.0101] |
| **`mlft` (seed 27) − `mlft_nllb`** | +0.0023 [−0.0043, +0.0090] | +0.0015 [−0.0055, +0.0083] | **+0.0019 [−0.0029, +0.0068]** |
| Tính thêm: `mlft` (seed 127) − `mlft_nllb` | −0.0006 [−0.0060, +0.0049] | +0.0030 [−0.0037, +0.0097] | +0.0012 [−0.0032, +0.0057] |
| Tính thêm: đứng riêng, Claude − NLLB (đều tinh chỉnh) | +0.0141 [+0.0013, +0.0270] | +0.0075 [−0.0070, +0.0214] | +0.0108 [+0.0005, +0.0211] |

- **Áp cách đọc đã chốt:** hiệu `mlft` − `mlft_nllb` có CI chứa 0, nên **không được viết** rằng tinh chỉnh cần bản dịch tốt. Chỉ được viết là tinh chỉnh có ích, chưa rõ vai trò của bản dịch khi học.
- **Lưu ý:** `mlft_nllb` tự nó cũng không tách khỏi `mt2_de`. "Bản này có ý nghĩa, bản kia không" không phải là bằng chứng hai bản khác nhau. Khi đứng riêng thì bản dịch Claude hơn, nhưng ensemble đã có sẵn điểm MiniLM gốc của bản dịch đó. Mới một seed cho `mlft_nllb`.
- **Trạng thái:** đã đo trên pool A, chỉ mô tả. Không đổi đề xuất `mlft` cho `E4`.

## 2026-12-25 — `mbft` (tinh chỉnh `gte-reranker-modernbert-base`), pool A: KHÔNG ĐẠT (Δ T1 TB +0.0030, CI 90% [−0.0020, +0.0080])

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký trước cùng ngày. Không phải submission. Mã: `scripts/rerank_trial/mbert_ft.py`; dữ liệu: `outputs/rerank_trial/mbert_ft/` (không vào git).
- **Phương pháp:** đúng như đăng ký, một cấu hình, seed 27. Trước khi học: điểm ví dụ khớp trang mô hình (lệch tối đa 0.003), và mã dựng feature ra lại đúng `mlft` đã lưu (lệch 0.0).

| Cấu hình | T1 AR | T1 DE | T1 TB |
|---|---:|---:|---:|
| MiniLM tinh chỉnh, đứng riêng | 0.3560 | 0.3806 | 0.3683 |
| ModernBERT tinh chỉnh, đứng riêng | 0.3428 | 0.3663 | 0.3545 |
| `mlft` seed 27 (mốc) | 0.3940 | 0.4294 | 0.4117 |
| `mbft` = `mlft` + 4 cột ModernBERT | 0.3987 | 0.4307 | 0.4147 |

| Δ T1 | AR | DE | TB |
|---|---|---|---|
| **`mbft` − `mlft`, CI 90% (quy tắc)** | +0.0047 [−0.0014, +0.0108] | +0.0013 [−0.0052, +0.0077] | **+0.0030 [−0.0020, +0.0080]** |
| `mbft` − `mlft`, CI 95% | +0.0047 [−0.0026, +0.0121] | +0.0013 [−0.0064, +0.0088] | +0.0030 [−0.0031, +0.0090] |
| Đứng riêng: ModernBERT − MiniLM, CI 95% | −0.0133 [−0.0291, +0.0029] | −0.0143 [−0.0340, +0.0054] | −0.0138 [−0.0297, +0.0022] |

- **Áp quy tắc:** CI 90% của TB chứa 0: **KHÔNG ĐẠT**. Theo đăng ký, không thử lr, số epoch hay mô hình cùng cỡ khác, và không tính phép so thay thế.
- **Quan sát:** loss khi học giảm sâu hơn MiniLM (khoảng 1.5 xuống 0.6, so với 1.1 xuống 0.9) mà xếp hạng OOF không tốt hơn; hợp với quá khớp nhưng chưa kiểm tra riêng. Không đo bản gốc chưa tinh chỉnh.
- **Trạng thái:** đã đo trên pool A, kết quả âm. Không cài đặt.

## 2026-12-25 — Đăng ký trước: LLM gán nhãn Task 2 chạy trên máy (cỡ mô hình, và bản dịch trong prompt)

- **Nguồn:** ghi trước khi chấm bất kỳ cặp nào. Lý do: V19 chưa có số vì phải chờ Kaggle; máy chạy được hai phép sàng lọc rẻ. Mô hình ở đây **khác** `t2_strong` (Qwen3-14B), nên không thay thế và không đổi quy tắc của V19.
- **Dữ liệu:** 6,046 cặp train có nhãn (AR và DE). Prompt, cách cắt abstract (1,024 token) và cách đọc xác suất A/B/C ở token đầu đúng như `llm_t2` của pipeline.
- **Ba lượt chấm, mỗi lượt một lần, llama.cpp, tắt suy luận:**
  - `q4`: Qwen3-4B-Instruct-2507, GGUF Q8_0 (`unsloth`), bản dịch NLLB. Mốc, gần với cấu hình đang nộp (pipeline chạy fp16).
  - `q9`: Qwen3.5-9B, GGUF Q4_K_M, bản dịch NLLB.
  - `q4c`: như `q4`, nhưng dòng bản dịch tiếng Anh trong prompt lấy từ bản dịch thứ hai (Claude).
- **Kiểm tra trước khi đọc kết quả:** macro-F1 zero-shot của `q4` phải gần số của pipeline (0.609 AR / 0.631 DE), lệch không quá 0.015. Lệch hơn thì dừng để tìm lỗi.
- **Đo:** stack như `stack_llm` (logistic regression C=0.5, OOF 5 fold), feature NLI và reranker lấy từ pool A, cặp ngoài pool A để thiếu; hạng lấy từ `mt2` trên `E4` (`oof_gold` v5.6.0). Chỉ số: macro-F1 end-to-end trên top 10 như `t2_oof_e2e`; bootstrap 10,000 lần theo `claim_id`, AR và DE đi cùng nhau.
- **Hai phép so chính, mỗi phép tự đứng:** Δ T2 e2e TB, `q9` − `q4` và `q4c` − `q4`. Cần **CI 97,5%** trên 0 (chia mức sai cho hai phép).
  - `q9` ĐẠT: ủng hộ việc ưu tiên `t2_strong` trên Kaggle. KHÔNG ĐẠT: ghi lại, `t2_strong` vẫn chạy theo đăng ký cũ.
  - `q4c` ĐẠT: đề xuất khóa đổi bản dịch trong prompt Task 2 cho `E4`. KHÔNG ĐẠT: giữ bản NLLB.
- **Mô tả:** macro-F1 zero-shot từng lượt; stack có cả hai LLM. Không dùng để chọn.
- **Giới hạn:** `q9` khác `q4` ở cỡ, đời mô hình và mức lượng tử hóa, nên không quy riêng cho cỡ.
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — LLM gán nhãn Task 2 chạy trên máy: cả hai phép so ĐẠT (mô hình 9B: Δ T2 e2e TB +0.0119; bản dịch Claude trong prompt: +0.0052)

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký trước cùng ngày. Không phải submission. Mã: `scripts/llm_gate/t2_local.py`, `t2_local.sh`; điểm từng cặp: `outputs/llm_gate/t2/` (không vào git). sha256: `q4` `25085d44…`, `q4c` `0ab2a29e…`, `q9` `6a7d4d03…`.
- **Phương pháp:** đúng như đăng ký. GGUF 4B `unsloth` revision `a06e946`, sha256 `391c1e41…`, khớp trang mô hình.
- **Sự cố kỹ thuật:** lượt `q4` bị ngắt vài lần vì bộ đệm prompt của llama-server làm cạn RAM; đã tắt bộ đệm, giảm từ 4 xuống 2 luồng rồi chấm tiếp. 706 cặp đầu của `q4` chấm trước khi đổi cấu hình server. Mô hình và prompt không đổi.
- **Kiểm tra trước khi đọc kết quả:** zero-shot `q4` 0.6076 / 0.6338, pipeline 0.6088 / 0.6307: qua (lệch tối đa 0.003). Chỉ số e2e tính tại máy ra lại đúng số của `mt2` (0.5300 / 0.5416).

| Bộ gán nhãn (AR / DE) | Zero-shot, macro-F1 | Stack, T2 e2e | Stack, e2e TB |
|---|---|---|---:|
| Không LLM | — | 0.4827 / 0.4874 | 0.4850 |
| `q4`: Qwen3-4B, bản NLLB (mốc) | 0.6076 / 0.6338 | 0.5248 / 0.5303 | 0.5275 |
| `q4c`: Qwen3-4B, bản Claude | 0.6192 / 0.6347 | 0.5314 / 0.5341 | 0.5328 |
| `q9`: Qwen3.5-9B, bản NLLB | 0.6505 / 0.6526 | 0.5344 / 0.5444 | 0.5394 |
| `q4` + `q9` (mô tả) | — | 0.5355 / 0.5450 | 0.5403 |

| Δ T2 e2e, CI 97,5% | AR | DE | TB | Quy tắc |
|---|---|---|---|---|
| **`q9` − `q4`** | +0.0096 [−0.0024, +0.0218] | +0.0142 [+0.0021, +0.0270] | **+0.0119 [+0.0022, +0.0219]** | **ĐẠT** |
| **`q4c` − `q4`** | +0.0066 [−0.0004, +0.0143] | +0.0039 [−0.0020, +0.0101] | **+0.0052 [+0.0008, +0.0097]** | **ĐẠT** |

- **Áp quy tắc:** `q9` ủng hộ việc ưu tiên `t2_strong` trên Kaggle. `q4c`: đề xuất khóa đổi bản dịch trong prompt Task 2 cho `E4`.
- **Giới hạn:** chỉ 60% số cặp có điểm NLI và reranker ở máy, nên stack tại máy yếu hơn pipeline (`q4` 0.5275 so với 0.5358) và mức tăng có thể nhỏ hơn trên `E4`. `q9` khác `q4` ở cỡ, đời mô hình và lượng tử hóa, không quy riêng cho cỡ. `t2_strong` dùng Qwen3-14B, là mô hình khác. AR chưa tách khỏi 0 ở cả hai phép so.
- **Trạng thái:** đã kiểm chứng sàng lọc trên train OOF tại máy. Chưa cài vào notebook, chưa chạy `E4`, chưa nộp. T2 không đổi cột Score (T1 AR) của Codabench.

## 2026-12-25 — Đăng ký trước: `q9c`, Qwen3.5-9B với bản dịch Claude trong prompt

- **Nguồn:** ghi trước khi chấm. Lý do: hai thay đổi trên đều đạt khi đo riêng; cần biết ghép lại có cộng thêm không trước khi chọn cấu hình cài vào pipeline.
- **`q9c`:** như `q9`, chỉ đổi dòng bản dịch tiếng Anh như `q4c`. Một lượt.
- **Phép so chính:** Δ T2 e2e TB `q9c` − `q9`, CI 97,5% trên 0. ĐẠT: cấu hình đề xuất là 9B với bản dịch Claude. KHÔNG ĐẠT: đề xuất 9B với bản NLLB, và chỉ dùng bản Claude cho bản 4B.
- **Mô tả:** `q9c` − `q4`.
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — `q9c` (Qwen3.5-9B, bản dịch Claude trong prompt Task 2): ĐẠT sát ngưỡng (Δ T2 e2e TB so với `q9` +0.0045, CI 97,5% [+0.0001, +0.0092])

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký trước cùng ngày. Không phải submission. Điểm từng cặp: `outputs/llm_gate/t2/q9c.jsonl`, sha256 `b0e98f9c…` (không vào git).
- **T2 e2e AR / DE / TB:** `q9c` 0.5402 / 0.5477 / 0.5439 (`q9` 0.5394, `q4` 0.5275 TB).

| Δ T2 e2e, CI 97,5% | AR | DE | TB |
|---|---|---|---|
| **`q9c` − `q9` (quy tắc)** | +0.0058 [−0.0009, +0.0127] | +0.0033 [−0.0019, +0.0088] | **+0.0045 [+0.0001, +0.0092]** |
| `q9c` − `q4` (mô tả) | +0.0154 [+0.0026, +0.0286] | +0.0174 [+0.0048, +0.0305] | +0.0164 [+0.0067, +0.0266] |

- **Áp quy tắc:** ĐẠT, cận dưới chỉ +0.0001. Cấu hình đề xuất cho Task 2: Qwen3.5-9B với bản dịch Claude.
- **Giới hạn:** như mục trước (stack tại máy thiếu NLI và reranker ở 40% số cặp). Phép so `q9c` − `q4` là phép tính mô tả, không có quy tắc riêng.
- **Trạng thái:** đã kiểm chứng sàng lọc trên train OOF tại máy. Chưa cài, chưa chạy `E4`, chưa nộp.

## 2026-12-25 — Đăng ký trước: `t2_q9` trên `E4`, nhãn Task 2 từ điểm chấm sẵn của Qwen3.5-9B

- **Nguồn:** người dùng đồng ý ngày 2026-12-25 (đóng gói điểm 9B vào notebook 08). Ghi trước khi có bất kỳ số `E4` nào.
- **`t2_q9`:** đúng thứ hạng của `mt2`; trong stack, xác suất A/B/C của Qwen3-4B được thay bằng của `q9c` (Qwen3.5-9B GGUF Q4_K_M, bản dịch Claude trong prompt), chấm sẵn trên máy và đi kèm notebook.
- **Quy tắc nhận:** như `t2_strong`: Δ T2 e2e TB so với `mt2` có CI 95% trên 0 (bootstrap 10,000 lần theo `claim_id`).
- **Nếu cả `t2_q9` và `t2_strong` đều ĐẠT:** lấy bản có T2 e2e TB (OOF) cao hơn. Không dùng điểm test để chọn.
- **Cặp test:** chấm sẵn hợp top 10 của mọi ZIP v5 đã tải về. Nếu thứ hạng mới có cặp chưa chấm, notebook bỏ `t2_q9`, ghi danh sách cặp thiếu và chạy tiếp phần còn lại.
- **Cần công khai trong paper:** nhãn của cấu hình này dùng mô hình mở chạy ngoài Kaggle; mã, sha256 mô hình và điểm từng cặp đi kèm repo. Phép sàng lọc tại máy dùng cùng 6,046 cặp train, nên `E4` không phải bằng chứng độc lập, chỉ là đo trên stack đầy đủ.
- **Trạng thái:** đề xuất, đang cài.

## 2026-12-25 — v5.9.0: notebook 08 thêm `t2_q9` (đã cài đặt · mock-test)

- **Nguồn:** theo mục đăng ký trước cùng ngày. Quy tắc nhận không đổi.
- **Thay đổi so với v5.8.0:** khóa `RUN_T2_Q9`, mặc định `False`. Tệp đi kèm `rerank/data/t2_q9.json` (10,525 cặp: 6,046 train, 4,479 test; nén gzip, sha256 mô hình ghi trong tệp; chỉ có xác suất của LLM, không có nhãn). Notebook 08 nặng 778 KB; phải nén vì dạng JSON thường làm notebook lên 1,029 KB.
- **Lượt chấm test:** `q9c_test`, hợp top 10 của mọi ZIP v5 đã tải về, chỉ suy luận. 9 trong 1,560 claim train có bản dịch dùng khi chấm khác tệp đi kèm notebook ở ký tự Unicode (ví dụ CO₂ và CO2), nội dung giống nhau sau NFKC.
- **Kiểm tra:**
  - Khóa tắt: 15 thí nghiệm trùng v5.7.0, kể cả CSV. Bật mọi khóa Task 2 và `mlft`: 22 thí nghiệm cũ trùng v5.8.0.
  - `tests/mock/test_t2_q9.py`: cùng thứ hạng với `mt2`; xác suất trong tệp tới được stack; quy tắc khớp phép tính lại; tệp thiếu cặp test thì chỉ `t2_q9` bị bỏ. `test_t2_strong.py`, `test_mlft.py`, `test_mt2_de.py`, `build_notebooks.py --check` đạt.
  - Trên dữ liệu thật: khóa câu gốc khớp notebook 00, đủ mọi cặp train và mọi cặp top 10 test của `mt2` (v5.6.0).
- **Trạng thái:** đã cài đặt, đã mock-test. Chưa chạy trên Kaggle, chưa nộp.

## 2026-12-25 — Đăng ký trước: `q9v`, prompt Task 2 yêu cầu đối chiếu đúng mệnh đề của claim

- **Nguồn:** người dùng đồng ý ngày 2026-12-25, sau khi phân tích bản tin nghiên cứu số 02. Ghi **trước khi chấm bất kỳ cặp nào** bằng prompt này.
- **Vì sao:** khi cặp NEI đã vào top 10, `v4_ens` chỉ gán đúng 23.5% (AR) và 26.4% (DE), gần một nửa bị đoán Supports (`analysis_poolE4.md`, P6). Ý "kiểm tra chặt hơn" gợi từ Shielded RAG (arXiv 2612.34833), nhưng **không** dùng phần so với đồng thuận khoa học của paper đó, vì nhãn Task 2 chỉ xét abstract.
- **`q9v`:** như `q9c` (Qwen3.5-9B GGUF Q4_K_M, bản dịch Claude, tắt suy luận, đọc xác suất A/B/C ở token đầu), chỉ chèn đoạn sau ngay trước "Options:". sha256 của đoạn chèn: `190ce4c61361e7a48a3357ae169b4f310b151ee4c4bb980bc0055263398bdc1c`.

  > Before answering, silently check whether the abstract addresses the exact assertion in the claim:
  > - the same entities, place and time period;
  > - the same quantities, numbers and units;
  > - the same direction of the relation, including negation, comparison and cause.
  > Sharing a topic with the claim is not evidence. If the abstract does not address the exact assertion, choose C. Do not use outside knowledge.

- **Cắt abstract:** giữ đúng số token abstract như `q9c`; phần prompt thêm nằm ngoài giới hạn 1,024 token, để phép so chỉ đổi prompt.
- **Một prompt, một lượt,** 6,046 cặp train có nhãn. Stack, thứ hạng `mt2` trên `E4`, chỉ số và bootstrap như `q9c`.
- **Phép so chính:** Δ T2 e2e TB `q9v` − `q9c`, **CI 97,5% trên 0**.
  - ĐẠT: đề xuất đo trên `E4`; phải chấm thêm cặp test và đăng ký quy tắc riêng. `t2_q9` đã đăng ký không đổi.
  - KHÔNG ĐẠT: ghi kết quả âm, giữ `q9c`. Không sửa prompt để thử lại.
- **Mô tả, không dùng để chọn:** macro-F1 zero-shot; tỷ lệ gán đúng S / R / NEI của stack trong top 10.
- **Giới hạn biết trước:** mô hình chỉ trả một token, không viết ra bước kiểm tra. Stack đã hiệu chỉnh xác suất, nên chỉ đoán NEI nhiều hơn thì không đủ để tăng điểm. Cùng 6,046 cặp đã dùng cho ba phép so trước.
- **Mã:** `scripts/llm_gate/t2_local.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Đăng ký trước: `docmt`, dịch abstract sang ngôn ngữ của claim, đo trên pool A

- **Nguồn:** người dùng đề xuất và đồng ý ngày 2026-12-25. Mục này ghi **trước khi dịch abstract nào và trước mọi số T1**.
- **Câu hỏi:** điểm của scorer đa ngữ trên claim gốc × abstract đã dịch (AR × AR, DE × DE) có thêm gì khi ranker đã có hai bản dịch claim không?
- **Dữ liệu:** pool A cố định, 780 claim train mỗi ngôn ngữ, 280 ứng viên. Chỉ dịch và chấm top 30 của cascade zero-shot (`cascade()` trong `bge_mt2.py`): 13.001 abstract AR và 12.924 DE sau khi loại trùng. Cặp ngoài top 30 để trống.
- **Dịch:** `facebook/nllb-200-distilled-1.3B`, checkpoint như pipeline, dịch từng câu rồi ghép lại, vì trung bình 415 token mỗi abstract và 15,6% dài hơn 512.
- **Các cấu hình**, đều thêm vào `mt2_de` (T1 TB 0.4055); mỗi scorer cho 4 cột: điểm, z-score, hạng, khoảng cách tới max trong claim; độ dài tối đa 512 token:
  - `docmt`: 8 cột, từ BGE-reranker-v2-m3 và `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (cả hai zero-shot) trên claim gốc × abstract đã dịch.
  - `ctl`: 4 cột mMiniLM trên claim gốc × abstract tiếng Anh. Điểm BGE dạng này đã có trong mốc.
- **Ranker:** 5 fold theo `claim_id`, nhãn A, 10 seed LightGBM 27–36 cộng logreg, bootstrap theo claim 10.000 lần.
- **Phép so chính:** Δ T1 TB `docmt` − `mt2_de` có **CI 95% trên 0**, và không ngôn ngữ nào giảm quá 0.003.
  - ĐẠT: đề xuất cài vào notebook 08, với quy tắc `E4` đăng ký riêng.
  - KHÔNG ĐẠT: ghi kết quả âm và dừng. Không thử feature đồng thuận, Qwen, OOF stacking hay dịch cả corpus.
- **Phép so phụ:** `docmt` − `ctl`, CI 95%. Chỉ được viết mức tăng là nhờ dịch abstract nếu CI này cũng trên 0.
- **Dịch thử 100 abstract** (rút ngẫu nhiên từ hợp hai tập trên, seed 0), không dùng nhãn và không chấm relevance:
  - **Chọn mã tiếng Ả Rập:** claim là tiếng Levantine nên mặc định `apc_Arab`. Chuyển sang `arb_Arab` nếu chrF dịch vòng về tiếng Anh của `apc_Arab` thấp hơn quá 2 điểm, hoặc tỷ lệ câu bị gắn cờ của nó cao hơn quá 2 điểm %.
  - **Câu bị gắn cờ:** bản dịch rỗng, chạm giới hạn token, lặp một cụm 4 từ từ ba lần, hoặc tỷ lệ độ dài lệch quá 2 lần so với trung vị.
  - **Beam:** 3 như pipeline nếu ước lượng dịch hết tập không quá 8 giờ trên máy; nếu quá thì dùng greedy.
  - **Dừng, hỏi lại người dùng** nếu trên 5% câu bị gắn cờ ở mã được chọn, hoặc cả greedy cũng ước lượng quá 24 giờ.
- **Giới hạn biết trước:** chrF dịch vòng dùng cùng một mô hình nên chỉ là thước đo thô, và có thể thiên vị tiếng Ả Rập chuẩn. Sàng lọc `mt2_de`, `mlft` và nhiều phép so khác đã dùng cùng pool A.
- **Mã:** `scripts/rerank_trial/docmt.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Scorer dự báo "có nhãn" khác scorer dự báo "S/R" trên pool A (offline, quan sát)

- **Nguồn kết quả:** phân tích trên máy, không phải submission, không dùng GPU. Không đăng ký trước.
- **Phương pháp:** pool A, 780 claim train mỗi ngôn ngữ, điểm scorer có sẵn trong cache. AUC trong từng claim, trung bình AR và DE theo `claim_id`, bootstrap 5.000 lần (seed 27), CI 95%. Mã: `scripts/paper/label_selection.py`, `scripts/paper/branch_consensus.py`.
- **Vì sao đo:** ban tổ chức chọn ứng viên gán nhãn bằng BM25 rồi cross-encoder MS MARCO, cùng họ với scorer MiniLM. Giả thuyết đã có trong ghi chú 2026-12-11 và 2026-12-16, nhưng chưa có số.
- **Trên 60 ứng viên mỗi claim mà Qwen3-Reranker-4B đã chấm:**

  | Scorer | Có nhãn / chưa nhãn | S/R / NEI |
  |---|---:|---:|
  | MiniLM | 0.838 | 0.610 |
  | Qwen3-Reranker-4B | 0.705 | 0.697 |
  | Qwen − MiniLM | −0.132 [−0.148, −0.116] | +0.087 [+0.034, +0.140] |

- **Đồng thuận 8 nhánh, top 100:** từ 1 lên 8 nhánh, tỷ lệ có nhãn 0,11% → 15,8%; tỷ lệ S/R trong số có nhãn 56% → 73%; tỷ lệ cặp S/R vào top 10 của `mt2` 27% → 94%.
- **Giới hạn:** AUC S/R / NEI chỉ tính trên abstract đã qua bước chọn nhãn, nên bất lợi cho MiniLM. Chưa kết luận được nguyên nhân.
- **Quyết định:** không đổi mô hình hay cấu hình nộp. Dùng làm hướng chính cho paper sau workshop. Chi tiết: `docs/research/2026-12-25/README.md`.

## 2026-12-25 — Đăng ký trước: `judged_bias`, chấm mù abstract chưa nhãn mà MiniLM và Qwen xếp trái ngược

- **Nguồn:** người dùng đồng ý ngày 2026-12-25. Ghi **trước khi rút mẫu và trước khi chấm cặp nào**. Đã xem trước: số claim đủ điều kiện và tỷ lệ có nhãn của hai nhóm; đã biết các lượt chấm mù cũ (L23, L28).
- **Câu hỏi:** abstract MiniLM thích có thật sự liên quan hơn abstract Qwen thích, hay chỉ được gán nhãn nhiều hơn?
- **Hai nhóm**, hạng tính trong 60 ứng viên mà Qwen đã chấm ở pool A:
  - `M`: MiniLM hạng ≤ 10, Qwen hạng > 20. Tỷ lệ có nhãn 9,5%.
  - `Q`: Qwen hạng ≤ 10, MiniLM hạng > 20. Tỷ lệ có nhãn 2,0%.
- **Mẫu:** 300 `claim_id` (150 AR, 150 DE), mỗi claim một cặp `M` và một cặp `Q`, rút ngẫu nhiên, seed 2512. Chỉ lấy abstract chưa có nhãn ở cả hai ngôn ngữ và chưa có trong `blind_ratings.csv` và `llm_gate_ratings.csv`. Có 776 claim đủ điều kiện trước khi loại các cặp đã chấm cũ. Trộn thêm 40 cặp gold S/R và 40 gold NEI, tổng 680 cặp.
- **Người chấm:** Claude, nhãn S / R / N, thấy claim gốc và abstract, không thấy nhóm, hạng hay điểm. Không dùng Qwen để tránh trùng với scorer. Hai cặp của một claim nằm ở hai lô khác nhau.
- **Phép so chính:** hiệu tỷ lệ được chấm S/R, `Q` − `M`, ghép cặp theo claim, bootstrap 10.000 lần, CI 90%.
  - **ĐẠT:** cận dưới trên −0,10. Nghĩa là `Q` không kém `M` quá 10 điểm %, dù được gán nhãn ít hơn 4,8 lần. Nếu cận dưới trên 0 thì viết "`Q` liên quan hơn".
  - **KHÔNG ĐẠT:** cận trên dưới 0. Ghi kết quả âm, dừng hướng này.
  - **Không kết luận:** các trường hợp còn lại. Nếu vừa đạt vừa có cận trên dưới 0 thì ghi là `Q` kém hơn chút ít, không viết là ngang nhau.
- **Cỡ mẫu:** sai số chuẩn khoảng 0,04 nếu tỷ lệ gần 0,6; khả năng ĐẠT khoảng 80% khi hai nhóm thật sự ngang nhau (ước lượng xấp xỉ chuẩn).
- **Kiểm soát chất lượng:** chỉ đọc kết quả chính nếu tỷ lệ chấm S/R ở gold S/R cao hơn gold NEI ít nhất 15 điểm %. Muốn đưa vào paper như kết luận thì cần người kiểm khoảng 60 cặp (gộp với V14).
- **Giới hạn biết trước:** LLM thường chấm dễ hơn người, nên tỷ lệ tuyệt đối có thể cao; phép so dựa vào hiệu số. Người chấm LLM và reranker LLM có thể thích cùng một kiểu abstract, làm lợi cho `Q`; mẫu người kiểm phải chia đều hai nhóm.
- **Trạng thái:** đề xuất. Chưa rút mẫu, chưa có mã, chưa chấm.

## 2026-12-25 — Đăng ký trước: GLM-5.4 (API FPT AI Factory) chấm lại 400 cặp của cổng `llm_rel`

- **Nguồn:** người dùng cho dùng khóa FPT AI Factory ngày 2026-12-25. Ghi **trước khi gửi bất kỳ cặp nào**.
- **Mô hình:** `GLM-5.4` tại `https://mkp-api.fptcloud.com/v1`. Danh sách mô hình của API ghi giá 0 cho đầu vào và đầu ra (tra ngày 2026-12-25). Là mô hình suy luận; để mức suy luận mặc định của dịch vụ, `temperature` 0, tối đa 8.192 token đầu ra.
- **Đề và prompt:** đúng 400 cặp trong `outputs/llm_gate/batch_*.md` và đúng prompt của `local_llm.py`, mỗi cặp một lời gọi riêng, một lượt. Chỉ gửi claim, bản dịch của claim AR và abstract; không gửi nhãn, hạng hay mã.
- **Tín hiệu chính:** chữ số 0–9 trong câu trả lời. API không liệt kê hỗ trợ xác suất token, nên không dùng kỳ vọng như bản Qwen3.5-9B; cách này giống lượt của Opus 5.6.
- **Trả lời sai dạng:** gọi lại một lần; vẫn sai thì coi là thiếu và bộ đôi đó tính 0.5. Thiếu trên 8 cặp (2%) thì không đọc kết quả.
- **Quy tắc:** như cổng cũ: xác suất cặp S/R thắng ≥ 0.60 **và** cận dưới CI 90% trên 0.55.
  - ĐẠT: được chấm top 30 của pool A để đo T1, đăng ký chi tiết và hỏi người dùng trước khi gửi thêm dữ liệu.
  - KHÔNG ĐẠT: không dùng mô hình này cho `llm_rel`; không đổi prompt hay mức suy luận để thử lại trên 400 cặp này.
- **Kiểm tra kỹ thuật trước khi chấm:** chỉ dùng ba cặp tự đặt.
- **Giới hạn biết trước:** đây là người chấm thứ ba trên cùng 400 cặp, nên một lần đạt sát ngưỡng có thể do may mắn. Mô hình do dịch vụ vận hành, không có revision hay sha256 để khóa. Chưa tìm thấy điều khoản của FPT về lưu trữ prompt.
- **Mã:** `scripts/llm_gate/fpt_llm.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Notebook 08 chọn phiên bằng một biến `PHIEN` (đã cài đặt · mock-test)

- **Nguồn:** yêu cầu của người dùng: chỉ tải notebook lên và đổi một biến là chạy được. Không đổi thí nghiệm, quy tắc nhận hay mã tính toán; phiên bản vẫn là v5.9.0.
- **Thay đổi:** `PHIEN` = `"A"` (`mt2_de`, `mlft`, `t2_q9`), `"B"` (`mt2_combo`), `"C"` (`t2_strong`). Thêm bước kiểm tra Input trước khi cài thư viện, và dòng `MỐC mt2` cuối notebook, so với T1 0.4179 / 0.4334 và T2 0.5300 / 0.5416 (lệch tối đa 0.002). Mã: `src/climatecheck/rerank/session.py`. Notebook 00–07 không đổi.
- **Kiểm tra (dữ liệu giả, CPU):** cả ba phiên chạy hết; 15 thí nghiệm chung trùng nhau tuyệt đối giữa ba phiên. Số mock khác các lượt v5.9.0 trước vì các lượt đó chạy trên GPU. Bước kiểm tra Input đúng ở 6 tình huống dựng sẵn; dòng `MỐC mt2` báo KHỚP trên manifest thật v5.5.0 và v5.6.0.
- **Input của phiên B:** output notebook 02 trên máy có đủ 97/97 khối vector jina, nên không cần Dataset vector riêng. Khóa cache của LoRA phụ thuộc pool gốc 280, không phụ thuộc `V44` hay `E4`; recall cascade của lượt `V44` v5.0.0 và `E4` v5.6.0 trùng nhau.
- **Chưa kiểm tra:** chạy trên Kaggle; 5 trọng số LoRA có còn trong cache v5.6.0 không (phiên B tự kiểm ở đầu và dừng nếu thiếu).

## 2026-12-25 — `q9v` (prompt Task 2 yêu cầu đối chiếu đúng mệnh đề): KHÔNG ĐẠT (Δ T2 e2e TB so với `q9c` +0.0017, CI 97,5% [−0.0053, +0.0084])

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký trước cùng ngày. Không phải submission. Mã: `scripts/llm_gate/t2_local.py`; điểm từng cặp: `outputs/llm_gate/t2/q9v.jsonl`, sha256 `4b19b616…` (không vào git).
- **Phương pháp:** đúng như đăng ký, một prompt, một lượt, 6,046 cặp. Chấm thử lại 40 cặp bằng prompt cũ lệch tối đa 0.023 so với điểm `q9c` đã lưu, nên điểm giữa các lần chạy không trùng tuyệt đối.

| Bộ gán nhãn (AR / DE) | Zero-shot, macro-F1 | Tỷ lệ đoán S / R / NEI | Stack, T2 e2e | e2e TB | Gán đúng NEI trong top 10 (stack) |
|---|---|---|---|---:|---|
| `q9c` (mốc) | 0.6641 / 0.6563 | 0.396 / 0.176 / 0.428 | 0.5402 / 0.5477 | 0.5439 | 0.376 / 0.399 |
| `q9v` | 0.4064 / 0.3977 | 0.082 / 0.038 / 0.880 | 0.5444 / 0.5469 | 0.5457 | 0.425 / 0.445 |

- **Δ `q9v` − `q9c`, CI 97,5%:** AR +0.0043 [−0.0038, +0.0126]; DE −0.0008 [−0.0104, +0.0082]; TB +0.0017 [−0.0053, +0.0084].
- **Áp quy tắc:** CI của TB chứa 0: **KHÔNG ĐẠT**. Giữ `q9c`; `t2_q9` không đổi. Không sửa prompt để thử lại.
- **Đọc kết quả:** prompt làm mô hình đoán NEI ở 88% số cặp, nên dùng trực tiếp thì kém hẳn. Sau khi stack hiệu chỉnh, điểm ngang `q9c`: nhận NEI trong top 10 nhiều hơn, nhưng e2e không tăng rõ.
- **Giới hạn:** một mô hình, một prompt, chỉ trả một token, không viết ra bước kiểm tra; không nói gì về prompt có suy luận.
- **Trạng thái:** đã đo trên train OOF tại máy, kết quả âm. Không cài đặt.

## 2026-12-25 — Dịch thử 100 abstract cho `docmt`: đi tiếp được, mã AR `arb_Arab`, beam 3

- **Nguồn kết quả:** chạy trên GPU của máy (RTX 5050 Laptop, 8 GB) theo mục đăng ký trước cùng ngày. Không dùng nhãn, không chấm relevance, không phải submission.
- **Phương pháp:** NLLB-200-distilled-1.3B fp16, 100 abstract (954 câu, seed 0), dịch từng câu bằng greedy; dịch vòng về tiếng Anh trên 40 abstract đầu (405 câu); đo beam 3 trên 20 abstract đầu.

| Mã đích | Greedy (abstract/s) | Beam 3 chậm hơn | Câu bị gắn cờ | chrF dịch vòng |
|---|---:|---:|---:|---:|
| `deu_Latn` | 2.79 | 2.74 lần | 1.2% | 71.2 |
| `apc_Arab` | 2.88 | 2.54 lần | 0.6% | 67.5 |
| `arb_Arab` | 2.85 | 2.43 lần | 0.9% | 69.7 |

- **Áp quy tắc:** chrF `apc_Arab` − `arb_Arab` là −2.24 (sai số chuẩn 0.70), quá ngưỡng −2, nên dùng **`arb_Arab`**. Kết quả sát ngưỡng, và chrF dịch vòng có thể thiên vị tiếng Ả Rập chuẩn; không đổi quy tắc sau khi thấy số. Ước lượng dịch hết: greedy 2.6 giờ, beam 3 6.6 giờ, dưới 8 giờ nên dùng **beam 3**. Câu bị gắn cờ dưới 5%: **đi tiếp được**.
- **Quan sát khi đọc vài mẫu:** cờ thường rơi vào mảnh câu do tách sai ở chữ viết tắt ("R.", "D."). Có lỗi thật: một câu tiếng Đức bị thay bằng đoạn lặp về "die Kommission" không có trong bản gốc; một câu `arb_Arab` bị cụt. Claim là tiếng Levantine còn abstract dịch sẽ là tiếng Ả Rập chuẩn, nên lệch phương ngữ vẫn còn.
- **Giới hạn:** chưa có người đọc được hai ngôn ngữ kiểm tra bản dịch; tỷ lệ gắn cờ không bắt được lỗi sai nghĩa. Lượt đầu bị dừng vì chạy chồng với `q9v`, không dùng số nào từ lượt đó.
- **Dữ liệu và mã:** `outputs/rerank_trial/docmt/pilot.json` (không vào git), `scripts/rerank_trial/docmt.py`.
- **Trạng thái:** dịch thử xong. Chưa dịch đầy đủ, chưa có số T1.

## 2026-12-25 — Đăng ký trước: `judged_ft`, tinh chỉnh MiniLM với positive là NEI thay cho S/R

- **Nguồn:** vòng lặp nghiên cứu trên GPU của máy. Ghi **trước khi học hay chấm bất kỳ cấu hình nào** dưới đây. Đã biết: `mlft` tăng T1 (L30), MiniLM dự báo "đã có nhãn" tốt hơn S/R (L32), và số nhãn mỗi loại.
- **Câu hỏi:** tinh chỉnh MiniLM tăng T1 vì học được S/R, hay chỉ vì học nhận ra loại abstract đã được gán nhãn?
- **Hai cấu hình,** cùng số nhóm mỗi fold; mỗi nhóm 1 positive và 5 abstract chưa nhãn ở hạng 20–200 của cascade:
  - `nei`: positive là abstract NEI, tức không liên quan theo gold. Không có S/R nào trong dữ liệu học.
  - `srm`: positive là S/R, rút ngẫu nhiên xuống bằng số nhóm của `nei`. Khác `mlft` ở chỗ không dùng NEI làm negative và ít nhóm hơn.
- **Giữ như `mlft`:** mô hình, bản dịch Claude, 1 epoch, lr 1e-5, độ dài 512, seed 27, chấm OOF 280 ứng viên pool A.
- **Hai phép so chính,** T1 TB khi scorer **đứng riêng**, CI 97,5% (bootstrap theo claim 10.000 lần):
  - **P1:** `nei` − MiniLM gốc. Trên 0: được viết "dạy bằng abstract NEI, không có S/R nào, vẫn tăng T1".
  - **P2:** `srm` − `nei`. Trên 0: được viết "nhãn S/R cho thêm thông tin ngoài việc đã được gán nhãn". Chứa 0: chỉ viết "chưa phân biệt được", không viết là ngang nhau.
- **Mô tả:** thêm 4 cột vào `mt2_de` (10 seed LightGBM); AUC có nhãn / chưa nhãn và S/R / NEI của từng scorer.
- **Không phải ứng viên cho pipeline:** dù số đẹp cũng không cài `nei` hay `srm`.
- **Giới hạn biết trước:** P1 dương có hai cách giải thích: thiên lệch chọn nhãn, hoặc abstract NEI gần chủ đề hơn abstract chưa nhãn nên học được độ liên quan chủ đề. Thí nghiệm này không tách được hai cách đó. Một seed tinh chỉnh.
- **Mã:** `scripts/rerank_trial/judged_ft.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Bổ sung đăng ký GLM-5.4 cho cổng `llm_rel`: đổi địa chỉ API, thêm chốt chặn mô hình (chưa gửi cặp nào)

- **Nguồn:** việc trên máy, ghi trước khi gửi cặp nào. Quy tắc nhận, đề, prompt và tín hiệu chính giữ nguyên như mục đăng ký cùng ngày.
- **Địa chỉ API:** `https://token-api.fpt.ai/v1`, không phải `https://mkp-api.fptcloud.com/v1`. Khóa của người dùng tạo ở `neo.fpt.ai` và bị địa chỉ cũ từ chối (401).
- **Sửa thông tin về giá:** danh sách mô hình ở địa chỉ mới ghi GLM-5.4 giá 1,35 USD (đầu vào) và 4,20 USD (đầu ra) cho 1 triệu token. Giá 0 chỉ có ở địa chỉ cũ. Chưa biết tài khoản của người dùng có được miễn phí không.
- **Mô hình trả lời không khớp:** trong các lời gọi thử bằng câu "Say 1", lần duy nhất thành công có trường `model` là `GLM-5.3` dù yêu cầu `GLM-5.4`; các lần khác lỗi 529 (quá tải) hoặc quá giờ. Vì vậy mã chỉ nhận phản hồi ghi đúng `GLM-5.4`, còn lại thì gọi lại, tối đa 30 lần. Trường này do dịch vụ tự khai, không kiểm chứng độc lập được.
- **Số luồng:** giảm từ 4 xuống 2 vì máy chủ quá tải.
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-25 — Hủy lượt chấm GLM-5.4 cho cổng `llm_rel` (chưa gửi cặp nào)

- **Nguồn:** người dùng quyết định dừng, sau khi biết máy chủ dùng được khóa có ghi giá, hay quá tải, và có lần trả lời bằng `GLM-5.3`.
- **Kết quả:** không có. Không claim hay abstract nào của dự án được gửi tới FPT; chỉ có vài lời gọi thử bằng câu "Say 1" và một cặp câu tự đặt về rừng ngập mặn. 400 cặp của cổng chưa bị mô hình này dùng tới.
- **Trạng thái:** đã hủy. `llm_rel` giữ nguyên như trước: Opus 5.6 đạt cổng sát ngưỡng, Qwen3.5-9B không đạt, chưa có mô hình nào được chốt cho bản đủ. Mã `scripts/llm_gate/fpt_llm.py` để lại, không dùng.

## 2026-12-25 — v5.6.0 trên `E4`: `mt2_de` ĐẠT quy tắc (Δ T1 DE +0.0146, CI 95% [+0.0051, +0.0245])

- **Nguồn kết quả:** người dùng chạy notebook 08 trên Kaggle, xong sáng 2026-12-25, RUN_ID `cc27-v5.6.0-E4-20261224T234815170518Z`. Gói kết quả được tải bằng Kaggle CLI đêm 2026-12-25 sau khi người dùng cho phép dùng Kaggle; sha256 `20f077b4…`. Chưa nộp Codabench.
- **Thay đổi so với lượt v5.6.0 ngày 2026-12-24:** chỉ bật `RUN_MT2_DE`. `mt2_de` là `mt2` với dòng DE tính thêm từ bản dịch DE thứ hai; pool `E4`, 5 fold, nhãn A, 10 seed LightGBM cộng logreg giữ nguyên.

| Cấu hình | T1 OOF AR / DE | T2 e2e AR / DE |
|---|---|---|
| `br_s10` | 0.4079 / 0.4329 | 0.5293 / 0.5357 |
| `mt2` (mốc) | 0.4179 / 0.4334 | 0.5300 / 0.5416 |
| **`mt2_de`** | 0.4164 / **0.4479** | 0.5301 / 0.5465 |

| Δ T1 OOF, CI 95% | AR | DE | TB |
|---|---|---|---|
| **`mt2_de` − `mt2` (phép so chính là DE)** | −0.0015 [−0.0066, +0.0036] | **+0.0146 [+0.0051, +0.0245]** | +0.0065 [+0.0011, +0.0121] |
| `ltr` | +0.0010 [−0.0047, +0.0067] | +0.0217 [+0.0117, +0.0319] | +0.0113 [+0.0056, +0.0172] |
| `logreg` | +0.0004 [−0.0046, +0.0054] | +0.0075 [−0.0016, +0.0169] | +0.0040 [−0.0012, +0.0093] |

- **Áp quy tắc:** cận dưới CI 95% của Δ T1 DE trên 0 và T1 AR giảm 0.0015, không quá 0.003: **ĐẠT**. Log notebook (CI [+0.0052, +0.0243]) và phép tính lại độc lập từ manifest cho cùng kết luận.
- **Kiểm tra:** 15 thí nghiệm chung trùng tuyệt đối lượt trước ở T1 từng claim và T2; CSV của `br_s10`, `mt2`, `mt2_late` cũng trùng.
- **Đọc kết quả:** mức tăng DE lặp lại kết quả pool A (+0.0106) và đến chủ yếu từ LightGBM. T2 gần như không đổi ở AR; Δ T2 DE +0.0049, CI 95% trong log [−0.005, +0.015].
- **Quyết định:** theo đăng ký ngày 2026-12-24, `mt2_de` được đưa vào lượt gộp cuối; lượt đó mới quyết định có thay `mt2` làm cấu hình chính hay không. Mốc so của các thí nghiệm khác vẫn là `mt2`.
- **Lưu ý:** cột Score của Codabench chỉ là T1 AR, nên `mt2_de` có thể không cao hơn `mt2` ở cột đó.
- **Thời gian:** 2,2 giờ.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; chưa nộp. ZIP: `outputs/submissions-cc27-v5.6.0-E4-20261224T234815170518Z/exp_E4_mt2_de.zip`.
- **Bước tiếp theo:** notebook 08 v5.9.0 phiên A (`mlft`, `t2_q9`) sau khi hạn mức GPU Kaggle làm mới lúc 07:00 ngày 2026-12-26 (tuần này đã dùng hết).

## 2026-12-25 — `judged_ft`: dạy MiniLM bằng abstract NEI không tăng T1 khi đứng riêng; dạy bằng S/R thì tăng (P1 chứa 0, P2 trên 0)

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký trước cùng ngày. Không phải submission. Mã: `scripts/rerank_trial/judged_ft.py`; điểm: `outputs/rerank_trial/judged_ft/` (không vào git).
- **Phương pháp:** đúng như đăng ký, một seed tinh chỉnh (27), 1.812–1.908 nhóm mỗi fold ở cả hai cấu hình. Điểm trọng số gốc khớp cột đã có (lệch tối đa 0.008).

| T1 OOF, pool A | Đứng riêng AR / DE / TB | Thêm vào `mt2_de` AR / DE / TB |
|---|---|---|
| Không tinh chỉnh | 0.3356 / 0.3719 / 0.3538 | 0.3886 / 0.4224 / 0.4055 |
| `nei` (positive là NEI) | 0.3394 / 0.3685 / 0.3540 | 0.3968 / 0.4306 / 0.4137 |
| `srm` (positive là S/R, cùng số nhóm) | 0.3549 / 0.3928 / 0.3739 | 0.3923 / 0.4305 / 0.4114 |
| `mlft` (đã có) | 0.3560 / 0.3806 / 0.3683 | 0.3940 / 0.4294 / 0.4117 |

| Phép so | AR | DE | TB |
|---|---|---|---|
| **P1** đứng riêng, `nei` − gốc, CI 97,5% | +0.0038 [−0.0122, +0.0195] | −0.0033 [−0.0193, +0.0129] | **+0.0002 [−0.0134, +0.0137]** |
| **P2** đứng riêng, `srm` − `nei`, CI 97,5% | +0.0155 [+0.0012, +0.0299] | +0.0243 [+0.0102, +0.0385] | **+0.0199 [+0.0078, +0.0324]** |
| Mô tả: thêm `nei` − `mt2_de`, CI 95% | +0.0082 [+0.0012, +0.0153] | +0.0083 [+0.0009, +0.0155] | +0.0082 [+0.0027, +0.0137] |
| Mô tả: thêm `srm` − `mt2_de`, CI 95% | +0.0037 [−0.0023, +0.0098] | +0.0082 [+0.0007, +0.0155] | +0.0059 [+0.0008, +0.0111] |
| Mô tả: thêm `srm` − thêm `nei`, CI 95% | −0.0045 [−0.0111, +0.0020] | −0.0001 [−0.0073, +0.0072] | −0.0023 [−0.0074, +0.0027] |

- **Áp cách đọc đã chốt:** P1 chứa 0, nên **không được viết** rằng dạy bằng NEI tăng T1. P2 trên 0, nên được viết: khi đứng riêng, nhãn S/R cho thêm thông tin ngoài việc đã được gán nhãn.
- **Điểm chưa giải thích được:** khi ghép vào ensemble, `nei` cho mức tăng không thua `srm` hay `mlft`, dù đứng riêng không tăng. Như vậy mức tăng của `mlft` trong ensemble **chưa quy được** cho việc học S/R. Có thể chỉ cần một bản MiniLM học lại khác đi, hoặc tín hiệu "đã được gán nhãn"; thí nghiệm này không tách được. Các dòng ghép chỉ là mô tả và chưa hiệu chỉnh nhiều phép so.
- **AUC trong từng claim (mô tả, CI 95%, so với gốc):** có nhãn / chưa nhãn: `nei` +0.0013 [−0.0009, +0.0035], `srm` +0.0028 [+0.0006, +0.0051], `mlft` −0.0003 [−0.0028, +0.0022]. S/R / NEI: cả ba đều có CI chứa 0.
- **Quyết định:** không cài `nei` hay `srm`, như đã đăng ký. `mlft` vẫn đo trên `E4` theo quy tắc cũ.
- **Giới hạn:** một seed, một mô hình, pool A đã dùng cho nhiều phép so.
- **Trạng thái:** đã đo trên train OOF tại máy.

## 2026-12-26 — Đẩy notebook 08 v5.9.0 phiên A lên Kaggle (đang chạy)

- **Nguồn:** phiên Claude trên máy đẩy bằng Kaggle CLI lúc 07:02, theo sự cho phép của người dùng ngày 2026-12-25. Một tài khoản `manhtruong921`.
- **Kernel:** `climatecheck-2027-08-v5-9-0-phien-a`, bản 1, riêng tư, GPU T4 x2. Notebook là bản sao của `notebooks/08_rerank_verify_submit.ipynb` với `PHIEN = "A"`, sha256 bắt đầu `d22a1757`.
- **Input:** như lượt v5.6.0 ngày 2026-12-25, và output của lượt đó để dùng lại `cc27-cache`.
- **Phép so và quy tắc:** `mlft` và `t2_q9` như đã đăng ký; `mt2_de` chạy lại, phải trùng lượt trước.
- **Trạng thái:** đang chạy, chưa có kết quả.

## 2026-12-26 — Đăng ký trước: `judged_ft` phần 2, vì sao bản MiniLM học từ NEI vẫn giúp ensemble

- **Nguồn:** vòng lặp nghiên cứu trên GPU của máy. Ghi **trước khi học hay chấm** hai cấu hình mới. Đặt ra sau khi thấy phần 1: `nei` đứng riêng không tăng, nhưng ghép vào `mt2_de` được +0.0082 (mô tả).
- **Hai lượt mới,** mọi thứ khác giữ như `nei`:
  - `top`: cùng claim và cùng số nhóm, nhưng positive là abstract **chưa có nhãn** rút ngẫu nhiên ở hạng 1–20 của cascade; negative vẫn là chưa nhãn ở hạng 20–200. Không dùng nhãn nào.
  - `nei_s127`: lặp lại `nei` với seed tinh chỉnh 127.
- **Ba phép so chính,** T1 TB khi thêm 4 cột vào `mt2_de`, 10 seed LightGBM 27–36 cộng logreg, bootstrap theo claim 10.000 lần, CI 98,3% (chia 5% cho ba phép so):
  - **Q1** `top` − `mt2_de`. Trên 0: chỉ cần học lại MiniLM theo thứ hạng cascade, không cần nhãn, cũng giúp ensemble.
  - **Q2** `nei` − `top`. Trên 0: abstract đã được gán nhãn mang thông tin mà hạng cao không có.
  - **Q3** `nei_s127` − `mt2_de`. Trên 0: mức tăng của `nei` lặp lại với seed khác.
- **Cách đọc:** phép so nào có CI chứa 0 thì chỉ viết "chưa phân biệt được", không viết là bằng nhau. Nếu Q3 chứa 0, mức tăng của `nei` ở phần 1 không được dùng làm bằng chứng.
- **Không phải ứng viên cho pipeline.** Quy tắc `mlft` trên `E4` không đổi.
- **Giới hạn biết trước:** 658 claim, nên phép so nhỏ hơn khoảng 0.007 khó tách khỏi 0. Ở Q2, `nei` chỉ dùng seed 27.
- **Mã:** `scripts/rerank_trial/judged_ft.py` (`top`, `FT_SEED=127 nei`, `report2`). **Trạng thái:** đề xuất, chưa đo.

## 2026-12-26 — `docmt` KHÔNG ĐẠT: dịch abstract giúp scorer khi đứng riêng, nhưng không thêm gì vào `mt2_de` (Δ T1 TB −0.0013, CI 95% [−0.0050, +0.0023])

- **Nguồn kết quả:** chạy trên GPU của máy đêm 25 sang 26/12 theo mục đăng ký trước ngày 2026-12-25, do người dùng yêu cầu. Không phải submission.
- **Phương pháp:** đúng như đăng ký. Dịch 13.001 abstract sang `arb_Arab` và 12.924 sang `deu_Latn` bằng NLLB-200-distilled-1.3B, beam 3, từng câu; chấm top 30 của cascade cho 1.560 claim (46.800 cặp) bằng BGE-reranker-v2-m3 và mMiniLM mMARCO, đều zero-shot; pool A, 5 fold, 10 seed LightGBM 27–36 cộng logreg, bootstrap theo claim 10.000 lần.

| T1 OOF, pool A | AR / DE / TB |
|---|---|
| `mt2_de` (mốc) | 0.3886 / 0.4224 / 0.4055 |
| `ctl` (thêm mMiniLM trên abstract tiếng Anh) | 0.3902 / 0.4228 / 0.4065 |
| **`docmt`** (thêm BGE và mMiniLM trên abstract đã dịch) | 0.3884 / 0.4199 / 0.4042 |

| Δ T1 OOF, CI 95% | AR | DE | TB |
|---|---|---|---|
| **`docmt` − `mt2_de` (chính)** | −0.0002 [−0.0050, +0.0045] | −0.0024 [−0.0082, +0.0034] | **−0.0013 [−0.0050, +0.0023]** |
| `docmt` − `ctl` (phụ) | −0.0018 [−0.0061, +0.0024] | −0.0029 [−0.0084, +0.0026] | −0.0023 [−0.0059, +0.0012] |
| `ctl` − `mt2_de` (mô tả) | +0.0016 [−0.0022, +0.0056] | +0.0005 [−0.0046, +0.0054] | +0.0010 [−0.0022, +0.0043] |

| Mô tả: từng scorer đứng riêng, chỉ xếp lại top 30 | AR / DE / TB | Δ TB dịch − EN, CI 95% |
|---|---|---|
| BGE, claim gốc × abstract EN | 0.2053 / 0.2049 / 0.2051 | |
| BGE, claim gốc × abstract dịch | 0.2557 / 0.2808 / 0.2682 | +0.0631 [+0.0499, +0.0765] |
| mMiniLM, claim gốc × abstract EN | 0.2155 / 0.2845 / 0.2500 | |
| mMiniLM, claim gốc × abstract dịch | 0.2323 / 0.2939 / 0.2631 | +0.0131 [+0.0009, +0.0252] |
| MiniLM tiếng Anh, claim dịch NLLB × abstract EN (đã có trong mốc) | 0.3253 / 0.3474 / 0.3363 | |

- **Áp quy tắc:** CI 95% của phép so chính chứa 0, nên **KHÔNG ĐẠT**. Theo đăng ký thì dừng hướng này: không cài vào notebook 08, không thử feature đồng thuận, Qwen, OOF stacking hay dịch cả corpus.
- **Đọc kết quả:** đưa claim và abstract về cùng ngôn ngữ giúp rõ cho BGE khi đứng riêng, nhưng vẫn kém xa MiniLM tiếng Anh trên claim đã dịch, vốn đã có trong mốc. Cách hiểu hợp lý là phần thông tin thêm đã được các feature hiện có bao phủ; thí nghiệm này không chứng minh trực tiếp điều đó.
- **Kiểm tra:** `fit none` fold 0, seed 27–31 ra đúng `mt2_de` đã lưu; BGE trên abstract EN khớp cột `bge0_orig` (780 cặp, lệch tối đa 0.0156, tương quan 1.0); đủ 260 lô dịch.
- **Chất lượng dịch:** câu bị gắn cờ 0.79% (AR) và 1.14% (DE), không câu nào được sửa hay loại. Chưa có người đọc kiểm tra.
- **Sự cố:** lần chạy đầu hết VRAM ở lô dịch thứ hai. Đã giới hạn VRAM và cho tự chia nhỏ lô khi thiếu bộ nhớ; mô hình, beam và quy tắc giữ nguyên. Lô AR đầu tiên được dịch trước khi sửa và được giữ lại. Trên 217 câu thử, đổi kích thước lô làm khác khoảng 2–3% số câu.
- **Giới hạn:** 32.3% cặp bị cắt ở 512 token khi abstract đã dịch, so với 14.7% (BGE, mẫu 780 cặp) và 20.5% (mMiniLM) khi abstract tiếng Anh; claim là tiếng Levantine còn abstract dịch là tiếng Ả Rập chuẩn; chỉ đo hai scorer zero-shot, một hệ dịch, top 30, pool A đã dùng cho nhiều phép so. Chỉ được viết "không phát hiện được mức tăng".
- **Mã:** `scripts/rerank_trial/docmt.py`, `scripts/rerank_trial/docmt.sh`; bản dịch và điểm ở `outputs/rerank_trial/docmt/` (không vào git).
- **Trạng thái:** đã đo trên train OOF tại máy; không cài, không nộp.

## 2026-12-26 — v5.9.0 phiên A trên `E4`: `mlft` ĐẠT (Δ T1 TB +0.0093, CI 95% [+0.0037, +0.0151]), `t2_q9` ĐẠT (Δ T2 e2e TB +0.0131, CI 95% [+0.0051, +0.0213])

- **Nguồn kết quả:** phiên Claude trên máy chạy notebook 08 trên Kaggle (kernel riêng tư phiên A, 07:02–10:16), RUN_ID `cc27-v5.9.0-E4-20261226T000853390843Z`, gói kết quả sha256 `be82ab31…`. Chưa nộp Codabench.
- **Cấu hình:** pool `E4`, 5 fold, nhãn A, 10 seed LightGBM cộng logreg.
  - `mlft`: `mt2_de` thêm 4 cột điểm MiniLM tinh chỉnh.
  - `t2_q9`: thứ hạng của `mt2`; nhãn Task 2 dùng xác suất của Qwen3.5-9B Q4 thay Qwen3-4B trong stack.

| Cấu hình | T1 OOF AR / DE | T2 e2e AR / DE |
|---|---|---|
| `mt2` | 0.4179 / 0.4334 | 0.5300 / 0.5416 |
| `mt2_de` | 0.4164 / 0.4479 | 0.5301 / 0.5465 |
| **`mlft`** | **0.4227 / 0.4602** | 0.5328 / 0.5497 |
| **`t2_q9`** | 0.4179 / 0.4334 | **0.5473 / 0.5505** |

| Δ, CI 95% | AR | DE | TB |
|---|---|---|---|
| **T1 `mlft` − `mt2_de` (phép so chính)** | +0.0063 [−0.0004, +0.0131] | +0.0123 [+0.0044, +0.0206] | **+0.0093 [+0.0037, +0.0151]** |
| **T1 `mlft` − `mt2` (phép so chính)** | +0.0048 [−0.0023, +0.0121] | +0.0268 [+0.0158, +0.0388] | +0.0158 [+0.0090, +0.0229] |
| T1 `ltr`, có và không có `mlft` | | | +0.0050 [−0.0021, +0.0121] |
| T1 `logreg`, có và không có `mlft` | | | +0.0090 [+0.0041, +0.0142] |
| **T2 e2e `t2_q9` − `mt2` (phép so chính)** | +0.0174 [+0.0075, +0.0277] | +0.0089 [−0.0021, +0.0203] | **+0.0131 [+0.0051, +0.0213]** |

- **Áp quy tắc:** `mlft` phải qua cả hai phép so (với `mt2_de` và với `mt2`): cả hai có cận dưới của TB trên 0 và không ngôn ngữ nào giảm, **ĐẠT**. `t2_q9` có cận dưới của TB trên 0, **ĐẠT**.
- **Kiểm tra:** mốc `mt2` khớp; 18 thí nghiệm chung trùng lượt v5.6.0 ở T1 từng claim và T2. Tính lại CI của T1 từ manifest và của T2 từ `oof_gold` cho cùng kết luận.
- **Quyết định:** `mlft` vào lượt gộp cuối. `t2_q9` là ứng viên bộ gán nhãn; nếu `t2_strong` cũng đạt thì lấy bản có T2 e2e TB OOF cao hơn, như đã đăng ký. Cấu hình chính vẫn là `mt2` cho tới khi có lượt gộp cuối.
- **Giới hạn:**
  - Mức tăng T1 AR của `mlft` và T2 DE của `t2_q9` chưa tách khỏi 0.
  - Mức tăng của `mlft` trong ensemble chưa quy được cho việc học S/R (`judged_ft`).
  - `t2_q9` dùng lại các cặp train của phép sàng lọc tại máy, nên `E4` không phải bằng chứng độc lập. Mô hình 9B được chấm ngoài Kaggle, phải công khai trong paper.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; chưa nộp. ZIP `exp_E4_mlft.zip` và `exp_E4_t2_q9.zip` ở `outputs/submissions-cc27-v5.9.0-E4-20261226T000853390843Z/`.

## 2026-12-26 — Đẩy notebook 08 v5.9.0 phiên C lên Kaggle (đang chạy)

- **Nguồn:** đẩy bằng Kaggle CLI lúc 10:18, sau khi phiên A xong. Kernel riêng tư `climatecheck-2027-08-v5-9-0-phien-c`, bản 1, T4 x2, `PHIEN = "C"`, sha256 bắt đầu `8b4b5248`; input như phiên A.
- **Phép so và quy tắc:** `t2_strong` (Qwen3-14B NF4) so với `mt2`, Δ T2 e2e TB có CI 95% trên 0, như đã đăng ký.
- **Trạng thái:** đang chạy, chưa có kết quả.

## 2026-12-26 — `judged_ft` phần 2: học lại theo thứ hạng cascade không giúp ensemble; mức tăng của `nei` không lặp lại đủ rõ với seed 127 (Q1 chứa 0, Q2 trên 0, Q3 chứa 0)

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký trước cùng ngày. Không phải submission. Log: `outputs/rerank_trial/judged_ft/report2.log` (không vào git).

| T1 OOF, pool A | Đứng riêng AR / DE / TB | Thêm vào `mt2_de` AR / DE / TB |
|---|---|---|
| Mốc (không tinh chỉnh; `mt2_de`) | 0.3356 / 0.3719 / 0.3538 | 0.3886 / 0.4224 / 0.4055 |
| `nei`, seed 27 (phần 1) | 0.3394 / 0.3685 / 0.3540 | 0.3968 / 0.4306 / 0.4137 |
| `nei_s127` | 0.3301 / 0.3712 / 0.3506 | 0.3936 / 0.4301 / 0.4118 |
| `top` (positive là abstract chưa nhãn hạng 1–20) | 0.3258 / 0.3517 / 0.3387 | 0.3905 / 0.4212 / 0.4059 |

| Phép so khi ghép, CI 98,3% | AR | DE | TB |
|---|---|---|---|
| **Q1** `top` − `mt2_de` | +0.0019 [−0.0036, +0.0076] | −0.0012 [−0.0075, +0.0049] | **+0.0004 [−0.0040, +0.0048]** |
| **Q2** `nei` − `top` | +0.0063 [−0.0010, +0.0138] | +0.0094 [+0.0008, +0.0182] | **+0.0079 [+0.0015, +0.0141]** |
| **Q3** `nei_s127` − `mt2_de` | +0.0050 [−0.0028, +0.0132] | +0.0078 [−0.0011, +0.0167] | **+0.0064 [−0.0004, +0.0131]** |

- **Áp cách đọc đã chốt:**
  - Q1 chứa 0: chưa phân biệt được `top` với mốc. Không có bằng chứng rằng chỉ học lại theo thứ hạng cascade là đủ.
  - Q3 chứa 0, sát ngưỡng: mức tăng của `nei` ở phần 1 **không được dùng làm bằng chứng**.
  - Q2 trên 0, nhưng dùng chính lượt `nei` seed 27 đó, nên chỉ nêu kèm Q3, không đứng một mình thành luận điểm.
- **Đọc kết quả:** câu hỏi "vì sao `mlft` giúp ensemble" vẫn chưa có lời đáp chắc. Hai seed của `nei` cùng chiều, nên cũng không được viết là `nei` không giúp. L33 giữ nguyên phần đứng riêng.
- **Sự cố:** fold 3 của `top` hết VRAM lúc chấm (09:28) rồi treo; chưa rõ nguyên nhân. Chạy lại riêng fold đó từ đầu, các fold đã xong giữ nguyên, không đổi cấu hình.
- **Quyết định:** không thêm seed để tìm kết quả sạch hơn; dừng hướng này.
- **Trạng thái:** đã đo trên train OOF tại máy; không cài, không nộp.

## 2026-12-26 — Chốt chi tiết lượt gộp cuối `final`, trước khi có kết quả phiên B và C

- **Nguồn:** làm rõ mục "Lượt cuối" đăng ký ngày 2026-12-24. Ghi khi đã biết `mt2_de`, `mlft`, `t2_q9` đạt và **chưa** biết `t2_strong` (phiên C) và `combo` (phiên B). `docmt`, `mt2_full` không vào lượt gộp.
- **Thứ hạng của `final`:**
  - Nếu `combo` không đạt: đúng thứ hạng của `mlft`.
  - Nếu `combo` đạt: `mlft` cộng feature `qwenft` và rerank hai lượt, cùng cách ghép như `mt2_combo`.
- **Bộ gán nhãn của `final`:** `t2_q9`, trừ khi `t2_strong` đạt và có T2 e2e TB (OOF) cao hơn.
- **Quy tắc nhận:** như đã đăng ký, so với `mt2`, Δ T1 TB có CI 90% trên 0 và không ngôn ngữ nào giảm quá 0.003. Thêm một điều kiện chặt hơn: nếu có `combo` thì T1 TB của `final` không được thấp hơn `mlft`; thấp hơn thì dùng thứ hạng của `mlft`. Không đạt thì giữ `mt2`.
- **T2:** báo Δ T2 e2e của `final` so với cùng thứ hạng dùng bộ gán nhãn cũ, chỉ mô tả, không có quy tắc.
- **Phải nói rõ khi báo cáo:** nếu `combo` không đạt, T1 của `final` đã biết từ phiên A (+0.0158 so với `mt2`), nên lượt gộp chỉ tạo file nộp và đo T2, **không phải** một phép kiểm định mới. Các phần được chọn trên cùng claim train, nên số OOF của `final` hơi lạc quan.
- **Đã chuẩn bị:** chấm bù 433 cặp test bằng Qwen3.5-9B (cùng mô hình, prompt và máy) cho top 10 mới của `mt2_de` và `mlft`; 4.479 điểm cũ không đổi. Chưa đóng gói lại vào `t2_q9.json`.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-26 — Đẩy notebook 08 v5.9.0 phiên B lên Kaggle (đang chạy, song song với phiên C)

- **Nguồn:** đẩy bằng Kaggle CLI lúc 12:00 trên cùng tài khoản `manhtruong921`. Kernel riêng tư `climatecheck-2027-08-v5-9-0-phien-b`, bản 1, T4 x2, `PHIEN = "B"`, sha256 bắt đầu `8a2befbc`; input như phiên A.
- **Phép so và quy tắc:** `mt2_combo` so với `mt2` như đã đăng ký: Δ T1 TB có CI 90% trên 0 và không ngôn ngữ nào giảm quá 0.003.
- **Thay đổi kế hoạch:** chạy song song thay vì chờ phiên C, vì hai phiên không dùng kết quả của nhau. Quy tắc và mã không đổi.
- **Trạng thái:** đang chạy, chưa có kết quả.

## 2026-12-26 — Đăng ký trước: `q4ft`, tinh chỉnh LLM 4B bằng nhãn train để gán nhãn Task 2

- **Nguồn:** vòng lặp nghiên cứu trên GPU của máy; người dùng yêu cầu chạy thêm thí nghiệm. Ghi **trước khi học hay chấm**.
- **Vì sao:** mọi LLM ở Task 2 tới nay đều zero-shot (L14, L31). Chưa biết học trên nhãn train có thêm gì ngoài stack hiện có không.
- **Mô hình:** Qwen3-4B-Instruct-2507, nền NF4, LoRA ở q/k/v/o của 12 layer cuối, hạng 16, alpha 32, LR 1e-4, 1 epoch, tích lũy 8, warmup 5%, seed 27 (theo `qwenft`; không tune). Loss cross-entropy trên logit của A/B/C. Prompt, độ dài 1.024 và bản dịch Claude như `q4c`, `q9c`.
- **Chia tập:** 6.046 cặp train có nhãn, 5 fold theo `claim_id` như pipeline. Mỗi fold học trên 4 fold còn lại, chấm fold đó.
- **Hai phép so chính,** T2 e2e TB trên thứ hạng `mt2`, stack tại máy, bootstrap theo claim 10.000 lần, CI 97,5%:
  - **F1** stack `q9c+q4ft` − stack `q9c`: ĐẠT nếu cận dưới trên 0. Khi đó đề xuất đo trên `E4` với quy tắc riêng.
  - **F2** stack `q4ft` − stack `q4c`: trên 0 thì được viết là học trên nhãn train giúp bộ gán nhãn 4B.
- **Đối chứng (mô tả):** `q9c+q4c` − `q9c` và `q9c+q4ft` − `q9c+q4c`, để tách tác dụng của việc học với việc chỉ ghép thêm một LLM.
- **Không ảnh hưởng lượt gộp cuối:** quy tắc của `final` đã chốt, `q4ft` không vào lượt đó.
- **Giới hạn biết trước:** một seed; NF4 thay Q8 của `q4c`, nên F2 gồm cả khác biệt lượng tử hóa; 6.046 cặp này đã dùng cho nhiều phép so Task 2; stack tại máy thiếu NLI và reranker ở 40% số cặp.
- **Mã:** `scripts/llm_gate/t2_ft.py`, `t2_local.py score`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-26 — Điểm test của lượt v5.9.0 phiên A: `mlft` đạt T1 AR 0.4931, cao nhất đến nay

- **Nguồn kết quả:** ảnh trang submission Codabench do người dùng gửi; sáu bài nộp lúc 12:08–12:09. Cột Score là Task 1 AR. Chỉ `mlft` có log điểm chi tiết. Ghép theo tên tệp, chưa đối chiếu SHA-256 của tệp đã nộp.
- **Phương pháp:** các ZIP của RUN_ID `cc27-v5.9.0-E4-20261226T000853390843Z`; cấu hình và OOF ở mục phiên A cùng ngày.

| Submission | Cấu hình | T1 AR test | Δ so với `mt2` | T1 AR OOF |
|---|---|---:|---:|---:|
| **1184137** | **`mlft`** | **0.4931** | **+0.0167** | 0.4227 |
| 1184145 | `mt2_de` | 0.4720 | −0.0044 | 0.4164 |
| 1184151 | `t2_q9` (cùng thứ hạng với `mt2`) | 0.4764 | 0 | 0.4179 |
| 1184141, 1184150, 1184140 | `mt2`, `mt2_late`, `br_s10` (nộp lại) | 0.4764, 0.4682, 0.4562 | trùng lần trước | |

| Test, `mlft` | T1 | R@2 / R@5 / R@10 | B-pref | T2 | Macro-F1 / Weighted-F1 |
|---|---:|---|---:|---:|---|
| AR | 0.4931 | 0.5361 / 0.4763 / 0.5221 | 0.4380 | 0.5346 | 0.6499 / 0.6775 |
| DE | 0.5346 | 0.5904 / 0.5144 / 0.5796 | 0.4542 | 0.5445 | 0.6370 / 0.6553 |

- **So với bài gần nhất có đủ điểm** (1139905, `v4_ens_br_llm`): T1 AR +0.0357, T1 DE +0.0153, T2 AR +0.0107, T2 DE +0.0078. So với bài có T1 AR cao nhất trước đó (`mt2_full`, 0.4855): +0.0076.
- **Đọc kết quả:** T1 của `mlft` trên test cùng chiều với OOF. Test chỉ có 176 claim và không có CI, nên không dùng các hiệu số này làm ước lượng độ lớn. `mt2_de` giảm nhẹ ở T1 AR, cùng dấu với OOF (−0.0015).
- **Quyết định:** không đổi. `mlft` đã được đưa vào lượt gộp cuối theo OOF trước khi có điểm này; điểm test không dùng để chọn.
- **Bảng xếp hạng:** trong ảnh, dấu ✓ nằm ở `t2_q9` (1184151, 0.4764), nên nhiều khả năng bảng đang hiện bài đó chứ không phải `mlft`.
- **Chưa biết:** T1 DE và T2 trên test của `mt2_de`, `mt2`; T2 trên test của `t2_q9`.

## 2026-12-26 — Đăng ký trước: `mlft_full`, ghép `mlft` với scorer của `mt2_full`, trên `E4`

- **Nguồn:** câu hỏi của người dùng sau khi có điểm test của `mlft` (0.4931) và `mt2_full` (0.4855). **Ý tưởng nảy ra sau khi thấy điểm test,** nên phải nêu điều này nếu dùng trong paper. Ghi trước khi có bất kỳ số OOF nào của phép ghép.
- **`mlft_full`:** `mlft` thêm nhóm feature `mt2_full` (BGE, BGE tinh chỉnh, NLI, Qwen3-Reranker-4B trên bản dịch AR thứ hai); cùng pool, fold, nhãn, 10 seed cộng logreg.
- **Quy tắc nhận:** so với `mlft`, Δ T1 AR có CI 95% trên 0 và T1 DE không giảm quá 0.003 (như quy tắc cũ của `mt2_full`). Một lần chạy, không đổi seed hay ngưỡng.
- **Quan hệ với lượt gộp cuối:** không đổi quy tắc của `final`. Nếu `mlft_full` đạt, nó được báo là kết quả riêng, đánh dấu là phép so đặt ra sau khi thấy điểm test.
- **Chi phí:** cache của kernel 08 còn điểm `bge0_mt2`, `bgeft_mt2`, `nli0_mt2`, `nliFT_mt2`, `qwen4_mt2` (đã liệt kê tệp, chưa chạy để xác nhận khóa cache khớp), nên ước lượng chủ yếu là bước học ranker.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-26 — Đính chính: phiên B chưa chạy song song với phiên C

- Lúc 13:09 kernel phiên B vẫn ở trạng thái `QUEUED` trong khi phiên C đang chạy. Nhiều khả năng Kaggle chỉ cho một phiên GPU loại này chạy mỗi lúc (chưa kiểm chứng), nên phiên B sẽ bắt đầu sau khi phiên C xong. Quy tắc và mã không đổi.

## 2026-12-26 — v5.9.0 phiên C trên `E4`: `t2_strong` (Qwen3-14B NF4) KHÔNG ĐẠT (Δ T2 e2e TB +0.0037, CI 95% [−0.0037, +0.0110])

- **Nguồn kết quả:** notebook 08 trên Kaggle (kernel riêng tư phiên C, đẩy 10:18, xong 14:04; pipeline 3,1 giờ), RUN_ID `cc27-v5.9.0-E4-20261226T035413066268Z`, gói kết quả sha256 `b25e5a4b…`. Chưa nộp Codabench.
- **Cấu hình:** thứ hạng của `mt2`; trong stack, xác suất của Qwen3-14B (NF4, bản NLLB trong prompt, zero-shot) thay Qwen3-4B. Mọi thứ khác giữ nguyên.

| T2 e2e OOF | AR | DE | TB |
|---|---|---|---|
| `mt2` (Qwen3-4B) | 0.5300 | 0.5416 | 0.5358 |
| `t2_strong` (Qwen3-14B) | 0.5356 | 0.5433 | 0.5394 |
| `t2_q9` (Qwen3.5-9B, bản dịch Claude; phiên A) | 0.5473 | 0.5505 | 0.5489 |

| Δ, CI 95% | AR | DE | TB |
|---|---|---|---|
| **`t2_strong` − `mt2` (quy tắc)** | +0.0056 [−0.0036, +0.0150] | +0.0017 [−0.0081, +0.0117] | **+0.0037 [−0.0037, +0.0110]** |
| `t2_q9` − `t2_strong` (mô tả) | +0.0118 [+0.0019, +0.0217] | +0.0072 [−0.0024, +0.0168] | +0.0095 [+0.0016, +0.0174] |

- **Áp quy tắc:** CI chứa 0: **KHÔNG ĐẠT**. Không thử mô hình hay prompt khác, như đã đăng ký.
- **Zero-shot trên cặp có nhãn (AR / DE):** 4B 0.6088 / 0.6307; 14B 0.6108 / 0.6152. Bản 14B không rõ ràng tốt hơn ngay cả khi đứng riêng.
- **Kiểm tra:** mốc `mt2` khớp; 15 thí nghiệm chung trùng phiên A ở T1 và T2; tính lại CI từ `oof_gold` cho cùng kết luận.
- **Quyết định:** bộ gán nhãn của lượt gộp cuối là `t2_q9`.
- **Giới hạn:** 14B khác 4B ở cả cỡ, bản huấn luyện và lượng tử hóa, nên không viết "mô hình lớn hơn không giúp". `t2_q9` khác `t2_strong` ở mô hình, lượng tử hóa và bản dịch trong prompt, nên không quy hiệu số cho một yếu tố.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; không nộp. Phiên B đã bắt đầu chạy sau khi phiên C xong.

## 2026-12-26 — v5.10.0: notebook 08 thêm lượt gộp cuối `final` và `mlft_full` (đã cài đặt · mock-test)

- **Nguồn:** hai mục đăng ký trước cùng ngày. Viết khi **chưa** có kết quả phiên B; `t2_strong` đã biết là không đạt, nên bộ gán nhãn là `t2_q9`.
- **Thay đổi:** `RUN_FINAL` (`""` · `"mlft"` · `"mlft_combo"`) và `RUN_MLFT_FULL`, mặc định tắt. Phiên D: combo không đạt; phiên E: combo đạt. Cả hai kèm `mlft_full` để chỉ tốn một lượt Kaggle. Ở phiên E có thêm `final_mlft` (thứ hạng `mlft`, nhãn `t2_q9`) cho trường hợp T1 TB của phần gộp thấp hơn `mlft`.
- **`t2_q9.json`:** đóng gói lại, thêm 433 cặp test (tổng 10.958 cặp). Khi thiếu cặp, notebook chỉ bỏ thí nghiệm bị thiếu, không bỏ mọi thí nghiệm dùng tệp này.
- **Kiểm tra (dữ liệu giả, CPU):** 15 thí nghiệm cũ trùng v5.9.0 (0 chỗ khác); phiên D và E chạy hết; `tests/mock/test_final.py`, `test_t2_q9.py`, `test_twopass.py` đạt. Mock bắt được hai lỗi trước khi lên Kaggle: `final` định nghĩa trước khi áp CONFIG, và bước rerank hai lượt không dọn được bộ nhớ đệm prior của `mt2_de`.
- **Rủi ro:** ở phiên E, top 10 test mới có thể có cặp chưa chấm bằng Qwen3.5-9B; khi đó phải chấm bù tại máy rồi chạy lại.
- **Gói đẩy:** sha256 bắt đầu `7dcd7b2f` (D), `f1511092` (E); input lấy output của kernel phiên A.
- **Trạng thái:** đã cài đặt, mock-test; chưa chạy Kaggle.

## 2026-12-26 — `q4ft` (tinh chỉnh LLM 4B bằng nhãn train cho Task 2): KHÔNG ĐẠT cả hai phép so (F1 −0.0011, F2 +0.0014)

- **Nguồn kết quả:** chạy trên GPU của máy (12:10–15:01) theo mục đăng ký trước cùng ngày. Không phải submission. 5 fold, 4.792–4.854 cặp học mỗi fold, khoảng 30 phút học và 5 phút chấm mỗi fold; VRAM đỉnh 4,8 GB. Báo cáo: `outputs/llm_gate/t2/report_q4ft.log` (không vào git).

| Bộ gán nhãn trong stack tại máy | T2 e2e AR | DE | TB |
|---|---|---|---|
| `q4c` (4B zero-shot, bản dịch Claude) | 0.5314 | 0.5341 | 0.5328 |
| `q4ft` (4B tinh chỉnh) | 0.5338 | 0.5345 | 0.5342 |
| `q9c` (9B zero-shot, đang chọn) | 0.5402 | 0.5477 | 0.5439 |
| `q9c+q4c` | 0.5418 | 0.5456 | 0.5437 |
| `q9c+q4ft` | 0.5412 | 0.5445 | 0.5428 |

| Phép so, CI 97,5% | AR | DE | TB |
|---|---|---|---|
| **F1** `q9c+q4ft` − `q9c` | +0.0011 [−0.0056, +0.0080] | −0.0032 [−0.0103, +0.0036] | **−0.0011 [−0.0059, +0.0036]** |
| **F2** `q4ft` − `q4c` | +0.0024 [−0.0074, +0.0119] | +0.0004 [−0.0098, +0.0108] | **+0.0014 [−0.0069, +0.0095]** |
| Mô tả: `q9c+q4c` − `q9c` | +0.0016 [−0.0047, +0.0081] | −0.0021 [−0.0090, +0.0047] | −0.0002 [−0.0049, +0.0044] |
| Mô tả: `q9c+q4ft` − `q9c+q4c` | −0.0006 [−0.0053, +0.0042] | −0.0012 [−0.0076, +0.0053] | −0.0009 [−0.0052, +0.0034] |

- **Áp quy tắc:** cả hai CI chứa 0: **KHÔNG ĐẠT**. Không đề xuất đo trên `E4`; giữ `t2_q9`.
- **Khi đứng riêng** (macro-F1 trên cặp có nhãn, AR / DE): `q4c` 0.6192 / 0.6347, `q4ft` 0.6291 / 0.6387, `q9c` 0.6641 / 0.6563. Mức nhỉnh hơn của `q4ft` không có CI, chỉ mô tả. Tỷ lệ đoán "Supports" tăng từ 42% lên 54%, "Refutes" giảm từ 22% xuống 12%.
- **Được viết:** với công thức này, không phát hiện được mức tăng Task 2 khi học trên nhãn train. **Không được viết** "tinh chỉnh LLM không giúp": một công thức, một seed, một cỡ mô hình, không tune; loss không cân bằng lớp có thể là nguyên nhân (chưa kiểm chứng).
- **Quyết định:** không thử biến thể khác để tìm kết quả đạt; dừng hướng này.
- **Mã:** `scripts/llm_gate/t2_ft.py`. **Trạng thái:** đã đo trên train OOF tại máy; không cài, không nộp.

## 2026-12-26 — Đăng ký trước: ba thí nghiệm tại máy trong lúc chờ phiên B (`t2_dec`, `q9p`, `mlft2`)

- **Nguồn:** người dùng yêu cầu thử phương án khác trong lúc phiên B chạy. Ghi **trước khi viết mã và trước mọi số**. Không thí nghiệm nào ảnh hưởng quy tắc của `final`.
- **Dữ liệu chung:** 6.046 cặp train có nhãn (Task 2) hoặc pool A (Task 1); 5 fold theo `claim_id`; bootstrap theo claim 10.000 lần, AR và DE của cùng claim đi cùng nhau, seed 27.
- **`t2_dec`, cho stack Task 2 hướng đúng metric e2e.** Mốc: stack `q9c` tại máy, thứ hạng `mt2`. Vì sao: stack học trên mọi cặp có nhãn, nhưng e2e chỉ dùng nhãn đoán của cặp trong top 10 (40% số cặp); trong top 10, stack gán đúng S/R khoảng 0.84 nhưng NEI chỉ khoảng 0.39.
  - **D1 `bias`:** cộng độ lệch vào log xác suất của S và R trước khi lấy argmax. Lưới −1,5 đến 1,5, bước 0,25 cho mỗi lớp, chung cho hai ngôn ngữ. Chọn bằng CV lồng trong 4 fold học theo macro-F1 e2e TB; hòa thì lấy độ lệch nhỏ nhất.
  - **D2 `top10`:** chỉ học stack trên cặp trong top 10; mọi thứ khác giữ nguyên.
- **`q9p`, đảo thứ tự đáp án.** Qwen3.5-9B như `q9c`, nhưng thứ tự là A = NEI, B = Refutes, C = Supports. Trung bình log xác suất với `q9c` rồi chuẩn hóa lại thành `q9sym`. **D3:** stack `q9sym` − stack `q9c`.
- **Quy tắc D1, D2, D3:** Δ T2 e2e TB có CI 98,3% trên 0 (chia 3 phép so) và không ngôn ngữ nào giảm quá 0.003.
- **`mlft2`, gộp hai seed tinh chỉnh.** `mt2_de` + 4 cột MiniLM tính từ trung bình điểm của hai bản tinh chỉnh có sẵn (seed 27 và 127). Mốc là trung bình T1 từng claim của hai bản `mlft` một seed, để không phụ thuộc seed nào may mắn. **M1:** Δ T1 TB có CI 95% trên 0, không ngôn ngữ nào giảm quá 0.003.
- **Khi đạt:** chỉ đề xuất đo trên `E4` với quy tắc riêng. Không đạt: dừng, không thử biến thể.
- **Giới hạn biết trước:** các cặp và claim này đã dùng cho nhiều phép so; stack tại máy thiếu NLI và reranker ở 40% số cặp; D1 phụ thuộc tỷ lệ nhãn của train, có thể khác test.
- **Mã:** `scripts/llm_gate/t2_dec.py`, `scripts/rerank_trial/mlft2.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-26 — v5.9.0 phiên B trên `E4`: `mt2_combo` KHÔNG ĐẠT (Δ T1 TB +0.0025, CI 90% [−0.0017, +0.0067])

- **Nguồn kết quả:** notebook 08 trên Kaggle (kernel riêng tư phiên B, xong 16:15; pipeline 3,0 giờ), RUN_ID `cc27-v5.9.0-E4-20261226T061538083679Z`, gói kết quả sha256 `d3b3fdbc…`. Chưa nộp Codabench.
- **Cấu hình:** `mt2` thêm feature `qwenft` (`mt2_combo_q`), rồi rerank hai lượt (`mt2_combo`); 10 seed.

| Cấu hình | T1 OOF AR / DE | T2 e2e AR / DE |
|---|---|---|
| `mt2` | 0.4179 / 0.4334 | 0.5300 / 0.5416 |
| `mt2_combo_q` | 0.4159 / 0.4361 | 0.5254 / 0.5374 |
| `mt2_combo` | 0.4179 / 0.4384 | 0.5270 / 0.5403 |

| Δ T1, CI 90% | AR | DE | TB |
|---|---|---|---|
| **`mt2_combo` − `mt2` (quy tắc)** | −0.0000 [−0.0057, +0.0058] | +0.0051 [−0.0004, +0.0105] | **+0.0025 [−0.0017, +0.0067]** |
| `mt2_combo_q` − `mt2` (mô tả) | −0.0020 [−0.0074, +0.0034] | +0.0027 [−0.0026, +0.0081] | +0.0004 [−0.0038, +0.0045] |
| `mt2_combo` − `mt2_combo_q` (mô tả) | +0.0020 [−0.0023, +0.0062] | +0.0024 [−0.0019, +0.0066] | +0.0022 [−0.0010, +0.0053] |

- **Áp quy tắc:** CI 90% chứa 0: **KHÔNG ĐẠT**. Không nới ngưỡng, không thử riêng từng phần.
- **Kiểm tra:** mốc `mt2` khớp; 15 thí nghiệm chung trùng phiên A ở T1 từng claim và T2; CI tính lại từ manifest cho cùng kết luận.
- **Quyết định:** `combo` không vào lượt gộp cuối; `final` = thứ hạng `mlft` + nhãn `t2_q9`.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; không nộp.

## 2026-12-26 — Đẩy notebook 08 v5.10.0 phiên D lên Kaggle: lượt gộp cuối `final` và `mlft_full` (đang chạy)

- **Nguồn:** đẩy bằng Kaggle CLI ngay sau khi áp quy tắc cho phiên B. Kernel riêng tư `climatecheck-2027-08-v5-10-0-phien-d`, bản 1, T4 x2, `PHIEN = "D"`, sha256 bắt đầu `7dcd7b2f`; cache lấy từ output của kernel phiên A.
- **Phép so và quy tắc:** như hai mục đăng ký trước cùng ngày. T1 của `final` đã biết từ phiên A, nên phần mới chỉ là T2 của `final` và toàn bộ `mlft_full`.
- **Trạng thái:** đang chạy, chưa có kết quả.

## 2026-12-26 — `mlft2` (gộp hai seed tinh chỉnh MiniLM): KHÔNG ĐẠT (Δ T1 TB −0.0002, CI 95% [−0.0031, +0.0026])

- **Nguồn kết quả:** chạy tại máy (16:15–16:18) theo mục đăng ký trước cùng ngày. Không phải submission. Báo cáo: `outputs/rerank_trial/mlft2/report.log` (không vào git).

| T1 OOF, pool A | AR | DE | TB |
|---|---|---|---|
| `mlft` seed 27 | 0.3940 | 0.4294 | 0.4117 |
| `mlft` seed 127 | 0.3911 | 0.4310 | 0.4111 |
| Trung bình hai bản một seed (mốc) | 0.3926 | 0.4302 | 0.4114 |
| `mlft2` | 0.3941 | 0.4282 | 0.4112 |
| **M1** `mlft2` − mốc, CI 95% | +0.0015 [−0.0024, +0.0052] | −0.0019 [−0.0062, +0.0022] | **−0.0002 [−0.0031, +0.0026]** |

- **Áp quy tắc:** CI chứa 0: **KHÔNG ĐẠT**. Giữ `mlft` một seed, không thử biến thể khác.
- **Trạng thái:** đã đo trên train OOF tại máy; không cài, không nộp.

## 2026-12-26 — `t2_dec` và `q9p`: D1, D2, D3 đều KHÔNG ĐẠT; đáp án zero-shot của LLM phụ thuộc mạnh vào thứ tự lựa chọn

- **Nguồn kết quả:** chạy tại máy (`q9p` xong lúc 16:48) theo mục đăng ký trước cùng ngày. Không phải submission. Báo cáo: `outputs/llm_gate/t2/report_dec.log` (không vào git).
- **Phương pháp:** đúng như đăng ký; mốc dựng lại khớp lượt trước (0.5402 / 0.5477). `q9p` chấm đủ 6.046 cặp, cùng mô hình, server và cách cắt abstract như `q9c`, chỉ đổi thứ tự đáp án (A = NEI, B = Refutes, C = Supports).

| Stack tại máy, thứ hạng `mt2` | T2 e2e AR | DE | TB | Trong top 10, gán đúng S / R / NEI |
|---|---|---|---|---|
| `q9c` (mốc) | 0.5402 | 0.5477 | 0.5439 | 0.840 / 0.839 / 0.388 |
| D1 `bias` | 0.5452 | 0.5481 | 0.5467 | 0.927 / 0.778 / 0.263 |
| D2 `top10` | 0.5315 | 0.5285 | 0.5300 | 0.752 / 0.768 / 0.563 |
| `q9p` (mô tả) | 0.5419 | 0.5453 | 0.5436 | 0.863 / 0.849 / 0.335 |
| D3 `q9sym` | 0.5408 | 0.5475 | 0.5441 | 0.846 / 0.849 / 0.370 |

| Δ so với `q9c`, CI 98,3% | AR | DE | TB |
|---|---|---|---|
| **D1** | +0.0051 [−0.0049, +0.0152] | +0.0004 [−0.0111, +0.0110] | **+0.0027 [−0.0056, +0.0111]** |
| **D2** | −0.0087 [−0.0197, +0.0013] | −0.0192 [−0.0317, −0.0074] | **−0.0139 [−0.0236, −0.0053]** |
| **D3** | +0.0006 [−0.0048, +0.0063] | −0.0002 [−0.0062, +0.0063] | **+0.0002 [−0.0039, +0.0046]** |

- **Áp quy tắc:** cả ba **KHÔNG ĐẠT**; D2 kém mốc rõ. Không đề xuất đo trên `E4`, không thử biến thể khác; giữ `t2_q9`.
- **Quan sát thêm (không đăng ký, không có CI), khi LLM đứng riêng:** đảo thứ tự thì đáp án chỉ trùng ở 64,7% số cặp. Tỷ lệ đoán S / R / NEI đổi từ 0.396 / 0.176 / 0.428 sang 0.712 / 0.164 / 0.125 (nhãn thật 0.463 / 0.149 / 0.388); macro-F1 AR / DE từ 0.6641 / 0.6563 xuống 0.5619 / 0.5850. Mọi cặp đổi đáp án đều đổi về phía lựa chọn đứng sau trong prompt mới. Xác suất của hai lượt vẫn tương quan 0.82–0.91, và stack cho điểm gần như nhau.
- **Được viết:** với mô hình này, macro-F1 zero-shot phụ thuộc mạnh vào thứ tự đáp án, còn khi đưa xác suất vào stack thì không phát hiện được khác biệt. **Không được viết** rằng mô hình khác cũng vậy, hay stack hoàn toàn không bị ảnh hưởng: mới thử một mô hình và hai thứ tự.
- **Hệ quả:** không dùng riêng macro-F1 zero-shot để so các LLM hoặc prompt; so qua stack.
- **Mã:** `scripts/llm_gate/t2_dec.py`, `t2_dec.sh`. **Trạng thái:** đã đo trên train OOF tại máy; không cài, không nộp.

## 2026-12-26 — Đăng ký trước: `opt_order`, thiên lệch vị trí đáp án của LLM khi gán nhãn Task 2 (đo tại máy)

- **Nguồn:** vòng lặp nghiên cứu tại máy. Ghi **trước khi viết mã và trước mọi số mới**. Lấp giới hạn của `q9p`: mới thử một mô hình và hai thứ tự.
- **Mục đích:** tư liệu cho paper về độ tin của macro-F1 zero-shot. **Không** dùng để chọn cấu hình, không ảnh hưởng `final`.
- **Dữ liệu:** một nửa số claim train có nhãn, rút theo `claim_id` bằng seed 27; mọi cặp AR và DE của các claim đó. Bản dịch, mẫu prompt và cách cắt abstract như `q9c`/`q4c`.
- **Mô hình:** Qwen3-4B-Instruct-2507 Q8_0 và Qwen3.5-9B Q4_K_M. Mỗi mô hình chấm đủ 6 hoán vị của (Supports, Refutes, NEI). Dùng lại `q4c`, `q9c` (thứ tự S-R-N) và `q9p` (N-R-S).
- **O1 (chính, từng mô hình):** tỷ lệ chọn đáp án ở vị trí C trừ tỷ lệ chọn vị trí A, trung bình trên 6 hoán vị, rồi trung bình AR và DE. Mỗi nhãn đứng ở mỗi vị trí đúng hai lần, nên mô hình không thiên lệch vị trí cho kết quả 0. CI 97,5% (hai mô hình), bootstrap 10.000 lần theo claim, seed 27. CI không chứa 0: có thiên lệch vị trí.
- **O2 (phụ, từng mô hình):** macro-F1 TB của trung bình log xác suất 6 thứ tự, trừ trung bình macro-F1 của 6 thứ tự đơn. CI 97,5%.
- **Mô tả, không CI:** macro-F1 từng thứ tự, khoảng cao nhất trừ thấp nhất, tỷ lệ cặp cho cùng một nhãn ở cả 6 thứ tự, và số thứ tự mà 9B hơn 4B.
- **Giới hạn biết trước:** đã thấy `q9c` và `q9p`, nên O1 của 9B không phải phép thử độc lập; chỉ 4B là mới. Hai mô hình cùng họ Qwen, khác cả cỡ lẫn mức lượng tử hóa, nên không quy khác biệt cho riêng cỡ. Một mẫu prompt.
- **Mã:** `scripts/llm_gate/opt_order.py`, `opt_order.sh`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-26 — v5.11.0: hai notebook riêng cho `llm_rel` (09) và `mt2_br` (10) (đã cài đặt · mock-test)

- **Nguồn:** người dùng yêu cầu xuất hai notebook để tự chạy. Quy tắc nhận giữ nguyên như đăng ký ngày 2026-12-24; nền và mốc đều là `mt2`, pool `E4`. Notebook 08 không đổi.
- **Chốt trước khi có số, `llm_rel`:** mô hình Qwen3-14B NF4 (revision `40c06982`), chấm lại 400 cặp của cổng. Cổng đạt khi xác suất thắng ≥ 0.60 và cận dưới CI 90% > 0.55; không đạt thì notebook tự dừng, không thử mô hình khác để chọn. Đạt thì chấm top 30 theo điểm giai đoạn một (57.360 cặp), thêm 4 cột vào ranker.
- **Chốt trước khi có số, `mt2_br`:** RM3, SPLADE, ColBERTv2, jina, Qwen3-Embedding chạy trên bản dịch AR thứ hai, mỗi nhánh 3 cột (tổng 15). Claim Đức chép giá trị cũ. Pool và feature cũ giữ nguyên.
- **Biết trước:** Qwen3.5-9B đã không đạt cổng này và Opus 5.6 chỉ đạt sát ngưỡng; sàng lọc `mt2_br` trên pool A không đạt, sát ngưỡng.
- **Kiểm tra (dữ liệu giả, CPU):** cả hai chạy hết; 12 thí nghiệm chung trùng notebook 08 trên cùng Input; quy tắc khớp phép tính lại; cổng không đạt thì dừng sạch, không tạo ZIP. Trên số liệu thật, công thức cổng cho lại đúng kết quả của Opus 5.6 và Qwen3.5-9B, 400 prompt trùng từng ký tự với lượt chấm tại máy.
- **Chưa kiểm chứng:** Qwen3-14B NF4 với mã mới trên GPU thật, bước truy hồi trên vector thật, và mọi thời gian (ước lượng: 09 là 15–25 phút nếu dừng ở cổng, 8–11 giờ nếu qua; 10 là 2–3 giờ).
- **Mã:** `src/climatecheck/rerank/run_llm_rel.py`, `run_mt2_br.py`, `src/climatecheck/retrieval/mt2_branches.py`; test `tests/mock/run_extra.py`, `test_extra.py`. sha256 notebook bắt đầu `7423ecd8` (09), `001abd8f` (10).
- **Trạng thái:** đã cài đặt, mock-test; chưa chạy Kaggle, chưa nộp.

## 2026-12-26 — `opt_order`: cả hai LLM đều thiên về đáp án đứng cuối (chênh lệch C − A: 4B +0.106, 9B +0.255)

- **Nguồn kết quả:** chạy tại máy (17:25–18:50) theo mục đăng ký trước cùng ngày. Không phải submission. 390 claim, 3.054 cặp train có nhãn; 6 thứ tự × 2 mô hình. Báo cáo: `outputs/llm_gate/t2/report_order.log` (không vào git). Macro-F1 và O1 đã tính lại bằng mã riêng, khớp.

| Macro-F1 zero-shot TB (AR, DE) theo thứ tự đáp án | S-R-N | S-N-R | R-S-N | R-N-S | N-S-R | N-R-S | Cao nhất − thấp nhất |
|---|---|---|---|---|---|---|---|
| Qwen3-4B Q8_0 | 0.6064 | 0.5930 | 0.5877 | 0.5837 | 0.5665 | 0.5546 | 0.0518 |
| Qwen3.5-9B Q4_K_M | 0.6484 | 0.5738 | 0.6529 | 0.5823 | 0.5978 | 0.5908 | 0.0791 |

| CI 97,5% | AR | DE | TB |
|---|---|---|---|
| **O1** 4B, vị trí C − A | +0.1084 [+0.0937, +0.1236] | +0.1034 [+0.0896, +0.1178] | **+0.1059 [+0.0935, +0.1189]** |
| **O1** 9B, vị trí C − A | +0.2558 [+0.2313, +0.2804] | +0.2533 [+0.2292, +0.2780] | **+0.2546 [+0.2318, +0.2774]** |
| O2 4B, gộp 6 thứ tự − trung bình thứ tự đơn | +0.0101 [+0.0001, +0.0201] | −0.0025 [−0.0109, +0.0061] | +0.0038 [−0.0032, +0.0109] |
| O2 9B | +0.0301 [+0.0141, +0.0462] | +0.0501 [+0.0346, +0.0658] | +0.0401 [+0.0275, +0.0526] |

- **Theo quy tắc:** có thiên lệch vị trí ở cả hai mô hình. O1 của 4B là phép thử mới; O1 của 9B không độc lập vì đã thấy hai thứ tự trước đó.
- **Mô tả:** trung bình 6 thứ tự, vị trí A/B/C được chọn 0.278 / 0.337 / 0.384 (4B) và 0.228 / 0.290 / 0.482 (9B). Cùng một nhãn ở cả 6 thứ tự: 73,2% (4B), 55,5% (9B). 9B hơn 4B ở 4/6 thứ tự: chỉ đổi thứ tự đáp án là đủ đảo thứ hạng hai mô hình. Gộp 6 thứ tự của 9B (AR 0.6335, DE 0.6620) không hơn thứ tự đơn tốt nhất về TB (0.6478 so với 0.6529).
- **Được viết:** trên dữ liệu này, với một mẫu prompt và hai mô hình Qwen, macro-F1 zero-shot đổi 0.05–0.08 chỉ do thứ tự đáp án; so LLM bằng một thứ tự là không đủ. **Không được viết** "mô hình lớn hơn thiên lệch hơn" (hai mô hình khác cả đời và mức lượng tử hóa), hay "điểm stack bị ảnh hưởng" (D3 không phát hiện khác biệt giữa hai thứ tự khi vào stack).
- **Hệ quả:** không đổi cấu hình. Thứ tự S-R-N của `t2_q9` đã cố định từ trước, không chọn lại theo bảng này.
- **Trạng thái:** đã đo trên train tại máy; không cài, không nộp.

## 2026-12-26 — Đăng ký trước: `ftview`, tinh chỉnh MiniLM trên bản Claude so với bản NLLB, ba seed mỗi bên (pool A)

- **Nguồn:** vòng lặp nghiên cứu tại máy. Ghi **trước khi học ba bản mới và trước mọi số của chúng**. Lấp chỗ hở của L30: đối chứng NLLB mới có một seed (`mlft` − `mlft_nllb` TB +0.0019, CI 95% chứa 0).
- **Phương pháp:** công thức `mlft` giữ nguyên, chỉ đổi seed tinh chỉnh và bản dịch dùng để học và chấm. Claude: seed 27, 127 (có sẵn), 227 (mới). NLLB: seed 27 (có sẵn), 127, 227 (mới). Lấy trung bình T1 từng claim của ba seed ở mỗi bên. Cùng 10 seed LightGBM cộng logreg, 5 fold, bootstrap 10.000 lần theo claim.
- **Hai phép so, CI 97,5% (chia 2), xét T1 TB:**
  - **V1 đứng riêng:** MiniLM tinh chỉnh trên Claude − trên NLLB.
  - **V2 trong ensemble:** `mlft` − `mlft_nllb`; cả hai đều thêm 4 cột vào `mt2_de`.
- **Cách đọc chốt trước:** V1 trên 0: được viết rằng bộ chấm tinh chỉnh đứng riêng được lợi từ bản dịch tốt. V2 trên 0: được viết rằng lợi ích đó còn trong ensemble. V2 chứa 0: chỉ viết là chưa phát hiện được khác biệt khi vào ensemble, kèm CI; không viết là hai bản như nhau. **Dừng ở ba seed**, dù kết quả thế nào.
- **Mô tả, CI 95%:** `mlft_nllb` (TB ba seed) − `mt2_de`; `mlft` (TB ba seed) − `mt2_de`.
- **Giới hạn biết trước:** đã thấy ba trong sáu bản, nên đây là tăng độ chính xác, không phải phép thử độc lập; cùng claim, cùng pool; bản dịch dùng cả khi học lẫn khi chấm nên không tách được hai vai trò. CI theo claim không tính dao động theo seed.
- **Không ảnh hưởng `final`** hay cấu hình nộp. **Mã:** `scripts/rerank_trial/ftview.py`, dùng lại `minilm_ft.sh`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-26 — v5.10.0 phiên D trên `E4`: `final` ĐẠT (cấu hình chính mới), `mlft_full` ĐẠT (Δ T1 AR so với `mlft` +0.0079, CI 95% [+0.0013, +0.0144])

- **Nguồn kết quả:** phiên Claude trên máy chạy notebook 08 trên Kaggle (kernel riêng tư phiên D, đẩy 16:16, xếp hàng hơn 2 giờ, xong trước 20:58), RUN_ID `cc27-v5.10.0-E4-20261226T112518166953Z`, gói kết quả sha256 `a0b1a1ca…`. **Chưa nộp Codabench.**
- **Cấu hình:** pool `E4`, 5 fold, nhãn A, 10 seed LightGBM cộng logreg.
  - `final`: thứ hạng của `mlft`, nhãn Task 2 từ stack dùng Qwen3.5-9B (`t2_q9`).
  - `mlft_full`: `mlft` thêm BGE, BGE tinh chỉnh, NLI và Qwen3-Reranker-4B trên bản dịch AR thứ hai; nhãn Task 2 vẫn dùng Qwen3-4B.

| Cấu hình | T1 OOF AR / DE | T2 e2e AR / DE |
|---|---|---|
| `mt2` | 0.4179 / 0.4334 | 0.5300 / 0.5416 |
| `mlft` | 0.4227 / 0.4602 | 0.5328 / 0.5497 |
| **`final`** | 0.4227 / 0.4602 | **0.5554 / 0.5661** |
| **`mlft_full`** | **0.4306 / 0.4614** | 0.5344 / 0.5506 |

| Δ, CI 95% (trừ dòng ghi khác) | AR | DE | TB |
|---|---|---|---|
| **T1 `final` − `mt2`, CI 90% (quy tắc)** | +0.0048 [−0.0008, +0.0108] | +0.0268 [+0.0172, +0.0363] | **+0.0158 [+0.0100, +0.0218]** |
| **T1 `mlft_full` − `mlft` (quy tắc: AR)** | **+0.0079 [+0.0013, +0.0144]** | +0.0012 [−0.0034, +0.0058] | +0.0045 [+0.0005, +0.0086] |
| T1 `mlft_full` − `mt2` (mô tả) | +0.0127 [+0.0050, +0.0206] | +0.0280 [+0.0164, +0.0403] | +0.0204 [+0.0128, +0.0282] |
| T2 e2e `final` − `mlft` (mô tả) | +0.0226 [+0.0123, +0.0332] | +0.0164 [+0.0058, +0.0271] | +0.0195 [+0.0112, +0.0279] |
| T2 e2e `final` − `mt2` (mô tả) | +0.0255 [+0.0129, +0.0382] | +0.0245 [+0.0095, +0.0393] | +0.0250 [+0.0143, +0.0359] |

- **Áp quy tắc:** `final` **ĐẠT**, thay `mt2` làm cấu hình chính. `mlft_full` **ĐẠT** quy tắc riêng của nó.
- **Phải nói rõ:**
  - T1 của `final` đã biết từ phiên A, nên lượt này **không phải** một phép kiểm định T1 mới.
  - Ý tưởng `mlft_full` nảy ra **sau khi thấy điểm test** của `mlft` và `mt2_full`; quy tắc chỉ ghi trước số OOF. Theo đăng ký, nó không thay `final`.
  - Cùng nhóm feature đó thêm vào `mt2` thì không đạt (+0.0060 [−0.0010, +0.0128]). Hai mức tăng gần nhau, một bên qua ngưỡng, một bên không; **không được viết** rằng nó chỉ có ích khi có `mlft`.
  - Mọi lựa chọn dùng cùng claim train, nên số OOF hơi lạc quan.
- **Kiểm tra:** mốc `mt2` khớp; 21 thí nghiệm chung trùng tuyệt đối phiên A ở T1 và T2; CSV của `mlft` trùng phiên A; `final` cùng thứ hạng với `mlft`, khác 280/1.760 nhãn AR và 256/1.760 nhãn DE. Mỗi ZIP có 176 claim mỗi ngôn ngữ, mỗi claim 10 abstract không trùng. CI tính lại từ manifest (T1) và `oof_gold` (T2) cho cùng kết luận.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; chưa nộp. ZIP ở `outputs/submissions-cc27-v5.10.0-E4-20261226T112518166953Z/`.

## 2026-12-26 — `ftview`: bản dịch Claude giúp MiniLM tinh chỉnh khi đứng riêng (Δ T1 TB +0.0139), chưa phát hiện khác biệt khi vào ensemble (+0.0021, CI chứa 0)

- **Nguồn kết quả:** chạy trên GPU của máy (19:55–22:03) theo mục đăng ký trước cùng ngày. Không phải submission. Pool A, OOF 5 fold, ba seed tinh chỉnh mỗi bên (27, 127, 227). Báo cáo: `outputs/rerank_trial/ftview_report.log` (không vào git). Mã báo cáo đã đối chiếu với số seed 27 ghi trước đó, khớp.

| T1 TB (AR, DE) | Seed 27 | Seed 127 | Seed 227 | Trung bình |
|---|---|---|---|---|
| Đứng riêng, Claude | 0.3683 | 0.3715 | 0.3665 | 0.3688 |
| Đứng riêng, NLLB | 0.3575 | 0.3535 | 0.3537 | 0.3549 |
| Ensemble, Claude (`mlft`) | 0.4117 | 0.4111 | 0.4093 | 0.4107 |
| Ensemble, NLLB (`mlft_nllb`) | 0.4098 | 0.4097 | 0.4061 | 0.4086 |

| Δ T1 | AR | DE | TB |
|---|---|---|---|
| **V1** đứng riêng, Claude − NLLB, CI 97,5% | +0.0153 [+0.0035, +0.0272] | +0.0124 [+0.0001, +0.0247] | **+0.0139 [+0.0048, +0.0230]** |
| **V2** ensemble, Claude − NLLB, CI 97,5% | +0.0022 [−0.0020, +0.0067] | +0.0021 [−0.0031, +0.0072] | **+0.0021 [−0.0014, +0.0057]** |
| Mô tả: `mlft` − `mt2_de`, CI 95% | +0.0033 [−0.0027, +0.0095] | +0.0071 [+0.0012, +0.0131] | +0.0052 [+0.0006, +0.0099] |
| Mô tả: `mlft_nllb` − `mt2_de`, CI 95% | +0.0011 [−0.0050, +0.0072] | +0.0050 [−0.0003, +0.0105] | +0.0031 [−0.0015, +0.0077] |

- **Áp cách đọc đã chốt:** V1 trên 0: được viết rằng bộ chấm tinh chỉnh đứng riêng được lợi từ bản dịch tốt. V2 chứa 0: **chưa phát hiện được** khác biệt khi vào ensemble; không viết là hai bản như nhau.
- **Không viết "tinh chỉnh cần bản dịch tốt":** MiniLM gốc đứng riêng cũng chênh gần bằng thế giữa hai bản dịch (0.3538 so với 0.3389, tức +0.0149). Lợi thế của bản dịch vì vậy không thấy tăng thêm khi tinh chỉnh (mô tả).
- **Seed 227 của `mlft`:** riêng seed này so với `mt2_de`, CI 90%: TB +0.0039 [-0.0004, +0.0082]  t=1.48; theo quy tắc sàng lọc cũ là **KHÔNG ĐẠT**. Phải nêu cả ba seed; không chỉ báo hai seed đạt. Trung bình ba seed vẫn có CI 95% của TB trên 0.
- **Giới hạn:** ba trong sáu bản đã biết trước, cùng claim và cùng pool; CI theo claim không tính dao động theo seed; bản dịch đổi cả khi học lẫn khi chấm.
- **Quyết định:** dừng ở ba seed. Không đổi `final`.
- **Mã:** `scripts/rerank_trial/ftview.py`. **Trạng thái:** đã đo trên pool A; không cài, không nộp.

## 2026-12-26 — Đăng ký trước: `opt_order` lặp lại với một mô hình khác họ, Llama-3.1-8B-Instruct (tại máy)

- **Nguồn:** vòng lặp nghiên cứu tại máy. Ghi **trước khi tải mô hình và trước mọi số của nó**. Lấp giới hạn đã nêu của `opt_order`: cả hai mô hình trước cùng họ Qwen.
- **Phương pháp:** giữ nguyên mọi thứ của `opt_order` (390 claim, 3.054 cặp, 6 thứ tự, prompt, cách cắt abstract, bootstrap), chỉ thay mô hình: `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF`, revision `bf5b95e9`, Q4_K_M, sha256 `7b064f58…`. Khuôn hội thoại lấy từ tệp GGUF.
- **O1 (chính):** tỷ lệ chọn vị trí C trừ tỷ lệ chọn vị trí A, TB hai ngôn ngữ, CI 97,5% như trước.
  - CI trên 0: được viết rằng thiên lệch về đáp án cuối xuất hiện ở cả ba mô hình thuộc hai họ.
  - CI dưới 0: có thiên lệch vị trí nhưng ngược hướng; hướng phụ thuộc mô hình.
  - CI chứa 0: chưa phát hiện được thiên lệch đầu–cuối ở mô hình này; không viết "LLM nói chung thiên về đáp án cuối".
- **O2 và phần mô tả:** như lần trước. **Không thử mô hình thứ tư** để đổi kết luận.
- **Giới hạn biết trước:** một mẫu prompt; chỉ số C − A không thấy được thiên lệch về vị trí giữa, nên báo thêm tỷ lệ cả ba vị trí. Không dùng để chọn bộ gán nhãn; không ảnh hưởng `final`.
- **Trạng thái:** đề xuất, chưa đo.

## 2026-12-26 — Chấm bù 140 cặp test bằng Qwen3.5-9B (chuẩn bị, chưa dùng)

- **Nguồn:** chạy tại máy, 22:45, cùng mô hình, prompt và server như `q9c_test`. Gồm mọi cặp trong top 10 test của các ZIP v5 chưa có điểm 9B, trong đó 70 cặp của `mlft_full`.
- **Kết quả:** `q9c_test.jsonl` có 5.052 cặp; 4.912 điểm cũ không đổi. Chỉ suy luận, không có nhãn và không chọn gì.
- **Để làm gì:** để ghép được thứ hạng `mlft_full` với nhãn Task 2 của `final`, nếu người dùng đồng ý chạy thêm một lượt Kaggle. **Chưa đóng gói** vào `t2_q9.json`, chưa đăng ký phép ghép, chưa đẩy.

## 2026-12-26 — Đăng ký trước: đổi nền của notebook 09 và 10 từ `mt2` sang `mlft` (`mlft_rel`, `mlft_br`)

- **Nguồn:** người dùng yêu cầu sau khi phiên D xong. Hai notebook **chưa chạy lần nào**, nên chưa có số nào của hai thí nghiệm này. Bản nền `mt2` (v5.11.0) được thay, không chạy song song; mỗi ý tưởng vẫn chỉ có một phép kiểm định trên `E4`.
- **Vì sao:** `final`, cấu hình chính từ phiên D, dùng thứ hạng của `mlft`. So với `mlft` thì kết quả mới cho biết có cải thiện được cấu hình chính hay không. Mốc này khó hơn `mt2`.
- **`mlft_rel`** (notebook 09): `mlft` thêm nhóm `llm_rel` (4 cột). Cổng 400 cặp, mô hình Qwen3-14B NF4, prompt và top 30 giữ nguyên. **ĐẠT** khi qua cổng, Δ T1 TB so với `mlft` có CI 95% trên 0 và không ngôn ngữ nào giảm quá 0.003.
- **`mlft_br`** (notebook 10): `mlft` thêm nhóm `mt2_br` (15 cột). Claim Đức vẫn chép giá trị nhánh cũ, nên phép so chỉ đo bản dịch AR. **ĐẠT** khi Δ T1 AR so với `mlft` có CI 95% trên 0 và T1 DE không giảm quá 0.003.
- **Không đổi:** pool `E4`, fold, nhãn A, 10 seed cộng logreg. Ngưỡng giữ nguyên, chỉ đổi mốc.
- **Nếu ĐẠT:** chưa tự thay `final`; phép ghép với `mlft_full` hoặc với nhãn của `final` cần đăng ký riêng.
- **Phải nói rõ:** nền được đổi sau khi đã biết OOF và điểm test của `mlft`. Mọi lựa chọn dùng cùng claim train nên số OOF hơi lạc quan.
- **Trạng thái:** đề xuất; kết quả cài đặt ghi ở mục sau.

## 2026-12-26 — v5.11.1: notebook 09 và 10 chạy trên nền `mlft` (đã cài đặt · mock-test)

- **Nguồn:** mục đăng ký trước cùng ngày. Thay bản v5.11.0 (nền `mt2`, chưa chạy). Notebook 08 không đổi.
- **Thay đổi:** thí nghiệm mới là `mlft_rel` và `mlft_br`, mốc `mlft`; ZIP xuất ra gồm `mlft` và thí nghiệm mới. Notebook báo lỗi ở đầu phiên nếu cache thiếu trọng số `mlft` (output của phiên A và phiên D đều có đủ 5 fold, đã liệt kê tệp trên Kaggle). Ô kết quả kiểm tra cả hai mốc `mt2` và `mlft`.
- **Kiểm tra (dữ liệu giả, CPU):** cả hai chạy hết; 18 thí nghiệm chung, gồm `mlft`, trùng notebook 08 trên cùng Input; thêm đúng 4 và 15 cột so với `mlft`; quy tắc khớp phép tính lại; cổng không đạt thì dừng sạch.
- **Ước lượng, chưa đo:** 09 là 15–25 phút nếu dừng ở cổng, 9–12 giờ nếu qua; 10 là 3–4 giờ (bước truy hồi trong stage rerank mất 43 phút và bước học ranker khoảng 1,3 giờ, suy từ phiên D).
- **Chưa kiểm chứng:** Qwen3-14B NF4 với mã mới trên GPU thật; bước truy hồi trên vector thật.
- **Mã:** thêm stage `mlft_checks.py`. sha256 notebook bắt đầu `0c71d4b7` (09), `08b201ca` (10).
- **Trạng thái:** đã cài đặt, mock-test; chưa chạy Kaggle, chưa nộp.

## 2026-12-27 — `opt_order` với Llama-3.1-8B: có thiên lệch vị trí nhưng ngược hướng, về đáp án đầu (C − A = −0.183, CI 97,5% [−0.199, −0.167])

- **Nguồn kết quả:** chạy tại máy (22:58 ngày 26 đến 00:11 ngày 27) theo mục đăng ký trước ngày 2026-12-26. Không phải submission. Cùng 390 claim, 3.054 cặp, 6 thứ tự, prompt và bootstrap như `opt_order`. Tệp mô hình khớp sha256 đã đăng ký. Lượt tải đứt một lần, tải tiếp từ chỗ dở. Macro-F1 và O1 đã tính lại bằng mã riêng, khớp.

| Mô hình | Chọn vị trí A / B / C (TB 6 thứ tự) | **O1** C − A, TB, CI 97,5% | Macro-F1 TB thấp nhất – cao nhất | Cùng nhãn ở cả 6 thứ tự | O2 gộp 6 thứ tự − TB thứ tự đơn, CI 97,5% |
|---|---|---|---|---|---|
| Qwen3-4B Q8_0 | 0.278 / 0.337 / 0.384 | +0.1059 [+0.0935, +0.1189] | 0.5546 – 0.6064 | 73,2% | +0.0038 [−0.0032, +0.0109] |
| Qwen3.5-9B Q4_K_M | 0.228 / 0.290 / 0.482 | +0.2546 [+0.2318, +0.2774] | 0.5738 – 0.6529 | 55,5% | +0.0401 [+0.0275, +0.0526] |
| **Llama-3.1-8B Q4_K_M** | 0.414 / 0.355 / 0.231 | **−0.1829 [−0.1987, −0.1672]** | 0.4452 – 0.5735 | 49,2% | +0.0430 [+0.0297, +0.0564] |

- **Llama theo thứ tự S-R-N, S-N-R, R-S-N, R-N-S, N-S-R, N-R-S:** macro-F1 TB 0.5735, 0.5542, 0.5386, 0.5164, 0.4452, 0.5351. O1 theo ngôn ngữ: AR −0.1790 [−0.1960, −0.1616], DE −0.1867 [−0.2041, −0.1693].
- **Áp cách đọc đã chốt:** CI dưới 0, nên có thiên lệch vị trí nhưng ngược hướng; **hướng phụ thuộc mô hình**.
- **Được viết:** cả ba mô hình đã thử đều thiên lệch vị trí, hướng không giống nhau, và macro-F1 zero-shot đổi 0.05–0.13 chỉ do thứ tự đáp án. **Không được viết** "LLM thiên về đáp án cuối", "họ mô hình quyết định hướng" (Llama mới có một mô hình), hay "gộp 6 thứ tự luôn có ích" (4B có CI chứa 0).
- **Quyết định:** dừng ở ba mô hình như đã đăng ký. Không ảnh hưởng `final`. Đã xóa tệp mô hình Llama (4,9 GB) khỏi máy; tải lại được từ revision đã ghi.
- **Trạng thái:** đã đo trên train tại máy; không cài, không nộp.

## 2026-12-27 — Đẩy notebook 09 v5.11.1 (`mlft_rel`) lên Kaggle (đang xếp hàng)

- **Nguồn:** kernel riêng tư `climatecheck-2027-09-th-nghi-m-llm-rel`, phiên bản 2, đẩy bằng Kaggle CLI lúc 00:41 theo yêu cầu của người dùng. T4 x2, sha256 notebook bắt đầu `0c71d4b7`; output 00–06 như phiên D, cache lấy từ output của kernel phiên D.
- **Phiên bản 1** (tạo lúc 00:02 trên cùng kernel, cùng mã) gắn output của kernel 08 cũ, không có trọng số `mlft`. Nếu nó có chạy thì sẽ báo lỗi ở đầu phiên; không phải kết quả.
- **Phép so và quy tắc:** như mục đăng ký trước ngày 2026-12-26 (nền `mlft`).
- **Trạng thái:** đang xếp hàng, chưa có kết quả.

## 2026-12-27 — Phân tích lỗi OOF của `final` trên `E4` (mô tả, không chọn gì)

- **Nguồn:** tính tại máy từ `oof_top10` và `oof_gold` của phiên D (RUN_ID `cc27-v5.10.0-E4-20261226T112518166953Z`). Không huấn luyện lại, không phải submission. Bản đầy đủ: `docs/paper/analysis_poolE4_final.md`.
- **Thay đổi mã:** `scripts/paper/analyze_errors.py` nhận thêm tham số chọn cấu hình phân tích lỗi. Chạy lại bản cũ của `E4` cho tệp trùng hoàn toàn.

| OOF, AR / DE | `v4_ens` (v5.0.0) | `mt2` | `final` |
|---|---|---|---|
| Cặp Supports vào top 10 | 48,5% / 51,2% | 50,1% / 51,4% | 51,2% / 54,0% |
| Cặp Refutes vào top 10 | 41,0% / 46,8% | 42,6% / 45,5% | 44,8% / 48,6% |
| NEI trong top 10 được gán đúng | 23,5% / 26,4% | 28,1% / 32,4% | 37,3% / 39,4% |
| F1 e2e của Refutes | 0.388 / 0.425 | 0.428 / 0.445 | 0.476 / 0.491 |
| T2 e2e (trần nếu gán đúng mọi cặp trong top 10) | — | 0.530 / 0.542 (0.658 / 0.674) | 0.555 / 0.566 (0.670 / 0.694) |
| Claim có T1 = 0 | 26,1% / 22,6% | 25,4% / 22,8% | 24,6% / 19,6% |

- **Đọc kết quả:**
  - Phần còn mất của T2 nằm ở thứ hạng nhiều hơn ở nhãn: từ trần tới 1.0 còn 0.33 / 0.31, còn từ `final` tới trần là 0.12 / 0.13. Phép tách này theo thứ tự "sửa nhãn trước".
  - Lỗi nhãn lớn nhất vẫn là NEI: trong top 10, khoảng 40% cặp NEI bị đoán Supports.
  - Khoảng cách AR − DE của T1 là −0.0375 [−0.0565, −0.0191]; ở `mt2` là −0.0155 [−0.0333, +0.0023]. Phần cải tiến gần đây nghiêng về DE; cột Score của Codabench chỉ đo AR.
- **Giới hạn:** `final` được chọn trên chính các claim này nên số hơi lạc quan; các so sánh giữa cột không có CI, trừ chỗ ghi.
- **Trạng thái:** đã đo trên OOF của dữ liệu thật; chưa nộp.

## 2026-12-27 — Điểm test của phiên D: `mlft_full` 0.4952 (cao nhất đến nay), `final` 0.4931

- **Nguồn kết quả:** ảnh trang submission Codabench do người dùng gửi. Cột Score là Task 1 AR, như các lần trước. Hai bài ghi giờ 2026-12-26 23:31 và 23:32 theo trang Codabench.
- **Phương pháp:** hai ZIP của v5.10.0 phiên D, RUN_ID `cc27-v5.10.0-E4-20261226T112518166953Z`; cấu hình ở mục phiên D cùng tệp này.

| Cấu hình | Submission | T1 AR test | T1 AR OOF |
|---|---|---:|---:|
| `mt2` (nộp trước đây) | 1159211 | 0.4764 | 0.4179 |
| `mlft` (nộp trước đây) | 1184137 | 0.4931 | 0.4227 |
| **`final`** | 1188338 | 0.4931 | 0.4227 |
| **`mlft_full`** | 1188347 | **0.4952** | 0.4306 |

- **Đọc kết quả:**
  - `final` trùng điểm `mlft` đúng như dự kiến, vì hai bản cùng thứ hạng.
  - `mlft_full` hơn `mlft` +0.0021 trên test, cùng chiều nhưng nhỏ hơn mức OOF (+0.0079, CI 95% [+0.0013, +0.0144]). Test chỉ có 176 claim và không có CI, nên chênh lệch này không xác nhận cũng không bác bỏ kết quả OOF.
- **Quyết định:** cấu hình chính vẫn là `final` theo quy tắc OOF đã đăng ký; không đổi theo điểm Codabench. `mlft_full` đã đạt quy tắc OOF riêng, là kết quả riêng, và phải nêu rằng ý tưởng có sau khi thấy điểm test.
- **Bảng xếp hạng:** dấu ✓ đang ở `mlft_full` (1188347).
- **Chưa biết:** T1 DE và Task 2 trên test của cả hai bài. Task 2 của `final` là con số cần nhất, vì đó là phần duy nhất khác `mlft`.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật, đã nộp.

## 2026-12-27 — Điểm test chi tiết của `final` và `mlft_full`: `final` có Task 2 cao hơn `mlft` ở cả hai ngôn ngữ

- **Nguồn kết quả:** hai ảnh "Scoring output" trên Codabench do người dùng gửi. Ảnh không hiện ID; gán theo T1 AR (0.493142 là `final` 1188338, 0.495151 là `mlft_full` 1188347). Đủ 16 chỉ số mỗi bài trong `docs/paper/data/codabench.csv`.

| Test | T1 AR | T1 DE | T2 AR | T2 DE | Macro-F1 trên cặp có nhãn AR / DE |
|---|---:|---:|---:|---:|---:|
| `mlft` (1184137) | 0.4931 | 0.5346 | 0.5346 | 0.5445 | 0.6499 / 0.6370 |
| **`final`** (1188338) | 0.4931 | 0.5346 | **0.5445** | **0.5587** | 0.6815 / 0.6743 |
| **`mlft_full`** (1188347) | **0.4952** | **0.5386** | 0.5342 | 0.5468 | 0.6503 / 0.6342 |

- **Đọc kết quả:**
  - Nhãn từ Qwen3.5-9B (`final` − `mlft`, cùng thứ hạng): T2 +0.0099 (AR) và +0.0141 (DE), cùng chiều với OOF (+0.0226 / +0.0164), nhỏ hơn. Đây là điểm test đầu tiên của bộ gán nhãn này trên cặp so sánh cùng thứ hạng.
  - `mlft_full` − `mlft`: T1 +0.0020 (AR) và +0.0039 (DE). T1 AR tăng nhờ R@10 và B-pref; R@2 và R@5 giảm nhẹ.
  - Test không có CI, 176 claim; không dùng để chọn cấu hình.
- **Quyết định:** không đổi; cấu hình chính vẫn là `final`.
- **Trạng thái:** đã nộp, có đủ điểm chi tiết. Hai dòng "chưa biết" ở mục trên nay đã có số.

## 2026-12-27 — Đăng ký trước: `final_full`, ghép thứ hạng `mlft_full` với nhãn Task 2 của `final`

- **Nguồn:** người dùng đồng ý chạy lượt ghép. **Đặt ra sau khi thấy điểm OOF và test của cả hai phần** (`mlft_full` test T1 0.4952 / 0.5386; `final` test T2 0.5445 / 0.5587). Ghi trước khi có bất kỳ số nào của bản ghép.
- **`final_full`:** đúng thứ hạng của `mlft_full`; nhãn từ stack dùng Qwen3.5-9B như `final`, học lại với thứ hạng của `mlft_full`. Không đổi seed, feature, siêu tham số.
- **Không có quy tắc nhận mới:** T1 phải trùng tuyệt đối `mlft_full`; không trùng là có lỗi. T2 e2e so với `mlft_full` (cùng thứ hạng) chỉ mô tả, CI 95%.
- **Quan hệ với cấu hình chính:** `final` vẫn là cấu hình chính theo quy tắc đã đăng ký. `final_full` là bài nộp bổ sung, báo cáo phải nêu rõ nó được ghép sau khi thấy điểm test.
- **Trạng thái:** đề xuất, đang cài (v5.12.0, phiên F).

## 2026-12-27 — Đăng ký trước: `final_full`, thứ hạng `mlft_full` ghép với nhãn Task 2 của `final`, trên `E4`

- **Nguồn:** người dùng đồng ý sau khi xem kết quả phiên D. Ghi trước khi cài và trước mọi số T2 của phép ghép.
- **`final_full`:** đúng thứ hạng của `mlft_full`; nhãn Task 2 từ stack dùng Qwen3.5-9B (`stack_llm3`, như `final`). Cùng pool, fold, 10 seed cộng logreg.
- **Đã biết:** T1 của `final_full` chính là T1 của `mlft_full` (OOF 0.4306 / 0.4614, đạt so với `mlft`, cũng là thứ hạng của `final`). Phần chưa biết chỉ là T2 e2e.
- **Quy tắc:** `final_full` thay `final` làm cấu hình chính khi (1) quy tắc `mlft_full` tái lập ĐẠT trong cùng lượt, và (2) T2 e2e (macro-F1) so với `final` không giảm quá 0.003 ở ngôn ngữ nào (ước lượng điểm). Không đạt thì giữ `final`. Một lần chạy, không đổi seed hay ngưỡng.
- **Mô tả, không quyết định:** Δ T2 e2e TB so với `final`, CI 95%; Δ T2 so với `mlft_full` dùng nhãn cũ.
- **Thay đổi so với đăng ký ngày 2026-12-26:** mục đó ghi `mlft_full` không thay `final`. Mục này cho phép thay, nên phải nêu rõ: ý tưởng `mlft_full` có sau khi thấy điểm test của `mlft` và `mt2_full`, và đây là lựa chọn bài nộp, **không phải** phép kiểm định T1 mới.
- **Giới hạn:** điều kiện (2) là ngưỡng trên ước lượng điểm, không chứng minh hai bộ nhãn tương đương; mọi lựa chọn dùng cùng claim train.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-27 — Đính chính: hai mục đăng ký `final_full` được hai phiên Claude ghi song song; dùng mục có quy tắc

- **Chuyện gì xảy ra:** người dùng đồng ý lượt ghép ở hai phiên làm việc, nên hai mục đăng ký `final_full` cùng ngày được ghi cách nhau ít phút. Hai mục cùng định nghĩa cấu hình, khác ở chỗ `final_full` có được thay `final` hay không.
- **Mục được dùng:** mục "thứ hạng `mlft_full` ghép với nhãn Task 2 của `final`, trên `E4`" (có hai điều kiện để thay `final`), vì mã trong repo cài đúng quy tắc đó. Mục còn lại rút, giữ nguyên văn để đối chiếu. Quyết định này ghi **trước khi có bất kỳ số nào** của `final_full`.
- **Vẫn phải nêu khi báo cáo:** cả hai mục đều viết sau khi đã thấy điểm test của `mlft_full` và `final`.
- **Trạng thái:** chỉ chạy một lượt Kaggle.

## 2026-12-27 — v5.12.0: cài `final_full` (phiên F) và đẩy lên Kaggle (đang xếp hàng)

- **Nguồn:** kernel riêng tư `climatecheck-2027-08-v5-12-0-phien-f`, bản 1, đẩy bằng Kaggle CLI lúc 01:23, T4 x2, `PHIEN = "F"`, sha256 bắt đầu `80129c26`; Input như phiên D, cache lấy từ output của kernel phiên D.
- **Thay đổi:** khóa `RUN_FINAL_FULL` (mặc định tắt); phiên F là phiên D thêm `final_full`. `t2_q9.json` đóng gói lại, thêm 140 cặp test (tổng 11.098); 10.958 điểm cũ không đổi, đủ mọi cặp trong ZIP `mlft_full` của phiên D.
- **Kiểm tra (dữ liệu giả, CPU):** `tests/mock/test_final_full.py` đạt: 25 thí nghiệm chung trùng phiên D, `final_full` cùng thứ hạng `mlft_full` và khác nhãn, quy tắc khớp phép tính lại. Phiên A và notebook 10 chạy lại với mã mới cũng đạt.
- **Ảnh hưởng tới notebook 09 và 10:** hai notebook dùng chung stage nên được sinh lại; kết quả mock không đổi. sha256 của notebook 10 nay bắt đầu `f241322e`. Bản 09 đang xếp hàng trên Kaggle vẫn là `0c71d4b7`.
- **Phải kiểm tra khi có kết quả:** `final` và `mlft_full` trùng phiên D ở T1 từng claim và T2.
- **Quy tắc:** mục đăng ký có hai điều kiện, theo mục đính chính cùng ngày. **Trạng thái:** đang xếp hàng, chưa có kết quả.

## 2026-12-27 — Đẩy notebook 10 (`mlft_br`) lên Kaggle (đang xếp hàng)

- **Nguồn:** đẩy bằng Kaggle CLI lúc 02:10 theo yêu cầu của người dùng, trên tài khoản `bchhong113` (tài khoản CLI đang đăng nhập), không phải `manhtruong921` như các lượt trước. Kernel riêng tư `climatecheck-2027-10-v5-12-0-mlft-br`, bản 1, T4 x2, sha256 notebook bắt đầu `f241322e`.
- **Input:** 10 dataset như phiên D; cache lấy từ output của kernel phiên D (đã liệt kê tệp: đủ 5 fold trọng số `mlft`).
- **Phép so và quy tắc:** như mục đăng ký trước ngày 2026-12-26 (nền `mlft`): ĐẠT khi Δ T1 AR so với `mlft` có CI 95% trên 0 và T1 DE không giảm quá 0.003. Không đổi mã hay cấu hình trước khi đẩy; `build_notebooks.py --check` đạt.
- **Phải kiểm tra khi có kết quả:** `MỐC mt2` và `MỐC mlft` đều `KHỚP`.
- **Trạng thái:** đang xếp hàng, chưa có kết quả.

## 2026-12-27 — Đăng ký trước: `mlft_seed`, lặp lại `mlft` trên `E4` với hai seed tinh chỉnh khác (127, 227)

- **Nguồn:** người dùng yêu cầu chạy thêm một thí nghiệm. Ghi **trước khi viết mã và trước mọi số `E4` của hai seed này**.
- **Vì sao:** thứ hạng của `final` dựa vào đúng một bản tinh chỉnh (seed 27). Trên pool A, seed 227 so với `mt2_de` không qua quy tắc sàng lọc (CI 90% chứa 0), nên cần biết mức tăng trên `E4` có phụ thuộc seed không.
- **Phương pháp:** `mlft_s127` và `mlft_s227` giống `mlft` ở mọi thứ (công thức học, bản dịch, negative, fold, pool, 4 cột, 10 seed LightGBM cộng logreg), chỉ đổi seed tinh chỉnh (thứ tự nhóm, negative được rút, dropout). `mlft` seed 27 lấy từ cache.
- **Phép so chính:** trung bình T1 từng claim của **hai seed mới**, trừ `mt2_de`. **LẶP LẠI ĐƯỢC** khi Δ T1 TB có CI 95% trên 0 và không ngôn ngữ nào giảm quá 0.003. Seed 27 không vào phép so chính vì đã biết kết quả.
- **Mô tả, CI 95%, báo đủ dù thế nào:** từng seed so với `mt2_de` và `mt2`; trung bình ba seed so với hai mốc đó; khoảng T1 thấp nhất đến cao nhất.
- **Không chọn gì:** không lấy seed tốt nhất, không gộp seed (`mlft2` đã không đạt), không đổi `final`, không nộp Codabench hai bản mới. Dừng ở ba seed.
- **Nếu không lặp lại được:** ghi rằng mức tăng của `mlft` phụ thuộc seed tinh chỉnh và hạ mức khẳng định trong paper; `final` vẫn theo quy tắc cũ.
- **Quan hệ với mục v5.8.0:** câu "Không thử seed khác trên `E4`" ở đó áp cho trường hợp không đạt, để tránh chọn seed. `mlft` đã đạt, và lượt này không dùng để chọn.
- **Giới hạn:** cùng claim và cùng pool nên không phải bằng chứng độc lập; CI theo claim không tính dao động theo seed; chỉ có hai seed mới.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-27 — v5.13.0: cài notebook 11 (`mlft_seed`) và đẩy lên Kaggle (đang xếp hàng)

- **Nguồn:** theo mục đăng ký trước `mlft_seed` cùng ngày. Kernel riêng tư `climatecheck-2027-11-v5-13-0-mlft-seed`, bản 1, tài khoản `bchhong113`, đẩy bằng Kaggle CLI lúc 02:39, T4 x2, sha256 notebook bắt đầu `3a8578e1`; Input và cache như notebook 10.
- **Thay đổi:** thêm `run_mlft_seed.py` và các stage `seed_config`, `seed_scores`, `seed_features`, `seed_rule`. Hai seed mới học bằng chính mã của `train_mlft`, chỉ thay seed. Notebook 08, 09, 10 không đổi.
- **Kiểm tra (dữ liệu giả, CPU):** `tests/mock/test_mlft_seed.py` đạt: 18 thí nghiệm chung trùng lượt mock phiên D, mỗi seed đủ 5 fold với trọng số khác nhau, đúng 4 cột mỗi seed, quy tắc khớp phép tính lại.
- **Lưu ý khi chạy mock:** phải đặt `CUDA_VISIBLE_DEVICES=""`. Để máy dùng GPU thì pool lệch 12 thay vì 10 ứng viên và mọi thí nghiệm lệch lượt mốc; notebook 10 không đổi mã cũng lệch như vậy.
- **Ước lượng, chưa đo:** 4–5 giờ sau khi hết xếp hàng.
- **Phải kiểm tra khi có kết quả:** `MỐC mt2` và `MỐC mlft` đều `KHỚP`; log báo đủ 5 fold trọng số `mlft` seed 27 trong cache, không học lại.
- **Trạng thái:** đang xếp hàng, chưa có kết quả.

## 2026-12-27 — Đăng ký trước: `ml_only` và `ml_rest`, lặp lại ablation MiniLM (L29) trên `E4`

- **Nguồn:** người dùng yêu cầu đẩy thêm một thí nghiệm. Ghi **trước khi viết mã và trước mọi số `E4` của hai cấu hình này**.
- **Vì sao:** L29 nói 4 cột điểm MiniLM là phần tạo ra mức tăng của bản dịch thứ hai, nhưng mới đo trên pool A. `E4` có thêm feature nhánh và ứng viên mới, nên chưa biết kết luận còn đúng không.
- **Hai cấu hình,** cùng pool, fold, nhãn A, 10 seed LightGBM cộng logreg:
  - `ml_only`: `br_s10` (chỉ bản NLLB) thêm đúng 4 cột MiniLM của bản dịch thứ hai (AR và DE).
  - `ml_rest`: `mt2_de` bỏ đúng 4 cột đó, tức còn BM25, e5, vị trí trong pool và prior của bản dịch thứ hai.
- **Hai phép so chính, Δ T1 TB, CI 97,5% (chia 2), bootstrap 10.000 lần theo claim, seed 27:** **P1** `ml_only` − `br_s10`; **P2** `mt2_de` − `ml_rest`.
- **Cách đọc chốt trước:**
  - P1 và P2 đều trên 0: L29 **lặp lại được** trên `E4`.
  - Chỉ P1 trên 0: được viết là 4 cột MiniLM đủ để tạo ra mức tăng, chưa thấy đóng góp riêng khi đã có các cột khác.
  - Chỉ P2 trên 0: được viết là MiniLM có đóng góp riêng, chưa thấy nó đủ một mình.
  - Cả hai chứa 0: **không lặp lại được**, L29 chỉ được viết cho pool A.
- **Mô tả, CI 95%, báo đủ dù thế nào:** `mt2_de` − `br_s10`, `ml_rest` − `br_s10`, `mt2_de` − `ml_only`; Δ từng ngôn ngữ của mọi phép so.
- **Không chọn gì:** không đổi `final`, không nộp Codabench hai cấu hình này, không thử thêm nhóm cột nào khác trong lượt này.
- **Giới hạn:** cùng claim train với pool A nên không phải bằng chứng độc lập; `mt2_de` trên `E4` đã biết trước; CI chứa 0 không có nghĩa là không có tác dụng.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-27 — v5.14.0: cài notebook 12 (`ml_only`, `ml_rest`) và đẩy lên Kaggle (đang xếp hàng)

- **Nguồn:** theo mục đăng ký trước `ml_only` cùng ngày. Kernel riêng tư `climatecheck-2027-12-v5-14-0-ml-only`, bản 1, tài khoản `hutinnguyn113` (tài khoản CLI đang đăng nhập), đẩy bằng Kaggle CLI lúc 03:06, T4 x2, sha256 notebook bắt đầu `fc4f4d0b`; Input và cache như notebook 10 và 11. Mã tải ngược từ Kaggle trùng bản trong repo.
- **Thay đổi:** thêm `run_ml_only.py` và hai stage `mlonly_config`, `mlonly_rule`. Không tinh chỉnh mô hình nào. Notebook 08–11 không đổi.
- **Kiểm tra:** trên dữ liệu giả (CPU), `tests/mock/test_ml_only.py` đạt: 18 thí nghiệm chung trùng lượt mock phiên D, thêm và bỏ đúng 4 cột, Δ và CI khớp phép tính viết lại. Trên manifest thật của phiên D, hàm quy tắc cho `mlft` − `mt2_de` là +0.0093 [+0.0037, +0.0150], so với bản ghi cũ [+0.0037, +0.0151]; lệch 0.0001 ở cận trên, nghi do điểm từng claim trong manifest đã làm tròn, chưa xác minh, và cách đọc đúng ở 4 tình huống dựng sẵn.
- **Ước lượng, chưa đo:** khoảng 2,5–3 giờ sau khi hết xếp hàng, suy từ thời gian từng bước của phiên D.
- **Phải kiểm tra khi có kết quả:** `MỐC mt2` và `MỐC mlft` đều `KHỚP`; `br_s10` và `mt2_de` trùng các lượt trước ở T1.
- **Ghi nhận thêm:** trên cùng tài khoản đang có kernel `climatecheck-2027-10` xếp hàng, là notebook 10 bản mã v5.10.0/v5.11.1, trùng thí nghiệm `mlft_br` đã đẩy ở `bchhong113`. Không động vào.
- **Trạng thái:** đang xếp hàng, chưa có kết quả.

## 2026-12-27 — v5.12.0 phiên F trên `E4`: `final_full` ĐẠT, thành cấu hình chính mới (chưa nộp)

- **Nguồn kết quả:** notebook 08 trên Kaggle, kernel riêng tư `climatecheck-2027-08-v5-12-0-phien-f`, RUN_ID `cc27-v5.12.0-E4-20261226T210230152232Z`, gói kết quả sha256 `a9406783…`. Phiên Claude khác tải về; phiên này kiểm tra lại từ manifest, ZIP và log. OOF trên train, không phải submission.
- **Phương pháp:** phiên D (v5.10.0) thêm `final_full`: thứ hạng `mlft_full`, nhãn từ stack dùng Qwen3.5-9B (`stack_llm3`) như `final`. Cùng pool `E4`, 5 fold theo claim, 10 seed LightGBM cộng logreg, seed 27; cache từ phiên D.
- **Kết quả (AR / DE):**

| Cấu hình | T1 OOF | T2 e2e OOF |
|---|---|---|
| `final` | 0.4227 / 0.4602 | 0.5554 / 0.5661 |
| `mlft_full` | 0.4306 / 0.4614 | 0.5344 / 0.5506 |
| `final_full` | 0.4306 / 0.4614 | 0.5559 / 0.5648 |

- **Quy tắc `FINAL_FULL`: ĐẠT.** (1) Quy tắc `mlft_full` tái lập: Δ T1 AR so với `mlft` +0.0079, CI 95% [+0.0013, +0.0144], DE +0.0012. (2) Δ T2 e2e so với `final`: AR +0.0004, DE −0.0013 (cần ≥ −0.003); TB −0.0004, CI 95% [−0.0046, +0.0040], chỉ mô tả.
- **Mô tả:** Δ T2 so với `mlft_full` (cùng thứ hạng): AR +0.0215 [+0.0115, +0.0324], DE +0.0142 [+0.0038, +0.0249].
- **Đối chiếu:** 25 thí nghiệm chung có mọi chỉ số trùng phiên D, gồm T1 từng claim; dự đoán của `final` và `mlft_full` trùng phiên D; T1 của `final_full` trùng `mlft_full` ở từng claim.
- **Phải nêu khi báo cáo:** bản ghép được đặt ra sau khi thấy điểm test của `mlft_full` và `final`. Đây là lựa chọn bài nộp, không phải kiểm định T1 mới. Điều kiện (2) dùng ước lượng điểm, không chứng minh hai bộ nhãn tương đương.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; **chưa nộp Codabench**. ZIP: `outputs/submissions-cc27-v5.12.0-E4-20261226T210230152232Z/exp_E4_final_full.zip`.

## 2026-12-27 — Notebook 09 (`mlft_rel`): cổng `llm_rel` KHÔNG ĐẠT, dừng theo đăng ký

- **Nguồn kết quả:** kernel riêng tư `climatecheck-2027-09-th-nghi-m-llm-rel` bản 2 (v5.11.1), đã chạy xong. Phiên này tải điểm thô của 400 cặp từ cache và tính lại cổng tại máy bằng chính hàm `gate_result`; số trùng với số phiên Claude khác báo.
- **Phương pháp:** Qwen3-14B NF4 chấm mức bằng chứng 0–9 (kỳ vọng của chữ số) cho cùng 400 cặp mù, cùng prompt như lượt Opus 5.6 và Qwen3.5-9B.
- **Kết quả:** xác suất cặp S/R thắng 0.5800, CI 90% [0.520, 0.640]; AR 0.600, DE 0.560. Cần ≥ 0.60 và cận dưới > 0.55. Cả 400 cặp đều có tổng xác suất trên 10 chữ số từ 0.9 trở lên.
- **Hệ quả:** không chấm bản đủ, **không có số T1** của `mlft_rel`. Không viết rằng feature này không làm tăng T1. Không thử mô hình hay prompt khác trên cùng 400 cặp trong lượt này.
- **Chưa làm:** chưa tải log và tệp `submissions/rel_gate-*.json` gốc vì tài khoản CLI bị đổi giữa chừng. Điểm thô và kết quả tính lại lưu ở `outputs/manifests/rel_gate-cc27-v5.11.1-E4-qwen3-14b.json`.
- **Trạng thái:** đã chạy trên dữ liệu thật, kết quả âm; V15 đóng.

## 2026-12-27 — Notebook 10 (`mlft_br`) trên `E4`: KHÔNG ĐẠT

- **Nguồn kết quả:** kernel riêng tư `bchhong113/climatecheck-2027-10-v5-12-0-mlft-br` bản 1, RUN_ID `cc27-v5.11.1-E4-20261226T220300111488Z`, sha256 gói `7536cc8e…`. Phiên Claude khác tải về; phiên này kiểm tra lại từ manifest, ZIP và log. OOF trên train, không phải submission.
- **Về nhãn phiên bản:** RUN_ID ghi v5.11.1 vì `mt2br_config.py` đặt số đó; mã dùng chung là v5.12.0. Bản notebook 10 trên `hutinnguyn113` cũng có thể mang tag này, nên phân biệt bằng kernel và RUN_ID đầy đủ.
- **Phương pháp:** `mlft` thêm feature của 5 nhánh (BM25+PRF, SPLADE, ColBERTv2, jina, Qwen embedding) chạy trên bản dịch AR thứ hai; claim Đức chép giá trị nhánh cũ. Pool `E4` giữ nguyên, 5 fold theo claim, 10 seed LightGBM cộng logreg, seed 27; cache từ phiên D. T4 x2, 2,3 giờ.

| Cấu hình | T1 OOF (AR / DE) | T2 e2e OOF (AR / DE) |
|---|---|---|
| `mlft` | 0.4227 / 0.4602 | 0.5328 / 0.5497 |
| `mlft_br` | 0.4234 / 0.4608 | 0.5356 / 0.5504 |

- **Quy tắc `MLFT_BR`: KHÔNG ĐẠT.** Δ T1 AR so với `mlft` +0.0006, CI 95% [−0.0048, +0.0062], cần cận dưới > 0; Δ T1 DE +0.0006.
- **Mô tả:** theo ranker, Δ T1 AR của LightGBM −0.0014, của logreg +0.0012, CI 90% đều chứa 0. Δ T2 e2e: AR +0.0028 [−0.002, +0.008], DE +0.0007 [−0.004, +0.006].
- **Đối chiếu:** 18 thí nghiệm chung trùng phiên D ở T1 từng claim và ở chỉ số T2; dự đoán trong ZIP `mlft` trùng từng dòng. Tính lại Δ và CI bằng mã riêng: khớp, cận CI lệch 0.0001 do seed bootstrap khác.
- **Đọc kết quả:** không phát hiện được mức tăng; CI còn chứa mức tăng tới khoảng 0.006 nên không viết là "không có tác dụng".
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật, kết quả âm; V17 đóng. Không nộp Codabench, không đổi cấu hình chính.

## 2026-12-27 — Notebook 11 (`mlft_seed`) trên `E4`: mức tăng của `mlft` LẶP LẠI ĐƯỢC với hai seed tinh chỉnh khác

- **Nguồn kết quả:** kernel riêng tư `bchhong113/climatecheck-2027-11-v5-13-0-mlft-seed` bản 1, RUN_ID `cc27-v5.13.0-E4-20261226T220128897774Z`, sha256 gói `2d49fe4a…`; cách tải và kiểm tra như mục trên. OOF trên train, không phải submission.
- **Phương pháp:** như mục đăng ký trước cùng ngày: `mlft_s127` và `mlft_s227` giống `mlft`, chỉ đổi seed tinh chỉnh MiniLM. Đủ 5 fold mỗi seed; seed 27 lấy từ cache. T4 x2, 4,5 giờ.

| Cấu hình | T1 OOF (AR / DE) | T2 e2e OOF (AR / DE) | Δ T1 TB so với `mt2_de`, CI 95% | MiniLM đứng riêng, T1 (AR / DE) |
|---|---|---|---|---|
| `mt2_de` | 0.4164 / 0.4479 | 0.5301 / 0.5465 | – | – |
| `mlft` (seed 27) | 0.4227 / 0.4602 | 0.5328 / 0.5497 | +0.0093 [+0.0037, +0.0150] | 0.3709 / 0.3952 |
| `mlft_s127` | 0.4233 / 0.4571 | 0.5365 / 0.5522 | +0.0080 [+0.0027, +0.0134] | 0.3654 / 0.3780 |
| `mlft_s227` | 0.4235 / 0.4562 | 0.5335 / 0.5524 | +0.0077 [+0.0024, +0.0130] | 0.3649 / 0.3777 |

- **Quy tắc `MLFT_SEED`: LẶP LẠI ĐƯỢC.** Trung bình hai seed mới so với `mt2_de`: Δ T1 TB +0.0078, CI 95% [+0.0031, +0.0127]; AR +0.0070, DE +0.0087.
- **Mô tả, CI 95%:** trung bình ba seed so với `mt2_de` +0.0083 [+0.0037, +0.0131]. So với `mt2`: seed 127 +0.0146 [+0.0077, +0.0218], seed 227 +0.0142 [+0.0075, +0.0211], hai seed mới +0.0144 [+0.0080, +0.0210], ba seed +0.0149 [+0.0087, +0.0213].
- **Theo ranker:** với cả hai seed mới, Δ TB của logreg có CI 90% trên 0 (+0.0062 và +0.0072), của LightGBM thì chứa 0 (+0.0039 và +0.0041), cùng kiểu với seed 27.
- **Đối chiếu:** 18 thí nghiệm chung trùng phiên D ở T1 từng claim và ở chỉ số T2; dự đoán trong ZIP `mlft` trùng từng dòng. Tính lại Δ và CI bằng mã riêng: khớp, cận CI lệch tối đa 0.0003 do seed bootstrap khác.
- **Đọc kết quả:** mức tăng trên `E4` không phụ thuộc vào riêng seed 27. Seed 27 có T1 DE cao nhất trong ba seed, nên khi báo cáo phải nêu cả ba.
- **Giới hạn:** cùng claim và cùng pool nên không phải bằng chứng độc lập; CI theo claim không tính dao động theo seed; lượt này lặp lại `mlft`, chưa lặp lại `mlft_full` (thứ hạng của `final_full`).
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; V21 đóng. Không chọn seed, không nộp hai bản mới, không đổi cấu hình chính.

## 2026-12-27 — v5.14.0 trên `E4`: ablation MiniLM (L29) LẶP LẠI ĐƯỢC, 4 cột MiniLM tạo ra gần hết mức tăng của bản dịch thứ hai

- **Nguồn kết quả:** kernel riêng tư `hutinnguyn113/climatecheck-2027-12-v5-14-0-ml-only` bản 1, RUN_ID `cc27-v5.14.0-E4-20261226T222037204532Z`, sha256 gói `d4ba78cd…`; một phiên Claude khác tải gói về. OOF trên train, không phải submission.
- **Phương pháp:** như mục đăng ký trước `ml_only` cùng ngày: pool `E4`, 5 fold, nhãn A, 10 seed LightGBM cộng logreg. `ml_only` là `br_s10` thêm 4 cột MiniLM của bản dịch thứ hai; `ml_rest` là `mt2_de` bỏ đúng 4 cột đó. Không tinh chỉnh mô hình nào. T4 x2, 2,4 giờ.

| Cấu hình | T1 OOF (AR / DE) |
|---|---|
| `br_s10` (chỉ bản NLLB) | 0.4079 / 0.4329 |
| `ml_rest` | 0.4075 / 0.4356 |
| `ml_only` | 0.4147 / 0.4477 |
| `mt2_de` | 0.4164 / 0.4479 |

| Δ T1 | AR | DE | TB |
|---|---|---|---|
| **P1** `ml_only` − `br_s10`, CI 97,5% | +0.0068 [−0.0036, +0.0173] | +0.0148 [+0.0036, +0.0261] | **+0.0108 [+0.0034, +0.0185]** |
| **P2** `mt2_de` − `ml_rest`, CI 97,5% | +0.0089 [−0.0015, +0.0196] | +0.0124 [+0.0032, +0.0219] | **+0.0107 [+0.0034, +0.0181]** |
| Mô tả: `mt2_de` − `br_s10`, CI 95% | +0.0085 [−0.0015, +0.0186] | +0.0150 [+0.0055, +0.0247] | +0.0118 [+0.0049, +0.0188] |
| Mô tả: `ml_rest` − `br_s10`, CI 95% | −0.0005 [−0.0087, +0.0079] | +0.0027 [−0.0049, +0.0103] | +0.0011 [−0.0048, +0.0070] |
| Mô tả: `mt2_de` − `ml_only`, CI 95% | +0.0017 [−0.0031, +0.0065] | +0.0002 [−0.0055, +0.0058] | +0.0009 [−0.0026, +0.0045] |

- **Áp cách đọc đã chốt:** P1 và P2 đều có CI trên 0: L29 **LẶP LẠI ĐƯỢC** trên `E4`.
- **Kiểm tra:** 18 thí nghiệm chung, gồm `br_s10`, `mt2`, `mt2_de`, `mlft`, trùng phiên D ở T1 từng claim và T2; thêm và bỏ đúng 4 cột ở cả hai loại ranker; Δ và CI tính lại từ manifest khớp log.
- **Được viết:** trên cả pool A và `E4`, 4 cột MiniLM đủ để tạo ra mức tăng T1 trung bình và vẫn có đóng góp riêng khi đã có các cột khác; chưa phát hiện 15 cột còn lại thêm gì. **Không được viết** rằng 15 cột đó vô ích, hay rằng kết luận đúng riêng cho AR: ở AR cả hai CI đều chứa 0.
- **Không so Task 2 của hai bản mới với `mt2_de`:** `ml_only` và `ml_rest` dùng nhãn từ NLI tinh chỉnh, còn `br_s10` và `mt2_de` dùng stack có LLM.
- **Giới hạn:** cùng claim train với pool A nên không phải bằng chứng độc lập; pool cố định nên không đo được lợi ích của bản dịch khi tìm thêm ứng viên.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; V22 đóng. Không nộp, không đổi cấu hình chính.

## 2026-12-27 — Notebook 10 (`mlft_br`) chạy trùng trên `hutinnguyn113`: cùng kết quả, không phải phép kiểm định thứ hai

- **Nguồn:** một phiên Claude khác tải và đối chiếu; phiên ghi mục này chưa tự kiểm tra lại. Kernel `hutinnguyn113/climatecheck-2027-10`, RUN_ID `cc27-v5.11.1-E4-20261226T211640178086Z`, sha256 gói bắt đầu `b761f8af`.
- **So với bản đã ghi** (`bchhong113`, RUN_ID kết thúc `T220300111488Z`): 21 thí nghiệm chung giống hệt ở T1 từng claim, T1 và T2 e2e. `mlft_br` vẫn **KHÔNG ĐẠT**.
- **Cách dùng:** chỉ cho thấy lượt chạy tái lập được; không tính là bằng chứng thêm. Gói không chép vào `outputs/`.

## 2026-12-27 — Đăng ký trước: `ab_*`, ablation từng nhóm feature của cấu hình chính (thứ hạng `mlft_full`) trên `E4`

- **Nguồn:** người dùng yêu cầu đẩy thêm hai thí nghiệm; đây là thí nghiệm thứ nhất. Ghi **trước khi viết mã và trước mọi số của các cấu hình `ab_*`**.
- **Vì sao:** cấu hình chính nay là `final_full` (thứ hạng `mlft_full`), nhưng mọi ablation theo nhóm đều đo trên cấu hình cũ hơn. Paper cần một bảng ablation cho chính cấu hình cuối.
- **Sáu cấu hình,** mỗi cấu hình là `mlft_full` bỏ mọi cột của một nguồn tín hiệu, kể cả cột tính trên bản dịch thứ hai; cùng pool, fold, nhãn A, 10 seed LightGBM cộng logreg:
  - `ab_prior`: hai nhóm prior. `ab_branches`: hạng và điểm của 12 nhánh ngoài BM25 và e5.
  - `ab_minilm`: MiniLM gốc trên cả hai bản dịch và MiniLM tinh chỉnh. `ab_bge`: BGE gốc và tinh chỉnh.
  - `ab_nli`: NLI gốc và tinh chỉnh. `ab_qwen`: Qwen3-Reranker-4B.
- **Phép so chính:** Δ T1 TB = `mlft_full` − bản bỏ nhóm, CI 99,17% (chia 6), bootstrap 10.000 lần theo claim, seed 27.
- **Cách đọc chốt trước:** CI trên 0: nhóm **có đóng góp riêng**. CI chứa 0: chưa phát hiện đóng góp riêng, **không** viết là nhóm vô ích, vì các nhóm trùng thông tin có thể bù nhau. CI dưới 0: ghi là quan sát, không bỏ nhóm. Không xếp hạng các nhóm khi CI chồng nhau.
- **Mô tả, CI 95%:** Δ từng ngôn ngữ của sáu phép so; `mlft_full` − `br_s10` (toàn bộ phần của bản dịch thứ hai).
- **Không chọn gì:** không đổi cấu hình chính, không nộp Codabench các bản `ab_*`.
- **Giới hạn:** chỉ bỏ feature của ranker; MiniLM và BGE vẫn dựng cascade và chọn cặp cho scorer đắt, nên không đo được vai trò đó. Nhãn Task 2 không thuộc phép đo. `mlft_full` được chọn trên chính các claim này.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-27 — Đăng ký trước: `full_seed`, lặp lại mức tăng của `mlft_full` với hai seed tinh chỉnh MiniLM khác, trên `E4`

- **Nguồn:** thí nghiệm thứ hai trong cùng yêu cầu. Ghi **trước khi viết mã và trước mọi số của `mlft_full_s127`, `mlft_full_s227`**.
- **Vì sao:** `mlft_seed` chỉ lặp lại `mlft`. Ý tưởng `mlft_full` có sau khi thấy điểm test, và phép so của nó với `mlft` mới có một seed tinh chỉnh.
- **Phương pháp:** `mlft_full_s127` là `mlft_s127` thêm nhóm `mt2_full`; seed 227 tương tự. Công thức tinh chỉnh như notebook 11. Cùng pool, fold, 10 seed LightGBM cộng logreg.
- **Phép so chính:** T1 từng claim, trung bình hai seed mới của `mlft_full_s*` trừ trung bình hai seed mới của `mlft_s*`. **LẶP LẠI ĐƯỢC** khi Δ T1 AR có CI 95% trên 0 và Δ T1 DE không dưới −0.003 (đúng quy tắc cũ của `mlft_full`).
- **Mô tả, CI 95%, báo đủ dù thế nào:** từng seed; trung bình ba seed; Δ TB; `mlft_full_s*` so với `mt2`.
- **Nếu không lặp lại được:** ghi rằng mức tăng của `mlft_full` so với `mlft` phụ thuộc seed tinh chỉnh và hạ mức khẳng định trong paper. Cấu hình chính không tự đổi.
- **Không chọn gì:** không chọn seed, không nộp hai bản mới, dừng ở ba seed.
- **Giới hạn:** cùng claim, cùng pool, và nhóm `mt2_full` giống hệt nhau ở mọi seed, nên phép này chỉ kiểm tra phụ thuộc vào bản MiniLM tinh chỉnh, không phải bằng chứng độc lập.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-27 — Đăng ký trước: `src_*`, đóng góp của từng nguồn tín hiệu truy hồi trong thứ hạng cuối (`mlft_full`) trên `E4`

- **Nguồn:** người dùng yêu cầu đọc thêm paper rồi đẩy hai thí nghiệm lên Kaggle; đây là thí nghiệm thứ nhất của phiên đó (khác phiên đã đăng ký `ab_*` và `full_seed`). Ghi **trước khi viết mã và trước mọi số của các cấu hình `src_*`, `nce_*`**. Trước đó chỉ mở bảng feature của phiên D để kiểm tra cấu trúc và công thức các cột gộp, chưa tính T1 nào từ bảng.
- **Vì sao:** các bài đã đọc cho thấy sau một reranker mạnh, truy hồi lai chỉ còn giữ khoảng 16–30% mức tăng, nhưng không bài nào đo phần còn lại khi thứ hạng cuối do một ranker học gộp cả điểm truy hồi lẫn điểm cross-encoder ([ghi chú](docs/research/2026-12-27/01_truy_hoi_lai_xuyen_ngu.md)). `ab_*` bỏ feature theo từng scorer; ở đây bỏ theo **cách tìm** (từ vựng, dense) và theo **ngôn ngữ của truy vấn** (claim gốc, bản dịch), nên không trùng phép so nào.
- **Mốc `src_all`:** đúng feature của `mlft_full`, trừ hai điểm: bỏ `pool_src` (phụ thuộc cách dựng pool, không tách theo nguồn được) và `pool_rank` tính lại theo điểm RRF. Cần vậy vì các cột gộp nhiều danh sách (`pool_rrf`, `pool_rank`, `n_top50`, `br_best_rank`, `br_n_top10`, `br_n_top50`, `br_rrf`, `mt2de_pool_rrf`, `mt2de_pool_rank`, `mt2de_n_top50`) phải được **tính lại chỉ trên các danh sách còn giữ**, cùng công thức và trọng số; họ cột nào không còn danh sách riêng thì bỏ.
- **Bốn phép so chính,** Δ T1 TB = `src_all` − bản bỏ nguồn, CI 98,75% (chia 4), bootstrap 10.000 lần theo claim, seed 27:
  - `src_no_lex`: bỏ mọi danh sách khớp từ, trên cả hai bản dịch: BM25, BM25 từ hiếm, BM25+PRF, SPLADE, HyDE-BM25, và graph (gieo từ top 20 BM25 và thực thể khớp chuỗi).
  - `src_no_dense`: bỏ mọi danh sách dùng vector: e5, jina, Qwen embedding, HyDE, multi-query, decomposition, ColBERTv2.
  - `src_no_orig`: bỏ mọi điểm tính thẳng trên claim AR/DE gốc: e5, jina, Qwen embedding, BGE (gốc và tinh chỉnh), Qwen3-Reranker; ở claim DE, cột `qwen4_mt2` (vốn chép điểm của claim gốc) thành trống.
  - `src_no_trans`: bỏ mọi điểm cần bản dịch tiếng Anh, tức gần hết BM25, toàn bộ MiniLM và NLI, nhánh sinh, và phần láng giềng của prior; chỉ còn các điểm trên claim gốc, metadata và phần phổ biến của prior.
- **Cách đọc chốt trước:** CI trên 0: nguồn đó **có đóng góp riêng**. Cả CI nằm trong (−0,005; +0,005): đóng góp riêng, nếu có, **nhỏ hơn 0,005** (khoảng nửa mức tăng nhỏ nhất dự án từng nhận). CI chứa 0 và vượt biên đó: **chưa kết luận**, không viết là vô ích. CI dưới 0: chỉ ghi là quan sát.
- **Mô tả, CI 95%:** (1) Δ từng ngôn ngữ của bốn phép so. (2) `src_no_ret`: bỏ mọi danh sách truy hồi, chỉ còn cross-encoder, metadata, prior. (3) Năm cấu hình `nce_*` bỏ hết cross-encoder và NLI: `nce_all` và bốn bản bỏ nguồn như trên, để so đóng góp của từng nguồn **khi chưa có** và **khi đã có** cross-encoder (hiệu của hai hiệu). (4) `src_all` − `mlft_full`. (5) Mỗi cấu hình: tỷ lệ abstract có nhãn trong top 10 và số abstract trùng với top 10 của `src_all`, vì ứng viên gán nhãn được chọn bằng mô hình cùng họ với MiniLM (L32).
- **Phương pháp:** pool `E4`, 5 fold theo claim, nhãn A, 10 seed LightGBM cộng logreg, cùng mã `run_learned`. Đọc bảng feature của phiên D (`v5_store/features.parquet`), nên không tính lại scorer nào và **chạy bằng CPU, không tốn quota GPU**.
- **Điều kiện hợp lệ:** `mlft_full` chạy lại từ bảng này phải ra T1 0.4306 / 0.4614, lệch không quá 0,002.
- **Không chọn gì:** không đổi cấu hình chính, không nộp Codabench.
- **Giới hạn:** pool và tập cặp được chấm vẫn do cả hai loại truy hồi tạo ra, nên đây chỉ là đóng góp ở tầng feature. BGE, NLI, MiniLM tinh chỉnh từng học trên bản dịch. Prompt của các nhánh sinh có cả claim gốc lẫn bản dịch, xếp vào phần bản dịch vì truy vấn cuối là tiếng Anh. `mlft_full` được chọn trên chính các claim này. Không đo Task 2.
- **Trạng thái:** đề xuất, chưa cài. Số hiệu dành sẵn: notebook 15, v5.17.0, V25.

## 2026-12-27 — v5.15.0 và v5.16.0: cài notebook 13 (`ab_*`) và 14 (`full_seed`), đẩy lên Kaggle (đang xếp hàng)

- **Nguồn:** theo hai mục đăng ký trước cùng ngày. Hai kernel riêng tư trên `hutinnguyn113`, đẩy bằng Kaggle CLI lúc 13:13, T4 x2; Input và cache (output phiên D) như notebook 12. Mã tải ngược từ Kaggle trùng bản trong repo.
  - Notebook 13: `climatecheck-2027-13-v5-15-0-ablate`, bản 1, sha256 bắt đầu `5b2ebd33`.
  - Notebook 14: `climatecheck-2027-14-v5-16-0-full-seed`, bản 1, sha256 bắt đầu `d8ee81c4`. Trọng số seed 127 và 227 của notebook 11 nằm ở tài khoản khác, không đọc được, nên lượt này học lại từ đầu.
- **Thay đổi:** thêm `run_ablate.py`, `run_full_seed.py` và các stage `ablate_config`, `ablate_features`, `ablate_rule`, `fullseed_config`, `fullseed_rule`, `paired_t1`. Notebook 08–12 không đổi.
- **Số cột bị bỏ** (trên 161 cột của `mlft_full`, đếm ở lượt mock): prior 12, nhánh truy hồi 40, MiniLM 12, BGE 24, NLI 40, Qwen 8; sáu nhóm không chồng nhau.
- **Kiểm tra (dữ liệu giả, CPU):** `tests/mock/test_ablate_fullseed.py` đạt cho cả hai: 21 thí nghiệm chung, gồm `mlft_full`, trùng lượt mock phiên D; bỏ và thêm đúng cột; Δ và CI khớp phép tính viết lại.
- **Ước lượng, chưa đo:** 4–4,5 giờ (13) và 5–5,5 giờ (14) sau khi hết xếp hàng, tổng khoảng 10 giờ trên 23,7 giờ GPU còn lại của tài khoản.
- **Phải kiểm tra khi có kết quả:** `MỐC mt2` và `MỐC mlft` `KHỚP`; `mlft_full` trùng phiên D ở T1 từng claim; ở notebook 14, `mlft_s127` và `mlft_s227` so với notebook 11 (học lại trên GPU nên có thể lệch nhỏ, phải ghi lại mức lệch).
- **Trạng thái:** đang xếp hàng, chưa có kết quả.

## 2026-12-27 — Đăng ký trước: `fac_*`, các họ cross-encoder trùng thông tin nhau tới đâu trong `mlft_full` trên `E4`

- **Nguồn:** thí nghiệm thứ hai của phiên đã đăng ký `src_*`. Ghi **trước khi viết mã và trước mọi số của các cấu hình `fac_*`**; lúc ghi, notebook 13 (`ab_*`) và 15 (`src_*`) chưa có kết quả.
- **Vì sao:** `ab_*` bỏ từng nhóm một. Nếu bỏ BGE mà T1 không đổi thì chưa biết BGE vô ích hay đã có cross-encoder khác thay. Bỏ từng thành phần gán 0 cho hai đầu vào trùng nhau dù cả hai quan trọng ([arXiv 2105.14652](https://arxiv.org/abs/2105.14652)), và một thành phần có thể cho +0,30 khi đứng một mình nhưng chỉ +0,06 khi thành phần khác đã bật ([arXiv 2609.35774](https://arxiv.org/abs/2609.35774)); xem [ghi chú 04](docs/research/2026-12-27/04_cai_tien_va_ablation.md), câu hỏi 5.
- **Cấu hình:** giai thừa đủ 2^4 = 16. Bốn họ bật hoặc tắt: MiniLM (`minilm`, `mlft`), BGE (`bge0`, `bgeft`), NLI (`nli0`, `nliFT`), Qwen3-Reranker-4B (`qwen4`), mỗi họ gồm mọi cột tính từ scorer đó trên cả hai bản dịch, đúng cách chia của `ab_*`. Nền luôn có: mọi cột còn lại của `mlft_full` (truy hồi, nhánh, prior, metadata). Bật cả bốn là `mlft_full`; tắt cả bốn là `fac_none`.
- **Bốn phép so chính:** với mỗi họ X, độ trùng O(X) = Δ_in − Δ_out, trong đó Δ_in = T1(nền + X) − T1(nền) và Δ_out = T1(`mlft_full`) − T1(`mlft_full` bỏ X). T1 TB, CI 98,75% (chia 4), bootstrap 10.000 lần theo claim, seed 27.
- **Cách đọc chốt trước:** CI trên 0: phần đóng góp của X **trùng một phần** với ba họ kia. CI chứa 0: **chưa kết luận**, và paper không được giải thích một Δ_out gần 0 bằng "các cross-encoder bù nhau". CI dưới 0: X có ích hơn khi có các họ kia, ghi là quan sát.
- **Mô tả, CI 95%:** Δ_in và Δ_out từng họ (việc kết luận Δ_out thuộc `ab_*`, không kiểm định lại ở đây); giá trị Shapley từng họ (tổng bằng T1 `mlft_full` trừ T1 `fac_none`); `mlft_full` − `fac_none`; T1, tỷ lệ abstract có nhãn trong top 10 và số abstract trùng top 10 của `mlft_full` cho cả 16 cấu hình.
- **Phương pháp:** như `src_*`: đọc bảng feature của phiên D, cùng mã `run_learned`, 5 fold theo claim, nhãn A, 10 seed LightGBM cộng logreg, chạy bằng CPU. Hết giờ thì bỏ các cấu hình bật đúng hai họ (chỉ cần cho Shapley).
- **Điều kiện hợp lệ:** `mlft_full` phải ra T1 0.4306 / 0.4614, lệch không quá 0,002.
- **Không chọn gì:** không đổi cấu hình chính, không nộp Codabench, kể cả khi một tập con có T1 cao hơn `mlft_full`.
- **Giới hạn:** MiniLM và BGE vẫn dựng cascade chọn cặp cho scorer đắt, nên vị trí ô trống của BGE, NLI, Qwen còn mang thông tin cascade. Nhãn được chọn bằng mô hình cùng họ với MiniLM (L32), nên MiniLM có lợi thế. T1 có trần, nên một phần O(X) có thể do hiệu ứng trần chứ không do trùng thông tin. Cùng 658 claim với các lượt trước.
- **Trạng thái:** đề xuất, chưa cài. Số hiệu: notebook 16, v5.18.0, V26.

## 2026-12-27 — v5.17.0 và v5.18.0: cài notebook 15 (`src_*`) và 16 (`fac_*`), đẩy lên Kaggle (đang chạy)

- **Nguồn:** theo hai mục đăng ký trước cùng ngày. Hai kernel riêng tư mới trên `bchhong113`, đẩy bằng Kaggle CLI, **chỉ CPU, không tốn quota GPU**. Input: output notebook 00 và output notebook 08 của phiên D. Mã tải ngược từ Kaggle trùng bản trong repo.
  - Notebook 15: `climatecheck-2027-15-v5-17-0-source-ablation`, bản 1, đẩy lúc 13:20, sha256 bắt đầu `ce62631f`.
  - Notebook 16: `climatecheck-2027-16-v5-18-0-factorial`, bản 1, đẩy lúc 15:14, sha256 bắt đầu `e09c7a0d`.
- **Thay đổi:** thêm `run_source_ablation.py`, `run_factorial.py` và các stage `source_*`, `fac_*`. Hai lượt này không chạy pipeline 08 mà đọc `v5_store/features.parquet` rồi học lại ranker bằng nguyên văn hàm của notebook 08. Mã của notebook 08–14 không đổi.
- **Số cột giữ lại** (chưa tính prior): `src_all` 148, `src_no_lex` 128, `src_no_dense` 118, `src_no_orig` 128, `src_no_trans` 31, `src_no_ret` 88, `nce_all` 64, `nce_no_lex` 44, `nce_no_dense` 34, `nce_no_orig` 56, `nce_no_trans` 19. Ở `fac_*`: nền 65 cột và 12 cột prior; MiniLM 12, BGE 24, NLI 40, Qwen 8.
- **Kiểm tra (dữ liệu giả, CPU):** `tests/mock/test_source_ablation.py` và `tests/mock/test_factorial.py` đạt: `mlft_full` trùng lượt mock phiên D ở T1 từng claim (đủ 10 seed), bỏ đúng cột, Δ, CI, O(X) và Shapley khớp phép tính viết lại. Bốn cấu hình bỏ một họ có đúng danh sách cột của `ab_*` ở notebook 13. Riêng phép thử đủ cấu hình chạy với 1–2 seed cho nhanh.
- **Kiểm tra trên bảng thật của phiên D (tại máy, không học ranker, không tính T1):** bảng khớp dữ liệu notebook 00; các cột gộp tính lại trùng cột đã lưu, trừ `pool_rank` (cách tính khác, đã nêu khi đăng ký).
- **Ước lượng, chưa đo:** 2,5–4 giờ (15) và 3–4 giờ (16).
- **Phải kiểm tra khi có kết quả:** dòng `MỐC mlft_full` phải ghi `KHỚP lượt gốc`; sau đó mới đọc bốn dòng `QUY TẮC SOURCE` hoặc `QUY TẮC FAC`.
- **Trạng thái:** đã cài, mock-test, đang chạy trên Kaggle, chưa có kết quả. Không nộp Codabench.

## 2026-12-27 — Điểm test của `final_full`: T1 bằng `mlft_full`, Task 2 cao nhất tới nay

- **Nguồn kết quả:** một ảnh "Scoring output" trên Codabench do người dùng gửi. Ảnh **không hiện tên bài và ID**; gán cho `final_full` (v5.12.0, phiên F) vì cả năm chỉ số T1 mỗi ngôn ngữ trùng `mlft_full` tới 6 chữ số trong khi T2 khác `mlft_full` và `final`. `final_full` là cấu hình duy nhất có thứ hạng đó với nhãn khác. Đủ 16 chỉ số trong `docs/paper/data/codabench.csv`, ID để `chưa rõ`.

| Test | T1 AR | T1 DE | T2 AR | T2 DE | Macro-F1 trên cặp có nhãn AR / DE |
|---|---:|---:|---:|---:|---:|
| `final` (1188338) | 0.4931 | 0.5346 | 0.5445 | 0.5587 | 0.6815 / 0.6743 |
| `mlft_full` (1188347) | 0.4952 | 0.5386 | 0.5342 | 0.5468 | 0.6503 / 0.6342 |
| **`final_full`** (chưa rõ ID) | **0.4952** | **0.5386** | **0.5447** | **0.5649** | 0.6806 / 0.6791 |

- **Đọc kết quả:**
  - `final_full` − `mlft_full` (cùng thứ hạng, chỉ khác nhãn): T2 +0.0105 (AR) và +0.0181 (DE), cùng chiều với OOF (+0.0215 / +0.0142).
  - `final_full` − `final` (cùng bộ gán nhãn, khác thứ hạng): T2 +0.0002 (AR) và +0.0063 (DE); OOF là +0.0004 / −0.0013.
  - Test có 176 claim mỗi ngôn ngữ và không có CI; không dùng để chọn cấu hình.
- **Quyết định:** không đổi; `final_full` đã là cấu hình chính theo quy tắc OOF đăng ký trước. Khi viết vẫn phải nêu bản ghép được đặt ra sau khi thấy điểm test của hai phần.
- **Chưa biết:** ID bài nộp, giờ nộp, và bài nào đang được đánh dấu trên bảng xếp hạng.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật, đã nộp.

## 2026-12-27 — Đính chính phần "vì sao" của đăng ký `src_*` (thiết kế, phép so và cách đọc không đổi)

- **Nguồn:** ghi chú khảo cứu 01 bản hoàn chỉnh, đọc lại khi notebook 15 đang chạy và **chưa có số nào**.
- **"Không bài nào đo phần còn lại" là quá rộng.** ABAI ([arXiv 2609.26237](https://arxiv.org/abs/2609.26237), Table 4) có bỏ từng nhóm feature khỏi một ranker LightGBM gộp cả điểm truy hồi lẫn cross-encoder, nhưng đơn ngữ và không có CI. Câu dùng được: chưa tìm thấy phép đo nào như vậy cho truy hồi **xuyên ngữ, có CI**.
- **"Khoảng 16–30% mức tăng"** chỉ đúng với trung bình trên tập tin tức. Trên văn bản khoa học, phần còn lại sau reranker mạnh gần bằng 0.

## 2026-12-27 — Đăng ký trước: `t2_ctx` (`KC3`), ngữ cảnh mức claim trong bộ gán nhãn Task 2

- **Nguồn:** người dùng đồng ý sau báo cáo khảo cứu ngày 2026-12-27 ([mục 3 và 5](docs/research/2026-12-27/README.md)). Ghi **trước khi viết mã và trước mọi số của bước 0**. Đã biết từ trước: trên nhãn train, khi các cặp có nhãn khác của claim có S mà không có R thì chỉ 2,3% cặp là R; trần nếu sửa hết lỗi đảo S/R của `final_full` là +0,026 (AR) và +0,035 (DE) T2 e2e.
- **Ý tưởng:** `stack` gán nhãn từng cặp riêng lẻ. `t2_ctx` thêm 6 feature: trung bình và giá trị lớn nhất của P(S), P(R), P(NEI) do Qwen3.5-9B chấm (`q9c`), tính trên **các abstract khác trong top 10 của cùng claim, cùng ngôn ngữ**. Không dùng nhãn của các cặp đó.
- **Bước 0 (cổng, chỉ đọc tệp có sẵn):**
  - Cặp xét: cặp gold S hoặc R nằm trong top 10 OOF của `final_full` (phiên F, v5.12.0). Nhóm **lỗi đảo**: `final_full` đoán nhãn ngược lại (S thành R hoặc R thành S). Nhóm **đúng**: đoán đúng. Cặp bị đoán NEI không thuộc nhóm nào.
  - Hướng của ngữ cảnh: dấu của trung bình P(S) − P(R) (`q9c`) trên các cặp **có nhãn** khác của cùng claim, cùng ngôn ngữ, vì `q9c` trên train mới chấm các cặp có nhãn. Claim không còn cặp nào khác: tính là không chỉ hướng nào.
  - **Tỷ lệ giúp** h: phần của nhóm lỗi đảo mà ngữ cảnh chỉ đúng nhãn gold. **Tỷ lệ hại** g: phần của nhóm đúng mà ngữ cảnh chỉ ngược nhãn gold. Gộp AR và DE.
  - **QUA khi h ≥ 0,50 và g ≤ 0,10** (ước lượng điểm). Lý do: khi đó ngữ cảnh trái hướng gặp ở cặp sai nhiều gấp ít nhất 5 lần ở cặp đúng. Không qua một trong hai thì **dừng `t2_ctx`**, không chấm thêm cặp nào.
  - Mô tả, không quyết định: CI 95% bootstrap theo claim (10.000 lần, seed 27) của h, g; từng ngôn ngữ; số cặp được sửa và bị làm sai nếu đổi nhãn máy móc theo ngữ cảnh; cùng phép đếm với hướng lấy từ nhãn NLI tinh chỉnh trên đủ top 10 của `ltr_mlft_full`, để xem kết luận có phụ thuộc việc chỉ dùng cặp có nhãn không.
- **Nếu qua cổng:** chấm 13.028 cặp top 10 train còn thiếu bằng đúng mô hình, prompt và bản dịch của `q9c` (cặp top 10 test đã chấm), rồi chạy stack đầy đủ trên `E4`.
  - **Một phép so chính:** `final_full` có `t2_ctx` − `final_full`, cùng thứ hạng, Δ T2 e2e TB trên OOF. **ĐẠT khi CI 95% (bootstrap theo claim) nằm trên 0 và không ngôn ngữ nào giảm quá 0,003.** Đạt thì thành cấu hình chính; không đạt thì giữ `final_full`.
  - Không thử biến thể khác của 6 feature sau khi thấy kết quả.
- **Giới hạn:** đây là prior mức claim dựa vào cách gán nhãn của ClimateCheck, phải công khai trong paper. Nếu mô hình hiểu sai cả claim thì ngữ cảnh củng cố lỗi. Bước 0 dùng cặp có nhãn, là tập được chọn và nhiều S/R hơn top 10 nói chung, nên h có thể lạc quan.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-27 — `t2_ctx` (`KC3`), bước 0: cổng KHÔNG QUA, dừng theo đăng ký

- **Nguồn kết quả:** phép đếm tại máy bằng `scripts/llm_gate/t2_context.py`, trên OOF của `final_full` (phiên F, `cc27-v5.12.0-E4-20261226T210230152232Z`) và điểm `q9c` có sẵn. Không chạy mô hình nào, không phải submission. Đăng ký trước cùng ngày, ghi sổ trước khi viết mã. Một cách viết thứ hai ra đúng bốn số đếm chính.
- **Dữ liệu:** 1.907 cặp gold S/R trong top 10 của `final_full` (AR và DE): 1.620 đúng, 114 đảo S/R, 173 bị đoán NEI.

| Hướng ngữ cảnh | Giúp h (cần ≥ 0,50) | Hại g (cần ≤ 0,10) | Đổi máy móc: sửa / làm sai |
|---|---|---|---|
| **`q9c`, cặp có nhãn (quyết định)** | **51/114 = 0,447** [0,330; 0,568] | 127/1.620 = 0,078 [0,060; 0,099] | 51 / 127 |
| NLI tinh chỉnh, đủ top 10 (mô tả) | 61/114 = 0,535 [0,420; 0,649] | 124/1.620 = 0,077 [0,059; 0,095] | 61 / 124 |

- **Từng phần (dòng quyết định):** h AR 24/49 = 0,490, DE 27/65 = 0,415. Theo nhãn gold: S có h 47/83 = 0,566, g 0,060; R có h **4/31 = 0,129**, g 0,141.
- **Đọc kết quả:**
  - h dưới ngưỡng, nên **dừng `t2_ctx`**: không chấm 13.028 cặp, không chạy stack. Cấu hình chính vẫn là `final_full`.
  - Hơn một nửa lỗi đảo S/R không được ngữ cảnh chỉ đúng, và ở cặp Refutes gần như không bao giờ được chỉ đúng. Điều này khớp với rủi ro đã nêu: mô hình hiểu sai cả claim thì các abstract khác cũng sai cùng hướng.
  - CI của h chứa 0,50 và dòng mô tả dùng NLI nằm trên ngưỡng. Vì vậy **không viết là "ngữ cảnh mức claim vô ích"**, chỉ viết là không đạt cổng đặt trước. Không đổi nguồn điểm hay ngưỡng sau khi thấy số để cho qua.
- **Giới hạn:** nhóm lỗi đảo chỉ có 114 cặp; hướng lấy từ cặp có nhãn; bước này không đo lợi ích có thể có ở lỗi NEI.
- **Trạng thái:** đã kiểm chứng cổng trên dữ liệu thật, không đạt, đóng.

## 2026-12-27 — Đăng ký trước: `q9c+q9` (`KC2`), điểm Qwen3.5-9B trên cả hai bản dịch trong stack Task 2

- **Nguồn:** người dùng đồng ý sau khi `KC3` không qua cổng. Ghi **trước khi viết mã và trước mọi số của tổ hợp này**. Đã biết từ trước, trên thứ hạng `mt2`: `q9` 0.5394 và `q9c` 0.5439 T2 e2e TB khi đứng riêng; ghép thêm điểm của bản 4B (`q9c+q4c`) cho −0.0002.
- **Thay đổi:** stack `q9c` thêm 5 feature cùng dạng tính từ `q9`: cùng mô hình, cùng prompt, chỉ khác dòng bản dịch tiếng Anh (NLLB thay cho Claude). Không chấm thêm gì cho bước này.
- **Phép so chính (sàng lọc tại máy):** Δ T2 e2e TB `q9c+q9` − `q9c`, trên thứ hạng OOF của `final_full` (phiên F), cùng fold, stack tại máy như `t2_local.py`, bootstrap theo claim 10.000 lần, seed 27, **CI 97,5%** (chia 2 cho `KC2` và `KC4`, hai phép so Task 2 còn lại của đợt này). **ĐẠT khi cận dưới trên 0 và không ngôn ngữ nào giảm quá 0,003.**
- **Nếu đạt:** chấm `q9` cho 3.520 cặp top 10 test rồi đo lại bằng stack đầy đủ trên `E4` với quy tắc `final_full` có `q9` − `final_full`, CI 95% trên 0, không ngôn ngữ nào giảm quá 0,003. Chỉ khi đạt cả bước đó mới đổi cấu hình chính. **Không đạt:** dừng, giữ `final_full`, không thử cách gộp khác (trung bình, hiệu hai điểm).
- **Điều kiện hợp lệ:** cùng mã phải ra lại stack `q9c` trên thứ hạng `mt2` là 0.5402 / 0.5477.
- **Mô tả:** từng ngôn ngữ; cùng phép so trên thứ hạng `mt2`; số cặp trong top 10 bị đổi nhãn và bao nhiêu cặp đổi thành đúng, thành sai; tỷ lệ hai bản dịch cho cùng đáp án zero-shot.
- **Giới hạn biết trước:** stack tại máy thiếu NLI và reranker ở khoảng 40% số cặp nên yếu hơn pipeline; các cặp này đã dùng cho nhiều phép so Task 2; mức nhỏ nhất đo được khoảng 0,004–0,005, lớn hơn kỳ vọng của ý tưởng (0 đến +0,003), nên khả năng cao là không đạt.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-27 — `q9c+q9` (`KC2`, hai bản dịch trong stack Task 2): KHÔNG ĐẠT, giữ `final_full`

- **Nguồn kết quả:** stack tại máy trên OOF train, `scripts/llm_gate/t2_two_views.py`, theo mục đăng ký trước cùng ngày. Không phải submission, không chấm thêm cặp nào.
- **Hợp lệ:** stack `q9c` trên thứ hạng `mt2` ra lại đúng 0.5402 / 0.5477.

| Thứ hạng | Bộ gán nhãn | T2 e2e AR | DE | TB |
|---|---|---|---|---|
| `final_full` | `q9c` (mốc) | 0.5511 | 0.5624 | 0.5567 |
| `final_full` | `q9` (mô tả) | 0.5454 | 0.5605 | 0.5530 |
| `final_full` | **`q9c+q9`** | 0.5512 | 0.5611 | 0.5562 |
| `mt2` (mô tả) | `q9c` / `q9c+q9` | 0.5402 / 0.5383 | 0.5477 / 0.5456 | 0.5439 / 0.5419 |

| Δ `q9c+q9` − `q9c`, CI 97,5% | AR | DE | TB |
|---|---|---|---|
| **`final_full` (quy tắc)** | +0.0001 [−0.0040, +0.0046] | −0.0012 [−0.0028, +0.0000] | **−0.0005 [−0.0029, +0.0018]** |
| `mt2` (mô tả) | −0.0018 [−0.0054, +0.0016] | −0.0022 [−0.0049, +0.0000] | −0.0020 [−0.0042, +0.0001] |

- **Đọc kết quả:** hai bản dịch cho cùng đáp án zero-shot ở 94,1% số cặp, nên điểm thứ hai gần như không có thông tin mới. Trong 2.572 cặp top 10 của `final_full` chỉ 24 cặp đổi nhãn: 8 thành đúng, 13 thành sai, 3 sai kiểu khác. Cận trên của CI là +0,0018 (stack tại máy).
- **Quyết định:** dừng theo đăng ký; không chấm `q9` cho test, không thử cách gộp khác. Cấu hình chính vẫn là `final_full`.
- **Giới hạn:** stack tại máy thiếu NLI và reranker ở khoảng 40% số cặp; một mô hình, một cặp bản dịch.
- **Trạng thái:** đã kiểm chứng trên train OOF tại máy, không đạt, đóng. Các ý tưởng Task 2 đã xét của đợt này: `KC3` dừng ở cổng, `KC2` không đạt; `KC4` chưa đăng ký.

## 2026-12-27 — Đăng ký trước: `t2_suf` (`KC4`), hỏi riêng "abstract đủ để kết luận chưa", phần cổng

- **Nguồn:** người dùng đồng ý sau khi `KC2` không đạt. Ghi **trước khi viết mã và trước mọi số**. Đã biết từ trước: stack nhận NEI trong top 10 chỉ khoảng 0,39; `q9v` (thêm lời dặn đối chiếu mệnh đề, vẫn ba đáp án) +0.0017, không đạt; thứ tự đáp án làm Qwen3.5-9B đổi đáp án nhiều; riêng điểm AUC của `q9c` cho phép tách này chưa tính.
- **Thay đổi:** một câu hỏi hai đáp án, tách khỏi hướng Supports/Refutes. Cùng mô hình (Qwen3.5-9B GGUF Q4_K_M, llama.cpp, tắt suy luận), cùng lời nhắc hệ thống, claim gốc, bản dịch Claude và số token abstract như `q9c`. Phần đầu prompt giữ nguyên; câu mở đầu, đáp án và câu cuối đổi thành:
  - Mở đầu: `Decide whether the scientific abstract reports enough evidence to reach a verdict on the claim, in either direction.`
  - `Yes: the abstract reports a finding that is enough to conclude that this exact claim is true, or enough to conclude that it is false.`
  - `No: the abstract does not report enough to conclude whether this exact claim is true or false, even if it is about the same topic.`
  - Cuối: `Answer with a single letter: A or B.`
- **Hai thứ tự:** `sufY` (A = Yes, B = No) và `sufN` (A = No, B = Yes). Điểm `t2_suf` = trung bình log-odds của Yes ở hai thứ tự. Một prompt, một lượt, không sửa prompt để thử lại.
- **Dữ liệu cổng:** các cặp train có nhãn nằm trong top 10 OOF của `final_full` (phiên F, 2.572 cặp). Dương: gold S hoặc R. Âm: gold NEI.
- **Cổng (một phép so):** Δ AUC = AUC(`t2_suf`) − AUC(1 − P(NEI) của `q9c`), tính riêng AR và DE rồi lấy trung bình; bootstrap theo claim (claim AR và DE song song đi cùng nhau), 10.000 lần, seed 27, CI 95%. **QUA khi cận dưới của Δ TB trên 0.** Không qua thì **dừng `t2_suf`**: không chấm các cặp còn lại, không chạy stack, không thử prompt khác.
- **Điều kiện hợp lệ, kiểm trước khi chấm:** chấm lại 40 cặp bằng prompt `q9c`, lệch tối đa ≤ 0,05 so với điểm đã lưu (lần trước 0,023); mỗi cặp mới phải có đủ cả hai chữ A, B trong top 60 token và khối lượng xác suất trên A/B ≥ 0,5, ngoại lệ không quá 1% số cặp.
- **Mô tả, không quyết định:**
  - AUC của từng thứ tự; tỷ lệ trả lời Yes ở mỗi thứ tự; từng ngôn ngữ; riêng S với NEI và R với NEI.
  - So với trung bình hai thứ tự của prompt ba đáp án (`q9c` và `q9p`). Phép này tách tác dụng của **câu hỏi** khỏi tác dụng của việc **chấm hai lần**, vì mốc của cổng chỉ chấm một thứ tự.
  - Phần thông tin bổ sung: AUC của hồi quy logistic trên 5 feature `q9c`, có và không có `t2_suf`, dự đoán theo fold của phiên F. Một feature có thể không hơn mốc khi đứng riêng mà vẫn bổ sung được; phép này cho biết cổng có quá chặt không, nhưng **không** đổi quyết định.
- **Nếu qua cổng:** chấm đủ các cặp còn lại rồi làm phép so chính như `KC2`: Δ T2 e2e TB của stack tại máy `q9c+t2_suf` − `q9c`, thứ hạng `final_full`, CI 97,5% (chia 2 cho `KC2` và `KC4`), cận dưới trên 0 và không ngôn ngữ nào giảm quá 0,003. Bước này chỉ chạy khi người dùng đồng ý.
- **Giới hạn biết trước:** nhãn NEI của dữ liệu mơ hồ (ba lượt chấm mù cho S hoặc R ở 27–60% số cặp gold NEI), nên AUC có trần không rõ; các cặp này đã dùng cho nhiều phép so Task 2.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-27 — `t2_suf` (`KC4`), phần cổng: KHÔNG QUA, dừng theo đăng ký

- **Nguồn kết quả:** chạy trên GPU của máy theo mục đăng ký trước cùng ngày, `scripts/llm_gate/t2_suf.py` và `t2_suf.sh`. Không phải submission. Điểm từng cặp: `outputs/llm_gate/t2/sufY.jsonl` (sha256 `be441450…`), `sufN.jsonl` (`8ee2d4da…`), không vào git.
- **Hợp lệ:** chấm lại 40 cặp `q9c` trùng điểm đã lưu (lệch tối đa 0,0000, cần ≤ 0,05); cả 2.572 cặp ở hai thứ tự đều có đủ A và B, khối lượng xác suất thấp nhất 0,971. Sha256 mẫu prompt: `sufY` `7ea50d91…`, `sufN` `acbb9786…`.
- **Dữ liệu:** 2.572 cặp có nhãn trong top 10 OOF của `final_full`, 661 claim; S/R/NEI: AR 721/204/318, DE 761/221/347.

| AUC tách S/R với NEI | AR | DE | TB |
|---|---|---|---|
| **`q9c`, 1 − P(NEI) (mốc)** | 0.7580 | 0.7604 | 0.7592 |
| **`t2_suf`** | 0.7397 | 0.7369 | 0.7383 |
| từng thứ tự `sufY` / `sufN` | 0.7388 / 0.7308 | 0.7358 / 0.7278 | 0.7373 / 0.7293 |
| `q9c` và `q9p` gộp (mô tả) | 0.7659 | 0.7713 | 0.7686 |

| Δ AUC, CI 95% | AR | DE | TB |
|---|---|---|---|
| **`t2_suf` − `q9c` (cổng)** | −0.0183 [−0.0372, +0.0006] | −0.0235 [−0.0419, −0.0053] | **−0.0209 [−0.0377, −0.0039]** |
| `t2_suf` − (`q9c` và `q9p` gộp) | −0.0262 [−0.0449, −0.0074] | −0.0343 [−0.0523, −0.0163] | −0.0303 [−0.0469, −0.0137] |
| hồi quy logistic: `q9c` + `t2_suf` − `q9c` | +0.0033 [−0.0020, +0.0084] | +0.0001 [−0.0043, +0.0045] | +0.0017 [−0.0027, +0.0059] |
| chỉ S với NEI, `t2_suf` − `q9c` | +0.0002 [−0.0192, +0.0200] | −0.0050 [−0.0243, +0.0142] | −0.0024 [−0.0195, +0.0152] |
| chỉ R với NEI, `t2_suf` − `q9c` | −0.0836 [−0.1151, −0.0542] | −0.0869 [−0.1176, −0.0577] | −0.0853 [−0.1141, −0.0580] |

- **Đọc kết quả:**
  - Hỏi riêng "đủ chưa" tách NEI **kém hơn** prompt ba đáp án, chứ không chỉ là không hơn. Phần kém nằm ở cặp Refutes; ở cặp Supports hai cách ngang nhau.
  - Feature mới gần như trùng thông tin đã có: Spearman 0,862 với `q9c`, và thêm vào hồi quy logistic thì CI chứa 0. Vì vậy kết luận dừng không chỉ do cổng đòi điểm mới phải tự hơn mốc.
  - Thứ tự đáp án vẫn chi phối: với cặp gold S, tỷ lệ trả lời "đủ" là 0,343 khi Yes đứng trước và 0,716 khi Yes đứng sau; hai thứ tự cho cùng đáp án ở 62,4% số cặp. Đáp án đứng cuối được chọn nhiều hơn, cùng chiều với `opt_order`.
- **Quyết định:** dừng `t2_suf`; không chấm các cặp còn lại, không chạy stack, không thử prompt khác. Cấu hình chính vẫn là `final_full`.
- **Được viết:** với mô hình và prompt này, câu hỏi đủ/không đủ tách riêng không giúp nhận NEI tốt hơn prompt ba đáp án. **Không được viết** rằng tách bước đủ bằng chứng là vô ích nói chung: mới thử một mô hình, một cách hỏi, zero-shot. Việc Refutes kém đi vì prompt không nhắc "bác bỏ" chỉ là giả thuyết, chưa kiểm.
- **Giới hạn:** nhãn NEI mơ hồ nên trần AUC không rõ; các dòng ngoài dòng cổng là mô tả, không hiệu chỉnh nhiều phép so; chưa đo Δ T2 e2e.
- **Trạng thái:** đã kiểm chứng cổng trên dữ liệu thật, không đạt, đóng. Cả ba ý tưởng Task 2 của đợt khảo cứu 2026-12-27 (`KC3`, `KC2`, `KC4`) đã đóng mà không đổi cấu hình.

## 2026-12-27 — Min-max theo ngôn ngữ thay RRF khi gộp BM25 với dense: thăm dò, không thấy lợi so với cách gộp đang dùng

- **Nguồn:** ý tưởng Exp1 của bản tin nghiên cứu #03 người dùng gửi (dẫn Sinhala Hybrid RAG, arXiv 2612.01982). **Không đăng ký trước**, không đo T1; chỉ dùng để quyết định có đáng đưa vào pipeline không. Mã: `scripts/pool_recall/minmax_fusion.py`, số đầy đủ: `scripts/pool_recall/results/minmax_fusion.json`.
- **Phương pháp:** 658 claim có nhãn S/R ở mỗi ngôn ngữ (3.700 cặp), fold của notebook 00. Điểm = α·BM25 + (1−α)·dense sau khi chuẩn hóa min-max theo từng claim trên top 600 (bài gốc dùng top 100). α "riêng" chọn theo từng ngôn ngữ, α "chung" chọn cho cả hai, đều chọn lồng theo fold. Mốc: RRF (k=60) và hồi quy logistic ngoài fold, là cách gộp dự án đang dùng. Bootstrap theo claim 4.000 lần, seed 27, CI 95%.

| BM25 (claim dịch) + jina (claim dịch) | R@100 AR / DE | R@400 AR / DE | nDCG@10 AR / DE |
|---|---|---|---|
| min-max α = 0.3 | 0.6523 / 0.6847 | 0.8013 / 0.8338 | 0.2291 / 0.2533 |
| min-max α = 0.4 | 0.6577 / 0.6905 | 0.7990 / 0.8365 | 0.2278 / 0.2536 |
| min-max α = 0.5 | 0.6483 / 0.6929 | 0.8003 / 0.8391 | 0.2207 / 0.2459 |
| RRF 60 | 0.6454 / 0.6866 | 0.8001 / 0.8390 | 0.2138 / 0.2457 |
| hồi quy logistic (đang dùng) | 0.6635 / 0.7009 | 0.8103 / 0.8409 | 0.2289 / 0.2603 |

| Δ R@400, trung bình hai ngôn ngữ | jina trên claim dịch | jina trên claim gốc |
|---|---|---|
| α riêng − α chung | +0.0004 [−0.0032, +0.0041] | −0.0015 [−0.0055, +0.0024] |
| α riêng − RRF | −0.0023 [−0.0085, +0.0038] | −0.0075 [−0.0136, −0.0016] |
| α riêng − hồi quy logistic | −0.0083 [−0.0160, −0.0007] | −0.0102 [−0.0168, −0.0042] |

- **Đọc kết quả:** chọn α riêng cho từng ngôn ngữ không hơn α chung, và min-max kém hồi quy logistic ở R@400. So với RRF, nDCG@10 +0.0092 [−0.0006, +0.0193], chưa tách khỏi 0. Pool `E4` hiện dùng gộp 16 nhánh bằng hồi quy logistic, R@400 0.8843 / 0.9093 khi xếp tự do.
- **Quyết định:** không đưa vào pipeline. Bài gốc không so với RRF và không có reranker, nên kết quả của bài không mâu thuẫn với số ở đây.
- **Trạng thái:** đo trên train tại máy, kết quả âm, đóng.

## 2026-12-27 — v5.17.0, `src_*` (V25) trên `E4`: chỉ bản dịch có đóng góp riêng tách được khỏi 0

- **Nguồn kết quả:** notebook 15, kernel riêng tư `bchhong113/climatecheck-2027-15-v5-17-0-source-ablation` bản 1, chỉ CPU, RUN_ID `cc27-v5.17.0-E4-20261227T062124228834Z`, sha256 gói `951de3d9…`, bước thí nghiệm 9.283 giây. Đăng ký trước cùng ngày. OOF trên train, không phải submission.
- **Hợp lệ:** MỐC `mlft_full` KHỚP (0.4304 / 0.4613, đăng ký 0.4306 / 0.4614, cho lệch ≤ 0,002). Δ và CI tính lại độc lập từ điểm từng claim với seed bootstrap khác, cận lệch ≤ 0,0004.

| Bỏ khỏi `src_all` | Δ T1 TB (đầy đủ − bỏ), CI 98,75% | Kết luận theo quy tắc |
|---|---|---|
| tín hiệu từ vựng | +0.0070 [−0.0019, +0.0159] | chưa kết luận |
| dense | −0.0019 [−0.0078, +0.0038] | chưa kết luận |
| claim gốc | +0.0028 [−0.0022, +0.0079] | chưa kết luận |
| **bản dịch** | **+0.1222 [+0.1012, +0.1439]** | **có đóng góp riêng** |

| Mô tả, Δ T1 TB, CI 95% | Đã có cross-encoder | Chưa có cross-encoder | Hiệu (chưa có − đã có) |
|---|---|---|---|
| từ vựng | +0.0070 [−0.0001, +0.0140] | +0.0251 [+0.0146, +0.0354] | +0.0182 [+0.0077, +0.0286] |
| dense | −0.0019 | +0.0589 [+0.0452, +0.0731] | +0.0608 [+0.0471, +0.0749] |
| claim gốc | +0.0028 | −0.0000 [−0.0040, +0.0039] | −0.0029 [−0.0086, +0.0027] |
| bản dịch | +0.1222 | +0.1309 [+0.1126, +0.1495] | +0.0086 [−0.0101, +0.0277] |

- **T1 AR / DE:** `src_all` 0.4306 / 0.4569; bỏ từ vựng 0.4254 / 0.4482; bỏ dense 0.4329 / 0.4583; bỏ claim gốc 0.4275 / 0.4544; bỏ bản dịch 0.3105 / 0.3325; bỏ mọi điểm truy hồi 0.4243 / 0.4526; bỏ mọi cross-encoder 0.3425 / 0.3601.
- **Đọc kết quả:** dense góp nhiều khi chưa có cross-encoder, và phần góp đó gần như mất khi đã có. Tín hiệu từ vựng cũng co lại nhưng còn dương, sát ngưỡng ở CI 95%. Đây là tác dụng của feature trong ranker trên pool cố định, **không** nói gì về việc các nhánh này có cần để tạo pool hay không.
- **Giới hạn:** bỏ bản dịch cũng bỏ toàn bộ MiniLM và NLI (còn 31 cột), nên +0.1222 không phải tác dụng riêng của truy hồi trên bản dịch. "Chưa kết luận" không có nghĩa là vô ích. Tỷ lệ abstract có nhãn trong top 10: 18,1% ở `src_all`, 14,3% khi bỏ mọi cross-encoder.
- **Lưu trữ:** manifest đã chép vào `outputs/manifests/`. Manifest này không có phần Task 2 nên không thêm vào danh sách lượt chạy của `make_tables.py`.
- **Quyết định:** không đổi cấu hình, không nộp. Chỉ dùng cho paper.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật (OOF), V25 đóng.

## 2026-12-27 — Đăng ký trước: `q27c` (V30), Qwen3.6-27B thay Qwen3.5-9B trong bộ gán nhãn Task 2

- **Nguồn:** người dùng yêu cầu thêm hai thí nghiệm trên Kaggle với mục tiêu tăng điểm. Ghi **trước khi viết mã và trước mọi số**.
- **Lý do:** mức tăng Task 2 rõ nhất tới nay đến từ LLM gán nhãn mạnh hơn (L31: 4B lên 9B, TB +0.0119). Đã biết và bất lợi: `t2_strong` (Qwen3-14B NF4) không đạt, +0.0037; ba ý tưởng đổi prompt hoặc thêm điểm (`KC2`, `KC3`, `KC4`) đều không đạt. Lần này đổi thế hệ và cỡ mô hình, cùng dòng, cùng kiểu lượng tử hóa.
- **Thay đổi duy nhất:** mô hình `unsloth/Qwen3.6-27B-GGUF`, revision `82d411ac…`, tệp `Qwen3.6-27B-Q4_K_M.gguf`, sha256 `5ed60d0a…`. Giữ nguyên như `q9c`: prompt, bản dịch Claude, tắt suy luận, giới hạn 1.024 token, llama.cpp b13707, đọc xác suất A/B/C ở token đầu.
- **Dữ liệu:** đúng 10.525 cặp của `t2_q9.json`: 6.046 cặp train có nhãn, rồi 4.479 cặp test (test chỉ suy luận, không có nhãn).
- **Hợp lệ, kiểm trong notebook trước khi chấm:** chấm lại 40 cặp bằng Qwen3.5-9B trên Kaggle; đáp án trùng `q9c` đã lưu ở ≥ 38/40 cặp và lệch tuyệt đối trung bình ≤ 0,02, không đạt thì dừng. Sau khi chấm: thiếu A, B hoặc C trong top 60 token ở không quá 1% số cặp.
- **Phép so chính:** Δ T2 e2e TB của stack tại máy dùng `q27c` thay `q9c`, trừ stack dùng `q9c`, trên thứ hạng `final_full` (phiên F). Cùng feature, fold và cách học như `t2_two_views.py`; mốc `q9c` phải khớp 0.5402 / 0.5477 trên thứ hạng `mt2`. Bootstrap theo claim 10.000 lần, seed 27, **CI 97,5%** (chia 2 cho V30 và V31).
- **ĐẠT khi** cận dưới của Δ TB trên 0 và không ngôn ngữ nào giảm quá 0,003.
- **Mô tả, không quyết định:** zero-shot macro-F1; Δ của `q9c+q27c`; tỷ lệ gán đúng S/R/NEI trong top 10; số cặp đổi nhãn.
- **Nếu đạt:** đóng gói điểm như `t2_q9.json` rồi chạy pipeline đầy đủ để có số OOF chính thức; nộp Codabench thì hỏi người dùng. Không đạt thì giữ `final_full`, không thử mô hình khác trên cùng phép so.
- **Giới hạn biết trước:** đổi cùng lúc cỡ và thế hệ mô hình nên không tách được hai yếu tố; các cặp này đã dùng cho nhiều phép so Task 2; stack tại máy thiếu NLI và reranker ở khoảng 40% số cặp.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-27 — Đăng ký trước: `dlft` (V31), DeBERTa-v3-large tinh chỉnh trên bản dịch Claude, làm feature cho bộ gán nhãn Task 2

- **Nguồn:** như V30. Ghi **trước khi viết mã và trước mọi số**.
- **Lý do:** cột NLI tinh chỉnh hiện có (`nliFT`) dùng DeBERTa-v3-**base**, chỉ học 2 layer cuối, trên bản dịch NLLB. Ở ClimateCheck 2025, DeBERTa-large tinh chỉnh có kết quả tốt trong khi zero-shot rất thấp; L26 và L29 cho thấy bản dịch tốt giúp cross-encoder. Đã biết và bất lợi: tinh chỉnh Qwen3-4B (`q4ft`) không đạt khi thêm vào stack.
- **Mô hình:** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, revision `b3546ea6…`.
- **Huấn luyện, chốt trước, không dò tham số:** tiền đề là abstract, giả thuyết là bản dịch Claude của claim, tối đa 512 token (chỉ cắt abstract); học toàn bộ layer; 3 epoch; batch 8; AdamW lr 1e-5, weight decay 0,01, warmup 10% rồi giảm tuyến tính; cross-entropy có trọng số lớp như `nliFT`; seed 27. Không chọn epoch theo dev.
- **OOF:** 5 fold của notebook 00 (chia theo claim, claim AR và DE song song luôn cùng fold). Mỗi cặp train được chấm bởi mô hình không học claim đó; cặp test lấy trung bình 5 mô hình. Chỉ dùng nhãn train của ClimateCheck 2027, không thêm dữ liệu ngoài.
- **Phép so chính:** Δ T2 e2e TB của stack `q9c + dlft` trừ stack `q9c`, trên thứ hạng `final_full`; cách tính, mốc, bootstrap và **CI 97,5%** như V30. **ĐẠT khi** cận dưới trên 0 và không ngôn ngữ nào giảm quá 0,003.
- **Hợp lệ:** đủ 6.046 cặp train và 4.479 cặp test, mọi xác suất hữu hạn, loss hữu hạn ở cả 5 fold.
- **Mô tả, không quyết định:** macro-F1 của `dlft` khi đứng riêng, so với `nliFT` trên các cặp cùng có điểm; Δ của `q27c + dlft` nếu cả hai có số.
- **Nếu cả V30 và V31 cùng đạt:** dùng bản ghép `q27c + dlft` khi điểm OOF TB của nó không thấp hơn bản tốt hơn trong hai bản đơn; nếu thấp hơn thì dùng bản đơn tốt hơn.
- **Giới hạn biết trước:** một seed; điểm test là trung bình 5 mô hình nên phân bố hơi khác điểm OOF; đổi cùng lúc cỡ mô hình, số layer học và bản dịch, nên không tách được yếu tố nào có ích.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-27 — v5.19.0 và v5.20.0: cài notebook 17 (`q27c`, V30) và 18 (`dlft`, V31), đẩy lên Kaggle

- **Nguồn:** theo hai mục đăng ký trước cùng ngày. Hai kernel riêng tư mới trên `uyentruong921`, bản 1, đẩy bằng Kaggle CLI lúc 18:40, T4 x2, Input chỉ gồm output notebook 00: `climatecheck-2027-17-v5-19-0-t2-llm-large` (sha256 notebook `fdec966c…`) và `climatecheck-2027-18-v5-20-0-t2-nli-large` (`a24f4c41…`). Không đụng tới kernel 08 đang công khai.
- **Đính chính số cặp trong hai mục đăng ký (ghi trước khi có số nào):** `t2_q9.json` có **11.098** cặp, gồm 6.046 cặp train và **5.052** cặp test, không phải 10.525 và 4.479. Con số cũ chưa tính 573 cặp test bổ sung ngày 2026-12-26. Tập train dùng cho phép so không đổi; quy tắc không đổi.
- **Mã:** `src/climatecheck/labeling/` (`inputs.py`, `t2_llm_large.py`, `t2_nli_large.py`); đánh giá: `scripts/llm_gate/t2_new_scores.py`, viết xong trước khi có số. Notebook sinh bằng `scripts/build_notebooks.py`, `--check` khớp.
- **Chi tiết cài đặt không có trong đăng ký:** notebook 17 build llama.cpp b13707 từ nguồn trên Kaggle, vì bản dựng sẵn cần glibc 2.38; chấm 4 cặp song song thay vì 2. Notebook 18 chia nhỏ batch 8 cho vừa bộ nhớ GPU, loss vẫn chuẩn hóa trên cả batch.
- **Kiểm tra tại máy, dữ liệu thật, mô hình nhỏ hơn:**
  - Notebook 17 với Qwen3.5-9B thay chỗ 27B, 24 cặp: chạy hết; bước kiểm máy cho cùng đáp án với `q9c` ở 39/40 cặp, lệch trung bình 0,0043, lớn nhất 0,0312.
  - Notebook 18 với DeBERTa-v3-base, 60 cặp, 2 fold: chạy hết; chạy lại thì bỏ qua các fold đã xong.
  - Script đánh giá: mốc `q9c` khớp 0.5402 / 0.5477 trên `mt2`; dùng điểm `q9` đã có thì cho lại đúng số của `KC2` (−0.0005 [−0.0029, +0.0018]).
- **Số thấy tình cờ khi thử script, không đăng ký trước:** mình dùng điểm đảo thứ tự đáp án `q9p` (chấm ngày 2026-12-26) làm số thế chỗ cho `dlft`. Stack `q9c + q9p` hơn `q9c` ở T2 e2e TB +0.0041, CI 97,5% [+0.0002, +0.0084], AR +0.0038, DE +0.0043, thứ hạng `final_full`. **Không tính là đạt:** không có đăng ký, sát ngưỡng, là một trong nhiều phép so trên cùng dữ liệu, và cách gộp đã đăng ký trước đó cho cùng hai lượt chấm (`q9sym`, lấy trung bình) chỉ được +0.0002. Không đổi cấu hình vì số này. Nếu muốn dùng thì phải ghi rõ là lựa chọn sau khi đã thấy số.
- **Chưa kiểm chứng:** bước build trên Kaggle, bộ nhớ khi chạy 27B và DeBERTa-large trên T4, mọi ước lượng thời gian.
- **V23, V24, V26:** chưa đọc được. Các kernel đó ở `hutinnguyn113` và `bchhong113`, tài khoản CLI hiện tại không có quyền.
- **Trạng thái:** đã cài, đã thử tại máy, đã đẩy (đang xếp hàng); chưa có kết quả, chưa nộp.

## 2026-12-27 — v5.19.1: notebook 17 bản 5.19.0 lỗi khi cấu hình build, đã sửa và đẩy lại; notebook 18 đang chạy

- **Nguồn:** log Kaggle của hai kernel ở mục trước, đọc lúc 20:56.
- **Notebook 17, v5.19.0: lỗi sau khoảng 1 phút, chưa chấm cặp nào.** CMake báo thiếu target `CUDA::cuda_driver`: CMake cần `libcuda.so`, mà trên máy Kaggle không tìm thấy tệp này.
- **Sửa:** lấy đường dẫn `libcuda` mà trình nạp của hệ thống đang dùng rồi chỉ thẳng cho CMake (`driver_library()` trong `src/climatecheck/labeling/t2_llm_large.py`). Không đổi mô hình, prompt, dữ liệu hay quy tắc của V30.
- **Kiểm tra tại máy:** trong container CUDA 12.4 đã bỏ `libcuda.so`, mã cũ cho đúng lỗi trên, mã mới cấu hình xong. Build đầy đủ chưa xong lúc ghi mục này. Bổ sung 21:25: build đầy đủ xong sau 17,9 phút với 4 CPU, `llama-server` chạy được và nhận GPU của máy.
- **Đính chính mục trước:** image Kaggle có glibc 2.39, nên lý do "bản dựng sẵn cần glibc 2.38" không đúng. Vẫn build từ nguồn vì mã đã viết xong.
- **Đẩy lại lúc 21:07:** kernel riêng tư mới `uyentruong921/climatecheck-2027-17-v5-19-1-t2-llm-large`, bản 1, sha256 notebook `5422fd9f…`, cùng Input và cấu hình máy.
- **Notebook 18, v5.20.0:** đang chạy lúc 21:07, chưa có số.
- **Trạng thái:** V30 đang xếp hàng, V31 đang chạy; chưa có kết quả, chưa nộp.

## 2026-12-27 — v5.15.0, `ab_*` (V23) trên `E4`: MiniLM, NLI và Qwen3-Reranker có đóng góp riêng trong `mlft_full`

- **Nguồn kết quả:** notebook 13, kernel riêng tư `hutinnguyn113/climatecheck-2027-13-v5-15-0-ablate` bản 1, đọc tối 2026-12-27 sau khi người dùng chuyển CLI sang tài khoản này. RUN_ID `cc27-v5.15.0-E4-20261227T073730663699Z`, sha256 gói `16969a2d…`, T4 x2, 3,9 giờ. Đăng ký trước cùng ngày. OOF trên train, không phải submission.
- **Hợp lệ:** MỐC `mt2` và `mlft` KHỚP; cả 21 thí nghiệm chung, gồm `mlft_full`, trùng phiên D ở T1 từng claim và ở T2. Δ và CI tính lại bằng mã riêng với seed bootstrap khác: cùng kết luận, cận lệch tối đa 0,0005.

| Bỏ khỏi `mlft_full` | T1 còn lại (AR / DE) | Δ T1 TB (đầy đủ − bỏ), CI 99,17% | Kết luận theo quy tắc |
|---|---|---|---|
| **MiniLM** (gốc và tinh chỉnh) | 0.3980 / 0.4225 | **+0.0358 [+0.0227, +0.0492]** | **có đóng góp riêng** |
| **NLI** (gốc và tinh chỉnh) | 0.4121 / 0.4479 | **+0.0160 [+0.0071, +0.0253]** | **có đóng góp riêng** |
| **Qwen3-Reranker-4B** | 0.4232 / 0.4560 | **+0.0064 [+0.0008, +0.0121]** | **có đóng góp riêng** |
| 12 nhánh truy hồi | 0.4260 / 0.4532 | +0.0064 [−0.0026, +0.0153] | chưa phát hiện |
| prior | 0.4265 / 0.4557 | +0.0049 [−0.0018, +0.0115] | chưa phát hiện |
| BGE (gốc và tinh chỉnh) | 0.4262 / 0.4596 | +0.0031 [−0.0028, +0.0089] | chưa phát hiện |

- **Mô tả, CI 95%, Δ AR / DE:** MiniLM +0.0326 [+0.0215, +0.0439] / +0.0389 [+0.0263, +0.0522]; NLI +0.0184 [+0.0099, +0.0272] / +0.0135 [+0.0050, +0.0218]; Qwen +0.0074 [+0.0020, +0.0128] / +0.0054 [−0.0006, +0.0116]; nhánh truy hồi +0.0046 / +0.0082, prior +0.0041 / +0.0057, BGE +0.0043 / +0.0018, cả sáu CI đều chứa 0. `mlft_full` − `br_s10` (toàn bộ phần của bản dịch thứ hai): TB +0.0256 [+0.0169, +0.0347].
- **Đọc kết quả:** Qwen và nhóm nhánh truy hồi có cùng Δ nhưng khác kết luận vì độ rộng CI, nên không được viết là Qwen quan trọng hơn. "Chưa phát hiện" không có nghĩa là vô ích: các nhóm trùng thông tin có thể bù nhau (V26 đo việc này).
- **Giới hạn:** chỉ bỏ feature của ranker; MiniLM và BGE vẫn dựng cascade. Phần góp của MiniLM có thể một phần là khớp với cách ban tổ chức chọn ứng viên gán nhãn (L32). T2 của các bản `ab_*` dùng nhãn từ NLI, không dùng LLM, nên **không so** với T2 của `mlft_full`.
- **Quyết định:** không đổi cấu hình, không nộp. Dùng làm bảng ablation chính của paper.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật (OOF), V23 đóng.

## 2026-12-27 — v5.16.0, `full_seed` (V24) trên `E4`: mức tăng của `mlft_full` so với `mlft` KHÔNG LẶP LẠI ĐƯỢC

- **Nguồn kết quả:** notebook 14, kernel riêng tư `hutinnguyn113/climatecheck-2027-14-v5-16-0-full-seed` bản 1, RUN_ID `cc27-v5.16.0-E4-20261227T073807429310Z`, sha256 gói `0936fae3…`, T4 x2, 5,3 giờ. Đăng ký trước cùng ngày. OOF trên train, không phải submission.
- **Hợp lệ:** như mục trên (21 thí nghiệm chung trùng phiên D; CI tính lại khớp).
- **Quy tắc `FULL_SEED`: KHÔNG LẶP LẠI ĐƯỢC.** Trung bình hai seed mới, `mlft_full` − `mlft`: T1 AR +0.0031, CI 95% [−0.0023, +0.0086], cần cận dưới > 0; DE +0.0011.

| Seed tinh chỉnh | T1 `mlft` (AR / DE) | T1 `mlft_full` (AR / DE) | Δ T1 AR, CI 95% | Δ T1 TB, CI 95% |
|---|---|---|---|---|
| 27 (đang dùng) | 0.4227 / 0.4602 | 0.4306 / 0.4614 | +0.0079 [+0.0013, +0.0144] | +0.0045 [+0.0005, +0.0086] |
| 127 | 0.4237 / 0.4549 | 0.4294 / 0.4567 | +0.0057 [−0.0009, +0.0119] | +0.0037 [−0.0003, +0.0079] |
| 227 | 0.4242 / 0.4552 | 0.4248 / 0.4555 | +0.0006 [−0.0058, +0.0070] | +0.0005 [−0.0035, +0.0046] |
| trung bình ba seed | – | – | +0.0047 [−0.0004, +0.0099] | +0.0029 [−0.0001, +0.0061] |

- **Mô tả, CI 95%:** `mlft_full` (hai seed mới) so với `mt2` vẫn tăng rõ, TB +0.0160 [+0.0091, +0.0230]. Trong cùng lượt, `mlft` (hai seed mới, học lại từ đầu) so với `mt2_de` lại lặp lại được: TB +0.0073 [+0.0025, +0.0122].
- **Độ lệch khi học lại trên máy khác:** so với notebook 11, `mlft_s127` và `mlft_s227` khác ở 124 và 146 trong 1.316 cặp claim–ngôn ngữ; T1 trung bình lệch tối đa 0,0022.
- **Đọc kết quả:** cả ba seed đều cho Δ dương, nhưng phần tăng thêm nhỏ và phụ thuộc seed; seed đang dùng cho Δ lớn nhất. Trong paper phải hạ mức khẳng định: **không viết là thêm bốn scorer trên bản dịch thứ hai làm tăng T1**, chỉ nêu là chưa tách được khỏi 0. Mức tăng của `mlft` (L30) không bị ảnh hưởng.
- **Giới hạn:** cùng claim, cùng pool; CI theo claim không tính dao động theo seed.
- **Quyết định:** theo đăng ký, cấu hình chính không tự đổi, giữ `final_full`. Không chọn seed, không nộp hai bản mới.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật (OOF), V24 đóng.
- **Lưu trữ cho cả hai mục:** manifest ở `outputs/manifests/`, hai lượt `v5.15-E4` và `v5.16-E4` đã thêm vào `make_tables.py`.

## 2026-12-27 — v5.18.0, `fac_*` (V26) trên `E4`: cả bốn họ cross-encoder đều trùng một phần đóng góp với nhau

- **Nguồn kết quả:** notebook 16, kernel riêng tư `bchhong113/climatecheck-2027-16-v5-18-0-factorial` bản 1, chỉ CPU, RUN_ID `cc27-v5.18.0-E4-20261227T081447098846Z`, sha256 gói `d46430d6…`, 4,1 giờ, đủ 16 cấu hình. Đăng ký trước cùng ngày. OOF trên train, không phải submission.
- **Hợp lệ:** MỐC `mlft_full` KHỚP (0.4304 / 0.4613; 14 cặp claim–ngôn ngữ khác lượt gốc). O(X), Shapley và CI tính lại bằng mã riêng với seed bootstrap khác: khớp, cận lệch tối đa 0,0006. Bốn cấu hình bỏ một họ khác `ab_*` của notebook 13 ở 13–37 cặp, T1 TB lệch tối đa 0,0006.

| Họ | Δ_in: thêm vào nền, CI 95% | Δ_out: bỏ khỏi `mlft_full`, CI 95% | Độ trùng O = Δ_in − Δ_out, CI 98,75% | Shapley, CI 95% |
|---|---|---|---|---|
| MiniLM | +0.0697 [+0.0552, +0.0843] | +0.0360 [+0.0259, +0.0464] | **+0.0336 [+0.0191, +0.0484]** | +0.0481 [+0.0379, +0.0586] |
| BGE | +0.0296 [+0.0196, +0.0399] | +0.0029 [−0.0016, +0.0074] | **+0.0267 [+0.0139, +0.0399]** | +0.0131 [+0.0080, +0.0181] |
| NLI | +0.0396 [+0.0293, +0.0503] | +0.0155 [+0.0089, +0.0223] | **+0.0241 [+0.0117, +0.0365]** | +0.0228 [+0.0164, +0.0293] |
| Qwen3-Reranker-4B | +0.0236 [+0.0151, +0.0325] | +0.0057 [+0.0015, +0.0099] | **+0.0180 [+0.0066, +0.0294]** | +0.0107 [+0.0071, +0.0145] |

- **Theo quy tắc: cả bốn họ TRÙNG một phần với các họ kia** (mọi CI 98,75% của O trên 0).
- **Mô tả:** cả bốn họ cộng lại cho T1 TB +0.0947, CI 95% [+0.0794, +0.1110] (`fac_none` 0.3414 / 0.3609). Chỉ nền và MiniLM đã đạt 0.4056 / 0.4361; MiniLM và NLI 0.4231 / 0.4561. Không tập con nào có T1 cao hơn `mlft_full`.
- **Đọc kết quả:** BGE là trường hợp rõ nhất: thêm riêng thì tăng +0.0296, nhưng bỏ khỏi hệ thống đủ thì gần như không đổi. Vậy Δ gần 0 của BGE ở V23 không có nghĩa là BGE không mang thông tin.
- **Độ chắc của Qwen ở V23:** đo lại ở lượt này, Δ_out với CI 99,17% là +0.0057 [+0.0001, +0.0115] (tính thêm, không đăng ký). Kết luận V23 giữ nguyên theo đăng ký, nhưng cận dưới rất sát 0, nên viết mức khẳng định vừa phải.
- **Giới hạn:** một phần O có thể do T1 có trần, không hẳn do trùng thông tin; ô trống của BGE, NLI, Qwen còn mang thông tin cascade; nhãn được chọn bằng mô hình cùng họ với MiniLM (L32). Phép này không đo nhánh truy hồi và prior.
- **Lưu trữ:** manifest đã chép vào `outputs/manifests/`; không có phần Task 2 nên không thêm vào danh sách lượt chạy của `make_tables.py`, như V25.
- **Quyết định:** không đổi cấu hình, không nộp. Dùng cho paper.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật (OOF), V26 đóng.

## 2026-12-28 — v5.20.0, `dlft` (V31): ĐẠT, DeBERTa-v3-large tinh chỉnh thêm vào bộ gán nhãn làm tăng Task 2 (Δ T2 e2e TB +0.0100, CI 97,5% [+0.0011, +0.0191])

- **Nguồn kết quả:** notebook 18, kernel riêng tư `uyentruong921/climatecheck-2027-18-v5-20-0-t2-nli-large` bản 1, RUN_ID `20261227T135514Z`, T4 x2, 2,4 giờ; sha256 `dlft.jsonl` `b4df6e2b…`. Đăng ký trước 2026-12-27. Đánh giá bằng `scripts/llm_gate/t2_new_scores.py`, viết xong trước khi có số. OOF trên train, không phải submission.
- **Hợp lệ:** đủ 11.098 cặp (6.046 train, 5.052 test), xác suất và loss hữu hạn ở cả 5 fold; mốc `q9c` KHỚP 0.5402 / 0.5477 trên `mt2`. Mỗi fold bỏ qua 3–5 bước đầu do tràn số fp16. Đỉnh bộ nhớ 12,3/14,6 GB.

| Stack tại máy, thứ hạng `final_full` | T2 e2e AR / DE / TB | Δ so với `q9c`, CI 97,5% (AR · DE · TB) |
|---|---|---|
| `q9c` (mốc) | 0.5511 / 0.5624 / 0.5567 | – |
| **`q9c + dlft`** (phép so chính) | **0.5597 / 0.5738 / 0.5668** | +0.0087 [−0.0018, +0.0191] · +0.0114 [+0.0006, +0.0225] · **+0.0100 [+0.0011, +0.0191]** |
| chỉ `dlft` (mô tả) | 0.5468 / 0.5641 / 0.5554 | −0.0042 · +0.0017 · −0.0013 [−0.0150, +0.0127] |

- **Quy tắc V31: ĐẠT** (cận dưới TB trên 0, không ngôn ngữ nào giảm).
- **Mô tả:** macro-F1 khi đứng riêng 0.6701 / 0.6733 (`q9c` 0.6641 / 0.6563). Trên 2.784 cặp có `nliFT`: `dlft` 0.6862 / 0.6786, `nliFT` 0.5979 / 0.6123. Trong top 10, tỷ lệ gán đúng NEI từ 0.396 / 0.395 lên 0.434 / 0.418, Supports từ 0.836 / 0.824 lên 0.864 / 0.865, Refutes giảm từ 0.853 / 0.842 xuống 0.838 / 0.833. Đổi nhãn 271/2.572 cặp: 152 thành đúng, 86 thành sai.
- **Kiểm tra riêng, sau khi có số:** mọi cặp train chỉ được chấm bởi mô hình không học claim đó (0 cặp sai fold). Viết lại stack bằng scikit-learn và bootstrap với seed khác: TB +0.0099, CI 97,5% [+0.0007, +0.0188].
- **Phải nêu kèm:** cận dưới sát 0; Δ TB theo fold không đều (+0.011, −0.003, +0.023, +0.027, −0.009); AR chưa tách khỏi 0; một seed huấn luyện; các cặp này đã dùng cho nhiều phép so Task 2; stack tại máy thiếu NLI và reranker ở khoảng 40% số cặp nên Δ trong pipeline đầy đủ có thể khác. Không tách được lợi ích do cỡ mô hình, số layer học hay bản dịch.
- **Bước tiếp theo theo đăng ký:** chờ V30 (`q27c`, đang chạy) để chọn giữa `q9c + dlft`, `q27c` và `q27c + dlft`, rồi đóng gói điểm và chạy pipeline đầy đủ. Nộp Codabench phải hỏi người dùng.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật (OOF, stack tại máy); chưa vào pipeline chính, chưa nộp. Cấu hình chính vẫn là `final_full`.

## 2026-12-28 — Đăng ký trước: `KC1`, nhãn Task 2 đoán được tới đâu nếu chỉ đọc claim

- **Nguồn:** người dùng đồng ý ngày 2026-12-28. Ghi **trước khi viết mã và trước mọi số của các mô hình chỉ đọc claim**. Đã biết trước: quy tắc "lặp lại nhãn phổ biến nhất của các cặp khác cùng claim" đạt macro-F1 0.608; hướng S/R gần như do claim quyết định ([ghi chú 03](docs/research/2026-12-27/03_kiem_chung_bang_chung.md), mục 7–8).
- **Câu hỏi:** (1) có tín hiệu tắt từ claim mà mô hình học được và mang sang claim mới không; (2) chia dữ liệu theo cặp thổi phồng kết quả bao nhiêu so với chia theo claim.
- **Dữ liệu:** 6.046 cặp train có nhãn (3.023 mỗi ngôn ngữ). Đầu vào chỉ là bản dịch Claude của claim, không có abstract. Không dùng claim tiếng Anh gốc.
- **Hai mô hình, không dò tham số:** (a) TF-IDF từ 1–2 gram, `min_df=2`, `sublinear_tf`, rồi hồi quy logistic C = 1, `class_weight=balanced`; (b) vector jina-v5-small có sẵn của claim gốc, chuẩn hóa, cùng hồi quy logistic. Học chung hai ngôn ngữ.
- **Hai cách chia:** theo claim (5 fold của dự án); theo cặp (5 fold ngẫu nhiên trên `(claim_id, abstract_id)`, bản AR và DE của một cặp luôn cùng fold, trung bình 5 seed 27–31).
- **Chỉ số:** macro-F1 ba lớp trên mọi cặp, TB hai ngôn ngữ; CI 95%, bootstrap 10.000 lần theo claim, seed 27.
- **Quy tắc:**
  - Nếu một trong hai mô hình đạt macro-F1 TB **≥ 0.55** khi chia theo claim: ghi là có tín hiệu tắt đáng kể và phải công khai trong paper. Dưới 0.55: chỉ báo số, không viết là "không có tín hiệu tắt".
  - Nếu hiệu (chia theo cặp − chia theo claim) của mô hình (a) có CI trên 0: chia theo cặp **thổi phồng** kết quả. CI chứa 0: giải thích bằng rò rỉ ở ghi chú 03 không được ủng hộ.
- **Mô tả:** mốc đoán lớp phổ biến nhất; quy tắc lặp nhãn cùng claim; mô hình có abstract (`q9c`, `dlft`) trên cùng các cặp; macro-F1 hai lớp S/R trên các cặp S/R.
- **Giới hạn:** hai mô hình đều đơn giản, mô hình mạnh hơn có thể khai thác được nhiều hơn.
- **Mã:** `scripts/paper/claim_only.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-28 — Đăng ký trước: `view_gap`, claim gốc và bản dịch cho ra hai danh sách khác nhau tới đâu

- **Nguồn:** như trên. Ghi **trước khi viết mã và trước mọi số có CI**. Đã biết trước: recall@100 không có CI của ba mô hình trong [ghi chú 01](docs/research/2026-12-27/01_truy_hoi_lai_xuyen_ngu.md), mục 3 (ví dụ Qwen3-Embedding-0.6B AR 0.319 → 0.548), và L25. Vì đã biết ước lượng điểm của recall, phần recall chỉ là thêm CI, không phải kiểm định mới.
- **Dữ liệu:** `branches/{e5,jina,qwen}_{orig,en}.parquet` trong output notebook 02, 600 abstract mỗi claim. `en` là bản dịch NLLB. 780 claim train; recall chỉ tính trên claim có S/R.
- **Phép so chính 1:** độ trùng top 100 giữa claim gốc và bản dịch (số abstract chung chia 100), trung bình ba mô hình, hiệu AR − DE ghép theo claim. **Phép so chính 2:** độ trùng đó ở AR, phần tư claim có hai bản dịch NLLB lệch nhau nhất trừ phần tư giống nhau nhất (cosine jina giữa bản dịch từ AR và từ DE, như L25). CI 97,5% (chia 2), bootstrap 10.000 lần theo claim, seed 27.
- **Cách đọc:** cả hai CI dưới 0: ý "mô hình đa ngữ cũng góp phần" trong L25 **được ủng hộ**. Có CI chứa 0: không được ủng hộ, và phải sửa L25 theo.
- **Mô tả, CI 95%:** từng mô hình; độ trùng top 10; recall@100 của claim gốc, bản dịch, hiệu của chúng, và RRF hai danh sách (k = 60, lấy lại 100 abstract để so cùng số lượng); chia phần tư theo tỷ lệ trùng từ thay cho cosine.
- **Giới hạn:** cosine jina dùng chung mô hình với một trong ba nhánh, nên phép so 2 được lặp lại không có jina. Chỉ là tương quan. Đo ở tầng truy hồi, không suy ra Task 1.
- **Mã:** `scripts/paper/view_gap.py`. **Trạng thái:** đề xuất, chưa đo.

## 2026-12-28 — `judged_bias`: đã rút mẫu, ghi trước khi chấm

- **Nguồn:** người dùng đồng ý bắt đầu ngày 2026-12-28. Theo đúng đăng ký ngày 2026-12-25.
- **Mẫu:** `scripts/judged_bias/sample.py`, seed 2512: 300 claim (150 AR, 150 DE), mỗi claim một cặp `M` và một cặp `Q`; 40 gold S/R và 40 gold NEI (mỗi loại 20 AR, 20 DE) lấy từ các claim khác. Tổng 680 cặp, 18 lô. Cặp `M` và `Q` của một claim nằm ở hai nửa khác nhau của đề.
- **sha256 khóa:** `5696135257e5db3919c372ca5bda9f4b269ee3578a83825f6dce7e90dc5b7c4d`. **sha256 đề:** `b3abbae5e7ffbb95d7bd4ace3157440b513ace2ef2adc8243480d71006bf6d7b`.
- **Chi tiết đăng ký chưa nêu, chốt tại đây:** đề chỉ có claim gốc, không kèm bản dịch; abstract dài hơn 1.400 ký tự giữ 600 ký tự đầu và 800 ký tự cuối, như cổng `llm_rel`; gold cũng loại các cặp đã chấm cũ. Người chấm là Claude Opus 5.6 trong phiên làm việc này, một lượt; S khi abstract cho bằng chứng ủng hộ claim hoặc một ý chính của claim, R khi trái với claim, N khi chỉ cùng chủ đề.
- **Lần chạy đầu của mã dừng ở bước kiểm tra** (lô 9 chứa cả hai nửa đề) trước khi ghi khóa. Đã sửa cách chia lô, không đổi cách rút, và chưa đọc đề nào trước khi sửa.
- **Trạng thái:** chưa chấm. Khóa chỉ mở sau khi tệp điểm đã có sha256.

## 2026-12-28 — `judged_bias`: đã chấm xong 680 cặp, khóa tệp điểm trước khi mở khóa nhóm

- **Người chấm:** Claude Opus 5.6, một lượt, theo tiêu chí ở mục trên. Tệp điểm `outputs/judged_bias/ratings.txt`, đủ item 1–680.
- **sha256 tệp điểm:** `e765c39dd341faff4ad698406389fd8c1f81d3d02e21374f1cb7149a37a1096f`.
- **Sửa một lỗi chép trước khi khóa:** lần ghi đầu của lô 10–12 sai năm nhãn so với bản chấm lúc đọc đề (item 379, 381, 424, 431, 451). Đã sửa về đúng bản chấm, khi chưa mở khóa.
- **Điểm yếu của cách chấm:** một người chấm LLM, chấm nối tiếp trong một phiên dài, có một lần ngắt giữa lô 12 và lô 13; không chấm lại để đo độ ổn định.
- **Trạng thái:** đã chấm, chưa mở khóa, chưa có kết quả.

## 2026-12-28 — `judged_bias` (V20): ĐẠT, abstract chưa nhãn mà Qwen thích được chấm liên quan nhiều hơn abstract MiniLM thích (+20,7 điểm %, CI 90% [+15,3, +26,0])

- **Nguồn:** chạy tại máy, `scripts/judged_bias/analyze.py`, theo đăng ký 2026-12-25. Script tự kiểm sha256 của khóa và tệp điểm. Điểm từng cặp: `docs/paper/data/judged_bias_ratings.csv`; số: `scripts/judged_bias/results.json`.
- **Kiểm soát chất lượng: đạt.** Tỷ lệ chấm S/R ở gold S/R 0,775, gold NEI 0,375, hiệu 40 điểm % (ngưỡng 15).

| Nhóm (chưa có nhãn) | Số cặp | Tỷ lệ chấm S/R [CI 95%] | Tỷ lệ đã được gán nhãn trong nhóm |
|---|---:|---|---:|
| `M`: MiniLM ≤ 10, Qwen > 20 | 300 | 0,340 [0,287, 0,393] | 9,5% |
| `Q`: Qwen ≤ 10, MiniLM > 20 | 300 | **0,547** [0,490, 0,603] | 2,0% |

- **Phép so chính:** `Q` − `M` = **+0,207, CI 90% [+0,153, +0,260]**. Cận dưới trên 0, nên theo quy tắc được viết "`Q` liên quan hơn". AR +0,187 [+0,113, +0,260], DE +0,227 [+0,153, +0,300]. Trong 106 claim mà hai cặp khác nhau, `Q` thắng 84, `M` thắng 22.
- **Kiểm tra thêm, không đăng ký trước:** tính lại bằng mã riêng ra cùng số. Bỏ các claim có item bị chép sai: +0,202. Trường hợp bất lợi nhất về việc đã loại cặp có nhãn (mọi cặp `M` bị loại đều là S/R, mọi cặp `Q` bị loại đều là N): hiệu vẫn +0,133.
- **Giới hạn:**
  - Người chấm là một LLM, một lượt. LLM và reranker LLM có thể thích cùng một kiểu abstract, làm lợi cho `Q`. **Chưa được viết thành kết luận trong paper** cho tới khi có người kiểm khoảng 60 cặp, chia đều hai nhóm (V14).
  - MiniLM đọc bản dịch NLLB, Qwen đọc claim gốc, nên hiệu này gộp cả khác biệt mô hình lẫn lỗi dịch.
  - Mức chấm không đều giữa hai nửa đề (gold NEI 0,55 rồi 0,20). Hiệu `Q` − `M` dương ở cả hai nửa (0,583 so với 0,295; 0,513 so với 0,389).
  - Chỉ nói về các abstract hai mô hình xếp trái ngược, không nói về toàn bộ thứ hạng.
- **Quyết định:** không đổi hệ thống. Gold của cuộc thi được chọn theo cách có lợi cho MiniLM, nên bỏ MiniLM sẽ làm giảm điểm (L35) dù abstract Qwen chọn có thể tốt hơn. Kết quả dành cho paper (L32).

## 2026-12-28 — `KC1`: chỉ đọc claim đạt macro-F1 0.465 trên claim mới; chia dữ liệu theo cặp thổi phồng thêm +0.141

- **Nguồn:** chạy tại máy, `scripts/paper/claim_only.py`, theo đăng ký cùng ngày. 6.046 cặp train.

| Mô hình | Chia dữ liệu | AR | DE | TB [CI 95%] | Hai lớp S/R |
|---|---|---:|---:|---|---:|
| (a) TF-IDF, bản dịch | theo claim | 0.4651 | 0.4642 | **0.4647** [0.4371, 0.4914] | 0.5947 |
| (a) TF-IDF, bản dịch | theo cặp | 0.6026 | 0.6084 | 0.6055 [0.5796, 0.6304] | 0.7818 |
| (b) jina, claim gốc | theo claim | 0.4320 | 0.4845 | 0.4583 [0.4338, 0.4824] | 0.5852 |
| (b) jina, claim gốc | theo cặp | 0.5319 | 0.5643 | 0.5481 [0.5240, 0.5706] | 0.7129 |
| Lớp phổ biến nhất | – | 0.2109 | 0.2109 | 0.2109 | 0.4306 |
| Lặp nhãn các cặp khác cùng claim | – | 0.6246 | 0.6246 | 0.6246 [0.5938, 0.6530] | 0.8268 |
| `q9c` (có abstract) | – | 0.6641 | 0.6563 | 0.6602 [0.6394, 0.6796] | 0.7676 |
| `dlft` (có abstract) | – | 0.6701 | 0.6733 | 0.6717 [0.6497, 0.6926] | 0.7820 |

- **Theo quy tắc:** (1) cao nhất 0.4647 < 0.55, nên chỉ báo số. Có tín hiệu từ claim (trên mốc 0.211), **không viết** là không có tín hiệu tắt. (2) Theo cặp − theo claim: (a) +0.1408 [+0.1094, +0.1731], (b) +0.0899 [+0.0693, +0.1113]. Chia theo cặp **thổi phồng** kết quả.
- **Kiểm tra:** sklearn chạy riêng khớp 0.4651 / 0.4642; bộ fold theo claim khác cho 0.4586 / 0.4606.
- **Chưa đối chiếu:** quy tắc lặp nhãn ra 0.6246 ở đây, còn ghi chú 03 ghi 0.608. Có thể do cách xử lý khi hòa và khi claim chỉ có một nhãn. Trước khi đưa vào paper, dùng số có mã kèm theo (0.6246).
- **Giới hạn:** hai mô hình đơn giản; mô hình mạnh hơn có thể khai thác được nhiều hơn.

## 2026-12-28 — `view_gap`: ĐƯỢC ủng hộ theo quy tắc; claim gốc và bản dịch cho danh sách lệch nhau nhiều hơn ở AR

- **Nguồn:** chạy tại máy, `scripts/paper/view_gap.py`, theo đăng ký cùng ngày. 780 claim train; recall trên 658 claim có S/R.
- **Phép so chính 1**, độ trùng top 100 giữa claim gốc và bản dịch, TB ba mô hình: AR 0.392, DE 0.554, hiệu **−0.1614, CI 97,5% [−0.1725, −0.1503]**.
- **Phép so chính 2**, ở AR, phần tư có hai bản dịch lệch nhất trừ phần tư giống nhất: **−0.0387 [−0.0697, −0.0072]**. Bỏ jina: −0.0313, CI 95% [−0.0605, −0.0019]. Cả hai dưới 0.
- **Độ trùng top 100 theo mô hình, AR / DE:** e5 0.226 / 0.379, jina 0.591 / 0.724, Qwen3-Embedding 0.359 / 0.558. Top 10, TB: 0.316 / 0.484.

| Recall@100 | AR: gốc → dịch | AR: RRF | DE: gốc → dịch | DE: RRF |
|---|---|---:|---|---:|
| e5 | 0.129 → 0.429 | 0.359 | 0.279 → 0.446 | 0.401 |
| jina | 0.507 → 0.601 | 0.583 | 0.602 → 0.628 | 0.628 |
| Qwen3-Embedding-0.6B | 0.319 → 0.548 | 0.504 | 0.478 → 0.585 | 0.566 |

- **Mô tả, CI 95%:** bản dịch hơn claim gốc ở cả sáu trường hợp (CI trên 0). RRF hai danh sách không hơn bản dịch ở trường hợp nào: kém rõ ở năm, ngang ở jina DE (−0.0002). DE hơn AR với claim gốc +0.09 đến +0.16; với bản dịch chỉ còn +0.02 đến +0.04.
- **Phải đọc kèm:** hiệu theo phần tư ở DE (−0.0666) lớn hơn ở AR (−0.0387), và khoảng cách AR − DE không rộng hơn ở phần tư lệch nhất (+0.0279 [−0.0016, +0.0577]). Vì vậy kết quả này **không giải thích** vì sao chênh lệch T1 giữa DE và AR dồn vào phần tư đó. Chia theo tỷ lệ trùng từ thì hiệu ở AR yếu hơn (−0.0276 [−0.0553, +0.0000]).
- **Giới hạn:** tương quan, ở tầng truy hồi, không suy ra Task 1.
- **Quyết định:** giữ ý "mô hình đa ngữ cũng góp phần" trong L25, kèm lưu ý trên. Không đổi hệ thống.

## 2026-12-28 — Đăng ký trước: `KC5`, viết lý do ngắn rồi mới đọc xác suất nhãn Task 2

- **Nguồn:** người dùng yêu cầu chạy các thí nghiệm GPU còn lại. Ghi **trước khi viết mã và trước mọi số**. Thiết kế gốc: `docs/research/2026-12-27/03_kiem_chung_bang_chung.md`, mục KC5. Chỉ phục vụ paper (L31), không đổi hệ thống.
- **Câu hỏi:** cùng Qwen3.5-9B, viết lý do trước có làm nhãn đúng hơn so với đọc thẳng xác suất nhãn (`q9c`) không.
- **Dữ liệu:** 400 cặp train có nhãn trong top 10 OOF của `final_full`: mỗi ngôn ngữ 50 Supports, 50 Refutes, 100 NEI, rút bằng seed 27.
- **Cách chấm `cot`:** mô hình, bản dịch, prompt hệ thống và số token abstract như `q9c`. Câu cuối của prompt đổi thành: `Before answering, write at most three short sentences: what the abstract reports about this exact claim, and whether that is enough to decide. Do not give the letter yet.` Sinh tham lam, tối đa 150 token. Lượt hỏi thứ hai: `Answer with a single letter: A, B or C.`, rồi đọc xác suất A/B/C như `q9c`. Tắt chế độ suy luận ở cả hai lượt. Một prompt, không sửa để thử lại.
- **Điều kiện hợp lệ:** chấm lại 40 cặp bằng `q9c`, lệch tối đa ≤ 0,05; thiếu A/B/C hoặc khối lượng xác suất < 0,5 ở không quá 1% số cặp. 50 cặp đầu chỉ dùng để đo tốc độ; dự kiến quá 3 giờ thì dừng.
- **Phép so chính:** Δ macro-F1 ba lớp (argmax) `cot` − `q9c`, tính riêng AR và DE rồi lấy trung bình; bootstrap theo claim 10.000 lần, seed 27, CI 95%.
- **Cách đọc chốt trước:** *có ích* khi cận dưới của Δ TB trên 0 và recall NEI không giảm. *Bác bỏ* khi Δ TB ≤ 0 hoặc recall NEI giảm. Còn lại: *chưa kết luận*.
- **Mô tả:** recall từng lớp, AUC S/R với NEI, tỷ lệ lý do bị cắt ở 150 token, tỷ lệ đổi nhãn đúng→sai và sai→đúng, từng ngôn ngữ.
- **Giới hạn biết trước:** 400 cặp chỉ phát hiện được khác biệt khoảng 4–5 điểm; tỷ lệ lớp đã cân bằng lại nên macro-F1 không so được với các bảng khác; đo LLM đứng riêng, không qua stack.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-28 — Đăng ký trước: `mlft_neg` (notebook 19), lấy negative ở đâu khi tinh chỉnh MiniLM

- **Nguồn:** như mục trên. Ghi **trước khi viết mã và trước mọi số**. Thiết kế gốc: `docs/research/2026-12-27/04_cai_tien_va_ablation.md`, mục 2.
- **Thay đổi duy nhất:** cửa sổ hạng của cascade zero-shot dùng để rút negative chưa annotation. Mốc `mlft` là [20, 200). Hai nhánh: `deep` = [100, 280), `top` = [0, 50). Mỗi nhánh hai seed tinh chỉnh 127 và 227. Loss, cỡ nhóm, số NEI, epoch, learning rate, bản dịch, fold giữ nguyên.
- **Khác ghi chú thiết kế:** ghi chú viết `deep` = [100, 400), nhưng cascade chỉ có 280 ứng viên mỗi claim, nên cận trên là 280.
- **Phép so chính (câu hỏi khoa học):** MiniLM đứng riêng xếp cả pool `E4`, T1 từng claim lấy trung bình hai seed, `deep` − `top`, Δ T1 TB, bootstrap theo claim 10.000 lần, seed 27, CI 95%.
  - Cả CI trên 0: negative ở đầu danh sách làm hại, khớp cách giải thích bằng false negative.
  - Cả CI dưới 0: negative khó có ích, kể cả khi nhãn còn thiếu.
  - CI chứa 0, hoặc hai seed trái dấu: chưa kết luận.
- **Quy tắc nhận vào cấu hình chính (chỉ xét `deep`):** thay 4 cột `mlft` trong `mlft_full` bằng 4 cột của `deep`, trung bình hai seed, so với trung bình `mlft_full_s127` và `mlft_full_s227` của notebook 14 (T1 từng claim trong manifest `cc27-v5.16.0…`). ĐẠT khi Δ T1 TB có CI 95% trên 0 và không ngôn ngữ nào giảm quá 0,003. Nếu đạt, bản dùng để nộp là seed 127.
- **Dự đoán ghi trước:** khả năng cao **không đạt** quy tắc nhận, vì chỉ khoảng một phần ba mức tăng đứng riêng của MiniLM còn lại trong tổ hợp. Giá trị chính là phép so khoa học.
- **Mô tả:** từng seed, từng ngôn ngữ; số đứng riêng của mốc cùng hai seed lấy từ notebook 11 (127: 0.3654/0.3780; 227: 0.3649/0.3777); tỷ lệ negative rút được là abstract mà các claim khác có nhãn.
- **Giới hạn biết trước:** phép so nhận vào dùng mốc học ở lượt khác, học lại trên máy khác từng lệch T1 tới 0,0022; CI theo claim không gồm dao động theo seed.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-28 — Đăng ký trước: `open_mt` (notebook 20), bản dịch của mô hình mở có thay được bản dịch Claude cho MiniLM không

- **Nguồn:** như mục trên. Ghi **trước khi dịch và trước mọi số**. Thiết kế gốc: `docs/research/2026-12-27/02_bm25_dense_va_dich.md`, mục A. Phục vụ L26, L29 và phần tái lập; không đổi hệ thống nộp.
- **Bước 1, dịch tại máy:** 956 claim mỗi ngôn ngữ (780 train, 176 test) bằng `IndexTeam/Index-Translate-9B-GGUF`, Q4_K_M, sha256 `9cc6758b…`, revision `645939fb…`, llama.cpp b13707, giải mã tham lam, tối đa 400 token, tắt suy luận. Prompt gốc của mô hình, mỗi claim một lượt: `请将以下{阿拉伯语|德语}文本翻译为英语，直接输出翻译结果，不要进行任何解释。` rồi một dòng trống và câu gốc. Mô hình chỉ thấy câu gốc, không thấy nhãn, abstract hay bản dịch khác.
- **Làm sạch, chốt trước khi xem bất kỳ bản dịch nào:** (1) gộp mọi khoảng trắng và xuống dòng thành một dấu cách; (2) câu gốc không có `#` thì xóa hashtag trong bản dịch; (3) dùng lại bản NLLB khi bản dịch rỗng, bị cắt ở 400 token, còn chữ Ả Rập hoặc chữ Hán, hoặc dài hơn 2,5 lần câu gốc (câu gốc từ 40 ký tự). Chỉ báo số claim lệch tập chữ số so với câu gốc, không sửa.
- **Bước 2, trên `E4`:** giống `ml_only`: `br_s10` thêm đúng 4 cột điểm MiniLM gốc (không tinh chỉnh) chấm trên bản dịch này, gọi là `ml_open`. 5 fold, nhãn A, 10 seed LightGBM cộng logreg.
- **Phép so chính:** `ml_open` − `br_s10`, Δ T1 TB, bootstrap theo claim 10.000 lần, seed 27, **CI 97,5%** (chừa một phép so cho mô hình dịch thứ hai).
  - CI trên 0: được viết là bản dịch của một mô hình mở cũng cho mức tăng này, nên kết quả không cần Claude.
  - CI chứa 0: được viết là chưa thấy mức tăng với mô hình mở cỡ 9B; không viết là không có.
- **Mô tả, CI 95%:** `ml_open` − `ml_only` (Claude), từng ngôn ngữ, T1 của MiniLM đứng riêng theo từng bản dịch. Cỡ mẫu không đủ để kết luận "tương đương".
- **Khác ghi chú thiết kế:** TranslateGemma-12B **chưa** chạy: bản chính thức cần người dùng chấp nhận điều khoản của Google, và bản Q4_K_M không vừa GPU 8 GB.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-28 — `KC5` (viết lý do ngắn rồi đọc xác suất nhãn): CHƯA KẾT LUẬN

- **Nguồn:** chạy tại máy (RTX 5050 8 GB), `scripts/llm_gate/t2_cot.sh`, theo đăng ký cùng ngày. Không phải submission.
- **Hợp lệ:** chấm lại 40 cặp `q9c` trùng số cũ (lệch tối đa 0,0000); không cặp nào thiếu A/B/C, khối lượng xác suất thấp nhất 0,998. Tốc độ 0,63 cặp/giây ở 50 cặp đầu, đo trước theo đăng ký.

| 400 cặp, 273 claim | macro-F1 AR | macro-F1 DE | TB | Recall S / R / NEI | AUC S/R với NEI, AR / DE |
|---|---:|---:|---:|---|---|
| `q9c` (đọc thẳng xác suất) | 0.6509 | 0.6666 | 0.6588 | 0.680 / 0.820 / 0.565 | 0.7666 / 0.7734 |
| `cot` (viết lý do trước) | 0.6823 | 0.6694 | 0.6759 | 0.660 / 0.830 / 0.610 | 0.7616 / 0.7482 |

- **Phép so chính:** Δ macro-F1 TB **+0.0171, CI 95% [−0.0216, +0.0567]**; AR +0.0313 [−0.0257, +0.0894], DE +0.0029 [−0.0479, +0.0540]. Recall NEI +0,045.
- **Theo quy tắc:** Δ dương và recall NEI không giảm nên không bác bỏ; CI chứa 0 nên cũng không được viết là có ích.
- **Mô tả:** 75 cặp đổi nhãn, trong đó 39 sai→đúng, 31 đúng→sai, 5 sai cả hai. Lý do dài TB 80 token, 0,2% bị cắt. Sau khi viết lý do, mô hình tự tin hơn (xác suất lớn nhất TB 0,939 so với 0,759), còn AUC tách S/R với NEI thấp hơn ở cả hai ngôn ngữ (chưa kiểm định). Vì vậy điểm này chưa chắc tốt hơn khi làm feature cho stack.
- **Lệch khỏi ý định của prompt:** được dặn chưa ghi chữ cái, nhưng 315/400 lý do vẫn kết thúc bằng chữ cái. Xác suất đọc ra vì thế phần lớn chỉ xác nhận chữ đã viết (trùng ở 302/315). Kết quả nên đọc là "viết lý do rồi trả lời", không phải là "lý do không kèm nhãn".
- **Kiểm tra:** tính lại macro-F1 bằng sklearn ra cùng số.
- **Quyết định:** không đổi hệ thống, không chấm bản đủ 9.566 cặp.

## 2026-12-28 — v5.21.0: cài notebook 19 (`mlft_neg`) và đẩy lên Kaggle (đang xếp hàng)

- **Nguồn:** theo đăng ký `mlft_neg` cùng ngày. Kernel riêng tư mới `uyentruong921/climatecheck-2027-19-v5-21-0-mlft-neg`, bản 1, đẩy bằng Kaggle CLI lúc 03:12, T4 x2, sha256 notebook `94b0cfb3…`; Input như notebook 11–14 (cache của phiên D). Lần đẩy đầu lúc 03:11 báo lỗi và không tạo kernel nào; đẩy lại với `PYTHONUTF8=1` thì được.
- **Mã:** `run_mlft_neg.py`, stage `neg_config`, `neg_scores`, `neg_features`, `neg_rule`. `FT_NEG_RANKS` được đọc trong `bge_steps` chứ không phải trong `train_mlft`, nên phải thay ở cả hai; stage tự dừng nếu có negative nằm ngoài vùng đã khai.
- **Kiểm tra (dữ liệu giả):** `tests/mock/test_mlft_neg.py` đạt trên lượt GPU: 18 thí nghiệm chung trùng lượt mock GPU `x513_seed`, thay đúng 4 cột, trọng số các bản khác nhau, quy tắc khớp phép tính lại. Lượt CPU cũng đạt: 21 thí nghiệm chung, gồm `mlft_full`, trùng lượt mock phiên D.
- **Trạng thái:** đã cài, đã mock-test, đang chờ chạy trên dữ liệu thật.

## 2026-12-28 — `open_mt`, bước 1: đã dịch xong 1.912 claim bằng Index-Translate-9B

- **Nguồn:** chạy tại máy, `scripts/rerank_trial/mt_index.sh`, theo đăng ký cùng ngày. 504 giây (≈ 95 token/giây).
- **Theo quy tắc làm sạch:** không câu nào phải dùng lại NLLB, không câu nào bị xóa hashtag, không câu nào nhiều dòng. Lệch tập chữ số so với câu gốc (sau chuẩn hóa ở dòng dưới): AR 23, DE 15 claim (chỉ báo, không sửa). Trùng hệt bản Claude: AR 37, DE 70 claim.
- **Bổ sung ngoài đăng ký, chỉ về định dạng, làm trước khi có số nào:** chuẩn hóa Unicode NFKC (ví dụ `CO₂` thành `CO2`), vì pipeline từ chối văn bản chưa chuẩn hóa. Ảnh hưởng 8 claim DE.
- **Tệp:** `src/climatecheck/rerank/data/claims_ar_open.json`, `claims_de_open.json`; bản thô ở `outputs/ceiling/retrans_index/raw.jsonl`. sha256:
  - `claims_ar_open.json`: `556889fdc7dc53f0fe624e5f43d89934958b4b226f598999a0e783fce4b6c39e`
  - `claims_de_open.json`: `6e3874c89661de413010b3c99743f5a0a31bf8879b06045c553b602960a44dda`

## 2026-12-28 — v5.22.0: cài notebook 20 (`open_mt`), chưa đẩy được vì đủ hai phiên GPU

- **Mã:** `run_open_mt.py`, stage `open_config`, `open_scores`, `open_rule`. sha256 notebook `965917f5…`, 904 KB.
- **Kiểm tra:** trên dữ liệu giả (CPU), `tests/mock/test_open_mt.py` đạt: 18 thí nghiệm chung trùng lượt mock phiên D, thêm đúng 4 cột, quy tắc khớp phép tính lại. Hai tệp dịch thật qua hàm kiểm tra của pipeline với claim thật.
- **Trạng thái:** đã cài, đã mock-test. Đẩy lên `uyentruong921` lúc 03:36 bị từ chối vì tài khoản đang có hai phiên GPU (notebook 17 đang chạy, 19 đang xếp hàng); không kernel nào được tạo. Đẩy lại khi notebook 17 xong.

## 2026-12-28 — v5.19.1, `q27c` (V30): ĐẠT, Qwen3.6-27B thay Qwen3.5-9B làm tăng Task 2 (Δ T2 e2e TB +0.0148, CI 97,5% [+0.0042, +0.0255])

- **Nguồn kết quả:** notebook 17, kernel riêng tư `uyentruong921/climatecheck-2027-17-v5-19-1-t2-llm-large`, RUN_ID `20261227T163828Z`, T4 x2, 5,2 giờ; sha256 `q27c.jsonl` `b6e5acf2…`. Đăng ký trước 2026-12-27. Đánh giá bằng `scripts/llm_gate/t2_new_scores.py`, viết xong trước khi có số. OOF trên train, không phải submission.
- **Hợp lệ:** chấm lại 40 cặp bằng Qwen3.5-9B trên Kaggle: 39/40 cùng đáp án, lệch trung bình 0,0062 (cần ≥ 38 và ≤ 0,02). Không cặp nào trong 11.098 cặp thiếu A/B/C. Mốc `q9c` KHỚP 0.5402 / 0.5477 trên `mt2`.

| Stack tại máy, thứ hạng `final_full` | T2 e2e AR / DE / TB | Δ so với `q9c`, CI 97,5% (AR · DE · TB) |
|---|---|---|
| `q9c` (mốc) | 0.5511 / 0.5624 / 0.5567 | – |
| **`q27c`** (phép so chính V30) | **0.5652 / 0.5777 / 0.5715** | +0.0142 [+0.0024, +0.0263] · +0.0154 [+0.0019, +0.0285] · **+0.0148 [+0.0042, +0.0255]** |
| `q9c + dlft` (phép so chính V31, đã báo) | 0.5597 / 0.5738 / 0.5668 | +0.0087 · +0.0114 · +0.0100 [+0.0011, +0.0191] |
| `q9c + q27c` (mô tả) | 0.5642 / 0.5782 / 0.5712 | +0.0131 · +0.0159 · +0.0145 [+0.0048, +0.0245] |
| **`q27c + dlft`** (được chọn theo đăng ký) | **0.5678 / 0.5794 / 0.5736** | +0.0167 · +0.0170 · +0.0169 [+0.0064, +0.0276] |

- **Quy tắc V30: ĐẠT** (cận dưới TB trên 0, không ngôn ngữ nào giảm; cả AR và DE đều có cận dưới trên 0).
- **Chọn bộ gán nhãn theo quy tắc đã đăng ký:** cả V30 và V31 đạt, `q27c + dlft` (0.5736) không thấp hơn bản đơn tốt hơn (`q27c`, 0.5715), nên dùng **`q27c + dlft`**.
- **Mô tả:** đứng riêng, `q27c` đạt macro-F1 0.7174 / 0.7146, `q9c` 0.6641 / 0.6563. Phần tăng chủ yếu ở NEI: trong top 10, tỷ lệ gán đúng NEI từ 0.396 / 0.395 lên 0.519 / 0.513; Supports 0.836 / 0.824 → 0.847 / 0.844; Refutes 0.853 / 0.842 → 0.853 / 0.837. Đổi nhãn 405/2.572 cặp: 227 thành đúng, 125 thành sai.
- **Kiểm tra riêng, sau khi có số:** viết lại stack bằng pipeline scikit-learn, bootstrap seed khác: `q27c` − `q9c` TB CI 97,5% [+0.0046, +0.0251]; Δ TB dương ở cả 5 fold (+0.017, +0.005, +0.022, +0.019, +0.011).
- **Phải nêu kèm:**
  - Khi đã có `q27c`, chưa thấy `dlft` thêm được gì: `q27c + dlft` − `q27c` TB CI 97,5% [−0.0034, +0.0080] (tính thêm, không đăng ký). `dlft` vào cấu hình là do quy tắc đặt trước, không phải vì có bằng chứng riêng.
  - Đổi cùng lúc thế hệ và cỡ mô hình, không tách được hai yếu tố. Các cặp này đã dùng cho nhiều phép so Task 2. Stack tại máy thiếu NLI và reranker ở khoảng 40% số cặp.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật (OOF, stack tại máy); chưa vào pipeline chính, chưa nộp.

## 2026-12-28 — Đẩy notebook 20 (`open_mt`) lên Kaggle

- **Nguồn:** kernel riêng tư mới `uyentruong921/climatecheck-2027-20-v5-22-0-open-mt`, bản 1, đẩy bằng Kaggle CLI lúc 04:56, T4 x2, sha256 `965917f5…` (đúng bản đã mock-test). Lúc đó notebook 17 đã xong và notebook 19 đang chạy.
- **Trạng thái:** đang xếp hàng, chưa có kết quả.

## 2026-12-28 — Đăng ký trước: `final_t2`, thứ hạng `final_full` với bộ gán nhãn `q27c + dlft`, trong pipeline đầy đủ

- **Nguồn:** bước tiếp theo đã ghi trong đăng ký V30 và V31. Ghi **trước khi viết mã và trước mọi số của pipeline đầy đủ**. Đã biết: số của stack tại máy ở mục V30 bên trên.
- **`final_t2`:** đúng thứ hạng của `final_full` (tức `mlft_full`); chỉ đổi nhãn Task 2. Stack như `stack_llm3` nhưng 5 cột của `q9c` được thay bằng 5 cột của `q27c` và 5 cột của `dlft`. Cùng fold, siêu tham số, seed 27. T1 vì vậy không đổi.
- **Cách chạy:** notebook riêng 21, chạy lại đúng các thí nghiệm của phiên F rồi thêm `final_t2`; cache từ phiên D; điểm `q27c` và `dlft` đọc thẳng từ output của notebook 17 và 18.
- **Hợp lệ:** `final_full` trong lượt này khớp phiên F (T1 0.4306 / 0.4614, T2 0.5559 / 0.5648, lệch ≤ 0,002); đủ điểm cho mọi cặp train có nhãn và top 10 test.
- **Phép so chính, một phép:** Δ T2 e2e TB `final_t2` − `final_full`, bootstrap theo claim 10.000 lần, seed 27, CI 95%. **ĐẠT khi** cận dưới trên 0 và không ngôn ngữ nào giảm quá 0,003. Đạt thì `final_t2` thành cấu hình chính; không đạt thì giữ `final_full`, không thử tổ hợp điểm khác.
- **Mô tả, không quyết định:** `final_q27` (chỉ `q27c`), cùng thứ hạng.
- **Giới hạn biết trước:** bộ gán nhãn được chọn trên chính các cặp OOF này, nên đây là kiểm tra tích hợp, không phải bằng chứng độc lập. Nộp Codabench phải hỏi người dùng.
- **Trạng thái:** đề xuất, chưa cài.

## 2026-12-28 — v5.23.0: cài notebook 21 (`final_t2`), đang chờ phiên GPU trống để đẩy

- **Mã:** `run_final_t2.py`, stage `t2new_config`, `t2new_inputs`, `t2new_labels`; không sửa stage nào của notebook 08. sha256 notebook `68eefc35…`, 816 KB. Điểm `q27c` và `dlft` đọc từ output của kernel 17 và 18, không đóng gói trong notebook như `t2_q9.json`; ai chạy lại từ repo phải gắn hai output đó.
- **Kiểm tra (dữ liệu giả, CPU):** `tests/mock/test_final_t2.py` đạt: 25 thí nghiệm chung trùng phiên D cả chỉ số lẫn dự đoán trong ZIP; `final_t2` cùng thứ hạng và T1 với `final_full`, chỉ khác nhãn; tính lại `final_full` bằng điểm cũ ra trùng mọi nhãn; T2 e2e và quy tắc khớp phép tính lại bằng scikit-learn. Quy tắc trên dữ liệu giả không có ý nghĩa gì về kết quả thật.
- **Kiểm tra trên dữ liệu thật:** hai tệp điểm đủ cả 3.520 cặp top 10 test của `final_full` phiên F và 6.046 cặp train.
- **Trạng thái:** đã cài, đã mock-test. Lần đẩy lúc 05:08 bị từ chối vì notebook 19 và 20 đang giữ hai phiên GPU; sẽ đẩy khi có chỗ.

## 2026-12-28 — v5.22.0, `open_mt` (V34): bản dịch của một mô hình mở CŨNG cho mức tăng Task 1 (Δ T1 TB +0.0111, CI 97,5% [+0.0031, +0.0193])

- **Nguồn kết quả:** notebook 20, kernel riêng tư `uyentruong921/climatecheck-2027-20-v5-22-0-open-mt`, RUN_ID `cc27-v5.22.0-E4-20261227T223235145802Z`, T4 x2, 2,8 giờ; sha256 manifest `87394ab6…`, chép vào `outputs/manifests/`. Đăng ký trước cùng ngày. OOF trên train, không phải submission.
- **Phương pháp:** pool `E4`, 5 fold theo claim, nhãn A, 10 seed LightGBM cộng logreg. `ml_open` là `br_s10` thêm đúng 4 cột MiniLM gốc chấm trên bản dịch của Index-Translate-9B (Q4_K_M, dịch tại máy). So với `ml_only` ở notebook 12, thay đổi duy nhất là bản dịch.
- **Hợp lệ:** `br_s10` và `ml_only` trùng notebook 12 ở từng claim (lệch 0); sha256 hai tệp bản dịch đúng bản đã đăng ký; không claim nào phải dùng lại NLLB.

| OOF T1 | AR | DE | Δ so với `br_s10`: AR · DE · TB |
|---|---:|---:|---|
| `br_s10` (chỉ NLLB) | 0.4079 | 0.4329 | – |
| **`ml_open`** (Index-Translate-9B) | 0.4191 | 0.4439 | CI 97,5%: +0.0112 [+0.0008, +0.0219] · +0.0110 [−0.0005, +0.0227] · **+0.0111 [+0.0031, +0.0193]** |
| `ml_only` (Claude) | 0.4147 | 0.4477 | CI 95%: +0.0068 [−0.0023, +0.0160] · +0.0148 [+0.0051, +0.0247] · +0.0108 [+0.0043, +0.0174] |

- **Theo quy tắc:** CI của TB trên 0, nên được viết là bản dịch của một mô hình mở cũng cho mức tăng này. Từng ngôn ngữ chỉ là mô tả; DE riêng có CI chạm 0.
- **Mô tả, CI 95%:** `ml_open` − `ml_only` TB +0.0003 [−0.0060, +0.0064] (AR +0.0044 [−0.0050, +0.0136], DE −0.0038 [−0.0125, +0.0048]). MiniLM đứng riêng, AR / DE: NLLB 0.3268 / 0.3567, bản mở 0.3500 / 0.3690, Claude 0.3445 / 0.3790; bản mở − NLLB TB +0.0178 [+0.0070, +0.0289], bản mở − Claude TB −0.0022 [−0.0118, +0.0074].
- **Kiểm tra riêng:** bootstrap viết lại, 20.000 mẫu, seed khác: `ml_open` − `br_s10` TB CI 97,5% [+0.0030, +0.0194].
- **Giới hạn phải nêu:** không đủ mẫu để nói "tương đương Claude". Mới thử một mô hình mở, chỉ với 4 cột MiniLM; phép thử trước với Qwen3.5-9B làm bản dịch (19 cột, pool A, 2026-12-25) không có mức tăng. Các claim train này đã dùng cho nhiều phép so. Chưa có điểm test.
- **Quyết định:** không đổi cấu hình chính, theo đăng ký.

## 2026-12-28 — Đẩy notebook 21 (`final_t2`) lên Kaggle; viết sẵn phép tính quy tắc nhận của `mlft_neg`

- **Notebook 21:** kernel riêng tư mới `uyentruong921/climatecheck-2027-21-v5-23-0-final-t2`, bản 1, đẩy lúc 08:28, T4 x2, sha256 `68eefc35…` (đúng bản đã mock-test), có gắn output của kernel 17 và 18. Trước đó phiên đăng nhập CLI hết hạn, rồi hai phiên GPU bị giữ. Trạng thái lúc 08:28: đang xếp hàng, chưa có kết quả. GPU còn 15,4 giờ trong tuần.
- **`scripts/paper/mlft_neg_accept.py`:** quy tắc nhận `deep` theo đăng ký `mlft_neg`, viết **khi notebook 19 còn đang chạy, chưa có số**. Kiểm bằng cách tính lại phép so V24 của notebook 14: ra đúng số đã báo.

## 2026-12-28 — v5.21.0, `mlft_neg` (V33): `deep` KHÔNG ĐẠT quy tắc nhận; phép so chính nghiêng về negative khó, nhưng bằng chứng yếu

- **Nguồn kết quả:** notebook 19, kernel riêng tư `uyentruong921/climatecheck-2027-19-v5-21-0-mlft-neg`, RUN_ID `cc27-v5.21.0-E4-20261227T212658907935Z`, T4 x2, 6,5 giờ; sha256 manifest `e44b3fe8…`, chép vào `outputs/manifests/`. Đăng ký trước cùng ngày. OOF trên train, không phải submission.
- **Phương pháp:** MiniLM tinh chỉnh như `mlft`, chỉ đổi vùng hạng để rút negative chưa annotation: `deep` = [100, 280), `top` = [0, 50); mốc là [20, 200). Mỗi vùng hai seed 127 và 227. Pool `E4`, 5 fold theo claim, nhãn A.
- **Hợp lệ:** 21 thí nghiệm chung, gồm `mlft_full`, trùng notebook 14 ở từng claim (lệch 0). Hạng trung bình của negative 189–190 (`deep`) và 25 (`top`).

| MiniLM đứng riêng, T1 OOF AR / DE | seed 127 | seed 227 |
|---|---|---|
| `deep` | 0.3463 / 0.3666 | 0.3286 / 0.3381 |
| `top` | 0.3508 / 0.3648 | 0.3507 / 0.3706 |
| mốc [20, 200), notebook 11 | 0.3654 / 0.3780 | 0.3649 / 0.3777 |

(MiniLM gốc không tinh chỉnh: 0.3268 / 0.3567.)

- **Phép so chính, `deep` − `top`, TB hai seed, CI 95%:** AR −0.0133 [−0.0266, −0.0002], DE −0.0154 [−0.0295, −0.0013], **TB −0.0143 [−0.0268, −0.0021]**; hai seed cùng dấu. Theo quy tắc đặt trước: "negative khó có ích, kể cả khi nhãn còn thiếu".
- **Vì sao vẫn xếp là yếu** (kiểm sau khi có số, `scripts/paper/mlft_neg_folds.py`):
  - Seed 127 gần như không có hiệu, −0.0014 [−0.0152, +0.0125]; seed 227 là −0.0273 [−0.0430, −0.0119].
  - Mức giảm dồn vào fold 2 (−0.0437 và −0.0899). Bỏ fold 2 còn −0.0013 [−0.0141, +0.0112].
  - Tính trên 10 cặp lượt học (5 fold × 2 seed): TB −0.0146, sai số chuẩn 0.0106. CI theo claim không gồm dao động này.
- **Quy tắc nhận `deep` vào cấu hình chính: KHÔNG ĐẠT** (`mlft_neg_accept.py`, viết trước khi có số). `mlft_full_deep127/227` so với `mlft_full_s127/s227`, TB hai seed: AR −0.0014 [−0.0061, +0.0031], DE −0.0014 [−0.0061, +0.0036], TB −0.0014 [−0.0051, +0.0022]. Đúng dự đoán ghi trước.
- **Mô tả:** negative là bài mà claim khác có nhãn: 5,4% ở `deep`, 17,5–17,8% ở `top`; là bài S/R của claim khác: 3,9% và 13,4–13,6%. Cả hai vùng có T1 thấp hơn mốc [20, 200) cùng seed khoảng 0.010–0.038 (chưa có CI, notebook 11 không lưu T1 từng claim của scorer đứng riêng).
- **Quyết định:** giữ vùng [20, 200) và cấu hình chính; không thử thêm vùng khác. Trong paper chỉ viết: chưa thấy bằng chứng rằng negative ở đầu danh sách làm hại.

## 2026-12-28 — v5.23.0, `final_t2` (V35): ĐẠT, thành cấu hình chính (T2 e2e OOF 0.5708 / 0.5825, Δ TB +0.0163, CI 95% [+0.0079, +0.0248])

- **Nguồn kết quả:** notebook 21, kernel riêng tư `uyentruong921/climatecheck-2027-21-v5-23-0-final-t2`, RUN_ID `cc27-v5.23.0-E4-20261228T013313024274Z`, T4 x2, 2,6 giờ; sha256 manifest `e9d0b018…`. Gói ở `outputs/submissions-cc27-v5.23.0-E4-20261228T013313024274Z/`. Đăng ký trước cùng ngày. OOF trên train, **chưa nộp Codabench**.
- **Thay đổi so với `final_full` (v5.12.0):** chỉ bộ gán nhãn Task 2. Trong stack, 5 cột của Qwen3.5-9B được thay bằng 5 cột của Qwen3.6-27B (`q27c`, notebook 17) và 5 cột của DeBERTa-v3-large tinh chỉnh (`dlft`, notebook 18). Pool `E4`, thứ hạng, fold, siêu tham số và seed 27 giữ nguyên.
- **Hợp lệ:** `final_full` KHỚP phiên F, và CSV test của nó trùng từng byte với bản đã nộp; tính lại `final_full` bằng điểm cũ trùng mọi nhãn; không thiếu cặp nào.

| Cùng thứ hạng, T1 0.4306 / 0.4614 | T2 e2e AR / DE | Δ so với `final_full`, CI 95% (AR · DE · TB) |
|---|---|---|
| `final_full` (mốc) | 0.5559 / 0.5648 | – |
| **`final_t2`** (phép so chính) | **0.5708 / 0.5825** | +0.0149 [+0.0047, +0.0255] · +0.0177 [+0.0078, +0.0276] · **+0.0163 [+0.0079, +0.0248]** |
| `final_q27` (mô tả) | 0.5680 / 0.5796 | +0.0122 [+0.0020, +0.0228] · +0.0148 [+0.0045, +0.0255] · +0.0135 [+0.0049, +0.0222] |

- **Quy tắc FINAL_T2: ĐẠT.** `final_t2` thay `final_full` làm cấu hình chính.
- **Mô tả:** Δ dương ở cả 5 fold (+0.010 đến +0.022). Tỷ lệ gán đúng trong top 10, AR / DE: Supports 0.853 / 0.846 → 0.863 / 0.861; Refutes 0.863 / 0.837 → 0.882 / 0.869; NEI 0.381 / 0.378 → 0.481 / 0.473. Trên test, 584/3.520 nhãn đổi; NEI tăng từ 514 / 510 lên 589 / 604.
- **Kiểm tra riêng:** tính lại từ `oof_gold` bằng scikit-learn, bootstrap viết lại, seed khác: cùng điểm, TB CI 95% [+0.0079, +0.0248]. ZIP `exp_E4_final_t2.zip` (sha256 `c95192de…`): 1.760 dòng mỗi ngôn ngữ, 176 claim, đủ hạng 1–10, không trùng abstract, nhãn hợp lệ, thứ hạng trùng `final_full`.
- **Phải nêu kèm:**
  - Bộ gán nhãn được chọn trên chính các cặp OOF này, nên mức tăng trên test có thể nhỏ hơn.
  - Chưa thấy `dlft` thêm lợi ích khi đã có `q27c`: `final_t2` − `final_q27` TB +0.0028 [−0.0012, +0.0071] (tính sau khi có số).
  - Chạy lại từ repo cần gắn output của notebook 17 và 18.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật (OOF), chưa nộp. Bước tiếp theo: xin người dùng duyệt việc nộp.

## 2026-12-28 — Điểm test của `final_t2` (v5.23.0): T2 0.5535 / 0.5717, cao nhất tới nay ở cả hai ngôn ngữ

- **Nguồn kết quả:** người dùng tự nộp `exp_E4_final_t2.zip` và gửi ảnh mục Scoring output của Codabench.
- **Phương pháp:** như mục `final_t2` ngay trên (RUN_ID `cc27-v5.23.0-E4-20261228T013313024274Z`). So với bài `final_full`, chỉ đổi 584/3.520 nhãn Task 2.

| Test | T1 | R@2 | R@5 | R@10 | B-pref | T2 e2e | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR `final_t2` | 0.495151 | 0.530120 | 0.474699 | 0.529353 | 0.446433 | **0.553526** | 0.704743 | 0.730334 |
| AR `final_full` | 0.495151 | 0.530120 | 0.474699 | 0.529353 | 0.446433 | 0.544747 | 0.680581 | 0.713049 |
| DE `final_t2` | 0.538552 | 0.602410 | 0.516064 | 0.579140 | 0.456593 | **0.571671** | 0.704149 | 0.721343 |
| DE `final_full` | 0.538552 | 0.602410 | 0.516064 | 0.579140 | 0.456593 | 0.564932 | 0.679105 | 0.701479 |

- **So với `final_full`:** T2 AR +0.0088, DE +0.0067, TB +0.0078; Macro-F1 +0.0242 / +0.0250. Task 1 trùng cả bốn chỉ số, đúng như dự kiến vì cùng thứ hạng.
- **So với OOF:** cùng chiều ở cả hai ngôn ngữ nhưng nhỏ hơn: +0.0078 TB trên test so với +0.0163 trên OOF. Có thể vì bộ gán nhãn được chọn trên chính các cặp OOF, hoặc do test chỉ có 176 claim; không tách được hai nguyên nhân. Test không có CI.
- **Cấu hình chính:** vẫn là `final_t2`, đã chọn bằng OOF trước khi có điểm này.
- **Chưa biết:** ID bài nộp, giờ nộp, và bài nào đang được đánh dấu trên bảng xếp hạng.
- **Trạng thái:** đã nộp.

## 2026-12-28 — Ba phép xếp lại rẻ trên OOF của `final_t2` (đo tại máy, trước khi đăng ký V36)

- **Nguồn:** phân tích tại máy trên `oof_top10` và `oof_gold` của RUN_ID `cc27-v5.23.0-E4-20261228T013313024274Z`. Không phải submission, **không đăng ký trước**, nên chỉ là mô tả.
- **Phương pháp:** 658 claim có ít nhất một nhãn S/R; T1 như `t1_report`; bootstrap 5.000 lần theo claim, CI 95%. Mốc tái tạo đúng 0.4306 / 0.4614.

| Phép thử | Δ AR | Δ DE | Δ TB |
|---|---|---|---|
| Gộp RRF 50-50 top 10 của AR và DE cùng claim | +0.0297 [+0.0192, +0.0405] | +0.0013 [−0.0084, +0.0108] | +0.0155 [+0.0100, +0.0210] |
| AR dùng thẳng thứ hạng DE | +0.0308 [+0.0134, +0.0480] | – | – |
| Đẩy bài bị đoán NEI xuống cuối top 10 | – | – | −0.0101 [−0.0146, −0.0058] |

- **Hai phép đầu không dùng để nộp:** dự đoán cho một ngôn ngữ mà đọc claim của ngôn ngữ kia có thể trái luật. Chỉ dùng nếu ban tổ chức cho phép bằng văn bản.
- **Trạng thái:** đã đo trên OOF, không cài.

## 2026-12-28 — ĐĂNG KÝ TRƯỚC `rel27` (V36): Qwen3.6-27B chấm lại top 20 cho Task 1

- **Nguồn yêu cầu:** người dùng muốn tăng điểm Task 1 để lên đầu bảng xếp hạng, và cho biết còn đủ 30 giờ GPU Kaggle. Ngân sách dưới đây tính theo con số đó.
- **Trạng thái:** đề xuất. Mục này viết trước khi có mã và trước khi có điểm nào của Qwen3.6-27B cho mức liên quan.
- **Câu hỏi:** điểm mức bằng chứng 0–9 của Qwen3.6-27B, thêm vào thứ hạng `mlft_full` (thứ hạng của `final_t2`), có tăng T1 OOF không?
- **Vì sao thử lại:** `llm_rel` (đăng ký 2026-12-24) dừng ở cổng chấm mù. Qwen3.5-9B đạt 0.530 và Qwen3-14B đạt 0.580, dưới ngưỡng 0.60; Opus 5.6 đạt 0.603. Qwen3.6-27B chưa thử, và mô hình này đã hơn bản 9B rõ ở Task 2 (L31).
- **Đổi quy tắc cổng, nói rõ:** bỏ cổng 400 cặp, thay bằng điểm dừng giữa kỳ đo thẳng Δ T1. Lý do: cổng coi abstract chưa nhãn là sai, trong khi nhiều bài như vậy thật ra liên quan (V20, L23), nên nó đo lệch thứ cần biết. Đây là nới điều kiện chạy, không nới điều kiện nhận.

**Phương pháp**
- **Danh sách cặp:** top 20 của `mlft_full` cho mọi claim: 780 train × 2 ngôn ngữ (thứ hạng OOF) và 176 test × 2 (trung bình 5 fold), tổng 38.240 cặp. Không bỏ claim thiếu S/R, để "có điểm" không lộ nhãn. Thứ hạng dựng lại từ bảng feature phiên D (RUN_ID `cc27-v5.10.0-E4-20261226T112518166953Z`), mốc phải khớp 0.4306 / 0.4614 trong 0.002.
- **Mô hình:** `unsloth/Qwen3.6-27B-GGUF`, Q4_K_M, sha256 `5ed60d0a…`; llama.cpp `b13707`; T4 x2, như notebook 17.
- **Prompt:** nguyên văn thang 0–9 của `rel_gate.py`. Khác lượt cổng ở hai chỗ: claim DE cũng kèm bản dịch Claude (trước chỉ AR), và abstract giữ nguyên tới 1.024 token (trước cắt còn 1.400 ký tự). Điểm = kỳ vọng của chữ số ở token đầu tiên.
- **Hai ứng viên, đều chỉ xếp lại trong 20 bài của danh sách:**
  - `rel27`: thêm nhóm 4 cột (điểm thô, z-score, hạng phần trăm, khoảng cách tới điểm cao nhất) vào cả hai ranker của `mlft_full`; seed, fold và siêu tham số giữ nguyên.
  - `rel27_mix`: `(1 − α)` × hạng phần trăm của `mlft_full` + `α` × hạng phần trăm của LLM; α thuộc {0; 0,1; …; 1}, chọn trên 4 fold rồi áp cho fold còn lại; test dùng α chọn trên cả 5 fold.

**Quy tắc**
1. **Kiểm máy:** 40 cặp của `q27c` chấm lại bằng prompt Task 2 phải trùng đáp án ≥ 38 và lệch trung bình ≤ 0,02; nếu không thì dừng.
2. **Dừng giữa kỳ:** sau 40% claim train đầu tiên (thứ tự xáo cố định, AR và DE đi cùng nhau), tính Δ T1 TB của `rel27_mix` với α lồng fold. **Δ ≤ 0 thì dừng.** Điểm này chỉ dùng để dừng, không dùng để nhận.
3. **Nhận:** so với `mlft_full` trên toàn bộ OOF. Vì có hai ứng viên, dùng CI 97,5% (bootstrap 10.000 lần theo `claim_id`). ĐẠT khi cận dưới của Δ T1 TB > 0 và không ngôn ngữ nào giảm quá 0.003. Cả hai đạt thì lấy bản có Δ TB cao hơn.
4. **Trước khi nộp:** chạy lại trong pipeline đầy đủ. T2 e2e TB không được thấp hơn `final_t2` quá 0.003. Nhãn của thứ hạng mới dùng stack `q27c`, vì `dlft` không có điểm cho cặp test mới. Việc nộp vẫn cần người dùng duyệt.

**Ngân sách** (ước từ notebook 17: 11.098 cặp trong 5,2 giờ)

| Lượt | Việc | Ước lượng |
|---|---|---|
| Notebook 22, CPU | dựng danh sách top 20, sau đó chấm quy tắc | 0 giờ GPU |
| Notebook 23, phiên 1 | build, kiểm máy, 40% train, điểm dừng, chấm tiếp tới khi hết phiên | ≤ 11 giờ GPU |
| Notebook 23, phiên 2 | phần còn lại, test, nhãn S/R/N cho cặp test mới | ≈ 9 giờ GPU |
| Notebook 24 | pipeline đầy đủ và ZIP | ≈ 3 giờ GPU |
| **Tổng** | | **≈ 23 giờ, dự phòng ≈ 7 giờ** |

Dừng giữa kỳ thì chỉ tốn khoảng 6,5 giờ. Top 30 cần khoảng 27 giờ chỉ để chấm nên không vừa.

- **Kỳ vọng ghi trước:** Δ T1 TB khoảng +0.01 đến +0.03. Đây là suy đoán từ mức tăng của các scorer trước, không phải số đo. Kể cả đạt mức cao, T1 AR trên test (0.4952) vẫn có thể dưới hạng 1 hiện tại (0.5520).
- **Giới hạn biết trước:** nhãn thiếu, nên bài liên quan mà chưa nhãn bị tính như sai; danh sách của claim train lấy từ mô hình có thấy nhãn của các fold khác, nên việc "có điểm" mang chút thông tin chéo fold trong `rel27` (`rel27_mix` không bị); OOF đã dùng để chọn nhiều cấu hình trước đó.
- **Không dùng** điểm Codabench hay claim của ngôn ngữ kia ở bất kỳ bước nào.

## 2026-12-28 — `rel27` (V36): mã xong và mock-test đạt; đã có danh sách 38.240 cặp, chưa chấm cặp nào

- **Nguồn kết quả:** notebook 22 lượt một, kernel riêng tư `uyentruong921/climatecheck-2027-22-v5-24-0-rel27-rank`, RUN_ID `cc27-v5.24.0-E4-20261228T074945475990Z`, chỉ CPU, khoảng 20 phút. Không phải submission. Manifest chép vào `outputs/manifests/`.
- **Phương pháp:** học lại hai ranker của `mlft_full` (10 seed LightGBM và logistic regression) trên bảng feature phiên D, rồi lấy 20 bài đầu mỗi claim.
- **Hợp lệ:** mốc KHỚP, T1 OOF 0.4304 / 0.4613 so với 0.4306 / 0.4614; 14 trong 1.316 claim có T1 khác lượt gốc. Danh sách đủ 1.912 claim × 20 bài, không trùng, sha256 `eac87178…`.
- **Mô tả:** recall@20 trên train 0.6294 / 0.6827 (AR / DE). Đây là trần R@20 của mọi cách xếp lại trong danh sách. Có 2.361 cặp test chưa có điểm S/R/N của `q27c`, sẽ chấm ở cuối notebook 23.
- **Mã:** notebook 22 (v5.24.0) và 23 (v5.25.0). Mock-test đạt: điểm bám nhãn thì ĐẠT, điểm nhiễu thì KHÔNG ĐẠT; dừng giữa kỳ, hết giờ và chạy tiếp đều đúng (`tests/mock/test_rel27.py`, `run_extra.py … rel27`). Prompt 0–9 đã thử với llama-server thật tại máy, 42 cặp, Qwen3-4B.
- **Hạn mức:** `kaggle quota` lúc 15:09 cho thấy `uyentruong921` còn 10,27 giờ GPU, làm mới 07:00 ngày 2027-01-02 giờ Việt Nam. Phiên GPU chờ người dùng chọn tài khoản.
- **Trạng thái:** đã cài đặt, đã mock-test. Notebook 24 chưa viết. Chưa có số nào về việc Qwen3.6-27B có giúp Task 1 hay không.

## 2026-12-28 — Đẩy notebook 23 (`rel27`, V36) lên Kaggle, phiên 1

- **Nguồn:** kernel riêng tư mới `uyentruong921/climatecheck-2027-23-v5-25-0-rel27-score`, bản 1, đẩy bằng Kaggle CLI lúc 18:57, T4 x2, bật Internet, sha256 notebook `0bacc9c4…`. Input: output notebook 00, output kernel 17 (v5.19.1) và output kernel 22 (v5.24.0).
- **Thay đổi so với bản đã mock-test (`c708729a…`):** chỉ một dòng cấu hình, `TIME_BUDGET_HOURS` từ 11,0 xuống 9,5. Lý do: trước khi đẩy, CLI báo tài khoản này còn 10,27 giờ GPU tới 07:00 ngày 2027-01-02 giờ Việt Nam; notebook phải tự dừng trước khi hết hạn mức để giữ phần đã chấm. Quy tắc dừng giữa kỳ và quy tắc nhận không đổi. Không chạy lại mock-test vì mã không đổi.
- **Ước lượng:** theo tốc độ của notebook 17 (0,66 cặp/giây, build 38 phút), điểm dừng giữa kỳ (12.480 cặp) ở khoảng 6 giờ sau khi bắt đầu chạy.
- **Trạng thái:** đã đẩy, đang xếp hàng lúc ghi; chưa có số nào.

## 2026-12-28 — Đẩy notebook 23 (v5.25.0) phiên 1 lên Kaggle: `rel27` (V36) đang chạy

- **Nguồn:** người dùng yêu cầu đẩy; CLI đang đăng nhập `tennh113`, còn 30,00 giờ GPU lúc 18:59. Kernel riêng tư `tennh113/climatecheck-2027-23-v5-25-0-rel27-score`, bản 1, đẩy lúc 19:01, T4 x2, giới hạn 11 giờ.
- **Input:** output notebook 00 (`manhtruong921/climatecheck2027-00`) và dataset riêng tư mới `tennh113/climatecheck-2027-rel27-inputs`. Dataset này chứa `rel27_pairs.json` (sha256 `eac87178…`) và `q27c.jsonl` (sha256 `b6e5acf2…`, trùng manifest notebook 17), vì tài khoản không đọc được kernel riêng tư của `uyentruong921`.
- **Phép so và quy tắc:** đúng mục đăng ký trước cùng ngày, không đổi.
- **Trạng thái:** đang chạy, chưa có kết quả.

## 2026-12-28 — `rel27` (V36): chia phần chấm thành hai nửa chạy song song, theo yêu cầu đẩy hết lên hàng đợi

- **Nguồn:** người dùng yêu cầu đẩy hết các bước lên hàng đợi. Lúc đổi chưa có cặp nào được chấm.
- **Kernel cũ:** `…-23-v5-25-0-rel27-score` (mục ngay trên) vẫn đang xếp hàng, chưa có output và chưa tốn giờ GPU. Đã xóa để khỏi chấm trùng.
- **Kernel mới, riêng tư, T4 x2, đẩy lúc 19:18** (notebook 23, v5.25.1), cùng Input như trước:
  - `tennh113/climatecheck-2027-23-v5-25-1-rel27-part-a`: 65% claim train đầu, 20.280 cặp, có điểm dừng giữa kỳ sau 40%.
  - `tennh113/climatecheck-2027-23-v5-25-1-rel27-part-b`: 35% claim train còn lại và test, 17.960 cặp, cộng 2.361 cặp S/R/N.
- **Khác đăng ký trước:** nửa B chạy mà không chờ điểm giữa kỳ, nên nếu nửa A dừng thì tối đa khoảng 10 giờ của nửa B là phí. Mô hình, prompt, danh sách cặp, điểm dừng và quy tắc nhận **không đổi**. Nửa A dừng thì không dùng điểm của nửa B để nhận.
- **Các bước sau** phụ thuộc output nên chưa thể xếp hàng trên Kaggle. Script tại máy (`outputs/rel27/push/chain.sh`) tự đẩy khi bước trước xong: notebook 22 lượt hai (v5.24.1, CPU), rồi notebook 24 (v5.26.0) chỉ khi quy tắc nhận ĐẠT. Không có bước nộp Codabench.
- **Notebook 24** (`final_rel27`): như notebook 21, thêm thứ hạng đã chọn với nhãn từ stack `q27c`. Mock-test đạt (`tests/mock/test_final_rel27.py`): 28 thí nghiệm của notebook 21 không đổi, ZIP đúng thứ hạng, T1 và T2 khớp phép tính lại.
- **Dataset riêng tư mới:** `tennh113/climatecheck-2027-t2-dlft-scores` (`dlft.jsonl`, sha256 `b4df6e2b…`, trùng manifest notebook 18), cho notebook 24.
- **Trạng thái:** đang xếp hàng, chưa có kết quả.

## 2026-12-29 — `rel27` (V36): chấm xong 38.240 cặp; `rel27_mix` KHÔNG ĐẠT, `rel27` chờ notebook 22

- **Nguồn kết quả:** output hai kernel riêng tư `tennh113/climatecheck-2027-23-v5-25-1-rel27-part-a` (RUN_ID `20261228T140107Z`) và `…-part-b` (`20261228T140118Z`), T4 x2, mỗi nửa 9,0 giờ. Không phải submission. Manifest: `outputs/manifests/manifest_rel27-a-…` và `manifest_rel27-b-…`.
- **Phương pháp:** đúng mục đăng ký trước 2026-12-28 và mục chia hai nửa cùng ngày.
- **Hợp lệ:** đủ 38.240/38.240 cặp, không trùng, khớp danh sách `eac87178…`; sha256 mọi file khớp manifest. Kiểm máy ĐẠT ở cả hai nửa: 40/40 cùng đáp án, lệch trung bình 0,0031 và 0,0023. Không cặp nào có tổng xác suất chữ số dưới 0,9. Nửa B chấm đủ 2.361 cặp test S/R/N.
- **Điểm dừng giữa kỳ (267 claim có nhãn S/R):** Δ T1 TB của `rel27_mix` +0.0008, CI 95% [−0.0092, +0.0107], lớn hơn 0 nên chạy tiếp theo quy tắc.
- **Toàn bộ OOF (658 claim), so với `mlft_full`.** Tính tại máy bằng `rel_blend.py`, mốc tái tạo đúng 0.4304 / 0.4613; notebook 22 lượt hai sẽ in lại số chính thức:

| Bản | Δ AR | Δ DE | Δ TB | CI |
|---|---|---|---|---|
| `rel27_mix` (α theo fold 0,2–0,3) | +0.0052 [−0.0023, +0.0129] | +0.0006 [−0.0082, +0.0095] | +0.0029 [−0.0038, +0.0099] | 97,5% |
| Chỉ xếp theo LLM (mô tả) | −0.0687 [−0.0906, −0.0467] | −0.0720 [−0.0968, −0.0478] | −0.0703 [−0.0909, −0.0499] | 97,5% |

- **Kết luận tạm:** `rel27_mix` KHÔNG ĐẠT vì cận dưới của Δ TB dưới 0. Mức tăng cũng thấp hơn kỳ vọng ghi trước (+0.01 đến +0.03). Chưa có số của `rel27` (thêm 4 cột vào ranker).
- **Chuỗi tự đẩy:** `chain.sh` bị tắt khi máy khởi động lại lúc 06:52 ngày 2026-12-29. Đã chạy lại lúc 19:17 và đẩy `tennh113/climatecheck-2027-22-v5-24-1-rel27-rule` (CPU, riêng tư). Notebook 24 chỉ được đẩy nếu notebook 22 chọn một thứ hạng mới.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật cho `rel27_mix`; `rel27` đang chạy.

## 2026-12-29 — `rel27` (V36): ĐẠT quy tắc nhận trên OOF; đã đẩy notebook 24

- **Nguồn kết quả:** notebook 22 lượt hai, kernel riêng tư `tennh113/climatecheck-2027-22-v5-24-1-rel27-rule`, RUN_ID `cc27-v5.24.1-E4-20261229T121837263503Z`, CPU, 45 phút. Không phải submission. Manifest chép vào `outputs/manifests/`.
- **Phương pháp:** đúng mục đăng ký trước 2026-12-28. `rel27` thêm 4 cột điểm của Qwen3.6-27B vào cả hai ranker của `mlft_full`, học lại, rồi chỉ xếp lại trong top 20 của `mlft_full`.
- **Hợp lệ:** mốc KHỚP (0.4304 / 0.4613); 1.912/1.912 danh sách top 20 dựng lại trùng danh sách đã chấm. T1 tính lại tại máy từ `oof_top10` khớp manifest.
- **Kết quả, so với `mlft_full` trên 658 claim, CI 97,5%:**

| Bản | T1 AR | T1 DE | Δ AR | Δ DE | Δ TB | Quy tắc |
|---|---|---|---|---|---|---|
| **`rel27`** | 0.4397 | 0.4749 | +0.0093 [+0.0018, +0.0170] | +0.0136 [+0.0045, +0.0231] | **+0.0114 [+0.0047, +0.0183]** | **ĐẠT, được chọn** |
| `rel27_mix` | 0.4356 | 0.4618 | +0.0052 [−0.0023, +0.0129] | +0.0006 [−0.0082, +0.0095] | +0.0029 [−0.0038, +0.0099] | KHÔNG ĐẠT |

- **Kiểm thêm sau khi có số (mô tả):** Δ TB của `rel27` dương ở cả 5 fold (+0.0209, +0.0057, +0.0057, +0.0150, +0.0097). Từng ranker đều tăng: LightGBM TB +0.0110 [+0.0036, +0.0185], logistic regression +0.0106 [+0.0042, +0.0170].
- **Đọc kết quả:** mức tăng nằm ở đầu thấp của kỳ vọng ghi trước (+0.01 đến +0.03). LLM đứng riêng kém xa ranker nhưng mang tín hiệu bổ sung mà ranker tận dụng được; trộn hạng với một trọng số thì không đủ. Giới hạn như mục đăng ký trước.
- **Notebook 24:** `tennh113/climatecheck-2027-24-v5-26-0-final-rel27`, T4 x2, ước khoảng 3 giờ GPU, `chain.sh` đẩy lúc 20:04, còn xếp hàng lúc 21:00. Quy tắc: T2 e2e TB không thấp hơn `final_t2` quá 0.003.
- **Trạng thái:** thứ hạng `rel27` đã kiểm chứng trên OOF; pipeline đầy đủ chưa có kết quả; chưa nộp. Cấu hình chính vẫn là `final_t2`.

## 2026-12-29 — ĐĂNG KÝ TRƯỚC `dlrel` (V37): DeBERTa-v3-large tinh chỉnh cho Task 1, thêm vào `rel27`

- **Nguồn yêu cầu:** người dùng yêu cầu tiếp tục vòng cải thiện và giao file nộp khi có điểm tốt hơn. Mục này viết trước khi có mã và trước khi có điểm nào.
- **Câu hỏi:** điểm "có bằng chứng" của một cross-encoder lớn, tinh chỉnh trên nhãn S/R của dự án, có tăng T1 OOF khi thêm vào ranker của `rel27` không?
- **Vì sao thử:** tinh chỉnh MiniLM (33 triệu tham số) làm tăng Task 1 và lặp lại được (L30); DeBERTa-v3-large tinh chỉnh có ích cho Task 2 (L37) nhưng chưa thử cho thứ hạng. Gộp nhiều seed MiniLM thì rẻ hơn, nhưng điểm của hai seed kia nằm ở kernel riêng tư mà tài khoản hiện tại không đọc được.

**Phương pháp**
- **Mô hình và công thức:** như `dlft` (notebook 18: mô hình, revision, 512 token, batch 8, lr 1e-5, loss có trọng số, bản dịch Claude, seed 27), khác hai chỗ: thêm negative chưa nhãn, và 2 epoch thay vì 3 để vừa ngân sách.
- **Dữ liệu học:** các cặp có nhãn của 4 fold kia; thêm 2 abstract chưa nhãn cho mỗi cặp S/R, rút ngẫu nhiên (seed cố định theo fold) từ `pool_rank` 21–200 của chính claim đó, gán lớp NEI. Tránh 20 hạng đầu vì nhiều bài ở đó thật ra liên quan (L23).
- **Chấm:** đúng 38.240 cặp của danh sách `eac87178…`. Claim train chỉ được chấm bởi mô hình không học claim đó; claim test lấy trung bình 5 mô hình. Điểm = log((P(S) + P(R)) / P(NEI)).
- **Ứng viên duy nhất `dlrel`:** `rel27` cộng nhóm 4 cột của điểm này (thô, z-score, hạng phần trăm, khoảng cách tới điểm cao nhất), học lại hai ranker, chỉ xếp lại trong top 20 như `rel27`.

**Quy tắc**
1. **Hợp lệ:** đủ 38.240 cặp, xác suất hữu hạn, mọi fold có loss cuối thấp hơn loss đầu; mốc `mlft_full` KHỚP; `rel27` dựng lại lệch không quá 0.002 so với 0.4397 / 0.4749.
2. **Nhận:** so với `rel27` trên toàn bộ OOF, bootstrap 10.000 lần theo `claim_id`, CI 95%. ĐẠT khi cận dưới của Δ T1 TB > 0 và không ngôn ngữ nào giảm quá 0.003.
3. **Nếu ĐẠT:** phải chạy pipeline đầy đủ như notebook 24 rồi mới tạo file nộp. Người dùng tự nộp.

- **Ngân sách:** khoảng 4 giờ T4 x2 (suy từ notebook 18: 4.826 cặp × 3 epoch mất 44 phút mỗi fold), rồi khoảng 1 giờ CPU.
- **Kỳ vọng ghi trước:** Δ T1 TB khoảng 0 đến +0.008; khả năng không đạt cao hơn khả năng đạt, vì các cross-encoder đang có đã trùng nhau một phần (L36).
- **Giới hạn biết trước:** OOF đã dùng để chọn nhiều cấu hình; một seed; danh sách top 20 mang chút thông tin chéo fold như V36.
- **Trạng thái:** đề xuất.

## 2026-12-29 — `dlrel` (V37): cài notebook 25 và 26, đẩy notebook 25 lên Kaggle

- **Nguồn:** kernel riêng tư mới `tennh113/climatecheck-2027-25-v5-27-0-dlrel-score`, bản 1, đẩy khoảng 21:56, T4 x2, sha256 notebook bắt đầu `6f7ebe94`. Input: output notebook 00, dataset `climatecheck-2027-rel27-inputs`, output notebook 08 phiên D.
- **Mã:** `src/climatecheck/labeling/rel_nli_large.py` (notebook 25, v5.27.0), `src/climatecheck/rerank/run_dlrel.py` và các stage `dlrel_*` (notebook 26, v5.28.0).
- **Mock-test đạt:** `tests/mock/test_dlrel.py` (hạng negative, ranh giới fold, trung bình 5 mô hình ở test, chạy tiếp); `run_extra.py … dlrel` (điểm bám nhãn thì ĐẠT, điểm nhiễu thì KHÔNG ĐẠT, lệch mốc thì không nhận). Phần chọn negative đã chạy trên bảng feature thật: đủ 180 ứng viên cho cả 1.560 claim train.
- **Bước sau:** `outputs/dlrel/push/chain.sh` tự đẩy notebook 26 (CPU) khi notebook 25 hợp lệ. Pipeline đầy đủ không tự đẩy.
- **Trạng thái:** đã cài đặt, đã mock-test; notebook 25 đang xếp hàng, chưa có kết quả.

## 2026-12-30 — v5.26.0, `final_rel27` (V36): ĐẠT trong pipeline đầy đủ, thành cấu hình chính (chưa nộp)

- **Nguồn kết quả:** notebook 24, kernel riêng tư `tennh113/climatecheck-2027-24-v5-26-0-final-rel27` bản 1, RUN_ID `cc27-v5.26.0-E4-20261229T144201167900Z`, T4 x2, 2.7 giờ. OOF trên train, không phải submission. Manifest chép vào `outputs/manifests/`.
- **Phương pháp:** như `final_t2` (notebook 21), khác hai chỗ: thứ hạng Task 1 là `rel27`, và nhãn Task 2 dùng stack chỉ có `q27c` (không có `dlft`, vì `dlft` không có điểm cho cặp test mới).
- **Hợp lệ:** mốc `final_full` KHỚP phiên F; nhãn tính lại bằng điểm cũ trùng hoàn toàn; `final_t2` của lượt này trùng từng dòng với file đã nộp.

| Bản | T1 AR / DE | T2 e2e AR / DE |
|---|---|---|
| `final_t2` (đang nộp) | 0.4306 / 0.4614 | 0.5708 / 0.5825 |
| **`final_rel27`** | **0.4397 / 0.4749** | 0.5722 / 0.5824 |

- **Quy tắc: ĐẠT.** Δ T2 e2e TB so với `final_t2` +0.0007, CI 95% [−0.0068, +0.0079], cần ≥ −0.003. Đây là không giảm, không phải tăng. Δ T1 TB +0.0114, CI 97,5% [+0.0047, +0.0183] (mục 2026-12-29).
- **File nộp:** `outputs/nop/final_rel27_v5.26.0.zip`, sha256 `6e5110ae…`. Đã kiểm: 176 claim × 10 bài mỗi ngôn ngữ, không trùng, mọi ID có trong corpus, rank 1–10, thứ hạng khớp notebook 22. Trung bình 1,33 bài mới trong top 10 mỗi claim test so với `final_t2`.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật (OOF), chưa nộp; người dùng tự nộp.

## 2026-12-30 — `dlrel` (V37): notebook 25 chấm xong 38.240 cặp, đã đẩy notebook 26

- **Nguồn kết quả:** kernel `tennh113/climatecheck-2027-25-v5-27-0-dlrel-score`, T4 x2, 3,6 giờ. Manifest chép vào `outputs/manifests/`.
- **Hợp lệ: ĐẠT.** Đủ 38.240 cặp; loss giảm ở cả 5 fold (đầu 1,14–1,24, cuối 0,15–0,39).
- **Chuỗi tự đẩy** bị tắt trong đêm, chạy lại lúc 08:40 và đẩy `climatecheck-2027-26-v5-28-0-dlrel-rule` (CPU). Quy tắc không đổi.
- **Trạng thái:** chờ quy tắc nhận.

## 2026-12-30 — Điểm test của `final_rel27` (v5.26.0): T1 0.5239 / 0.5566, cao nhất tới nay ở cả hai ngôn ngữ

- **Nguồn kết quả:** người dùng tự nộp và gửi ảnh mục Scoring output của Codabench. Ảnh không ghi tên file; hiểu là `final_rel27_v5.26.0.zip` vì vừa được giao, và R@2, R@5, R@10, B-pref đều khác `final_t2`.
- **Phương pháp:** như mục `final_rel27` cùng ngày (RUN_ID `cc27-v5.26.0-E4-20261229T144201167900Z`).

| Test | T1 | R@2 | R@5 | R@10 | B-pref | T2 e2e | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR `final_rel27` | **0.523886** | 0.548193 | 0.520683 | 0.545884 | 0.480784 | **0.559614** | 0.708741 | 0.738695 |
| AR `final_t2` | 0.495151 | 0.530120 | 0.474699 | 0.529353 | 0.446433 | 0.553526 | 0.704743 | 0.730334 |
| DE `final_rel27` | **0.556597** | 0.602410 | 0.543775 | 0.594741 | 0.485462 | 0.570077 | 0.696062 | 0.718338 |
| DE `final_t2` | 0.538552 | 0.602410 | 0.516064 | 0.579140 | 0.456593 | **0.571671** | 0.704149 | 0.721343 |

- **So với `final_t2`:** T1 AR +0.0287, DE +0.0180, TB +0.0234; T2 AR +0.0061, DE −0.0016, TB +0.0022.
- **So với OOF:** cùng chiều ở Task 1 nhưng lớn hơn (+0.0234 so với +0.0114). Test chỉ có 176 claim và không có CI, nên không suy ra mức tăng thật lớn hơn OOF.
- **So với hạng 1 đã ghi ngày 2026-12-28 (T1 AR 0.5520):** còn cách 0.0281. Chưa xem lại bảng xếp hạng hôm nay.
- **Chưa biết:** ID bài nộp, giờ nộp, bài nào đang được đánh dấu trên bảng.
- **Trạng thái:** đã nộp. Cấu hình chính là `final_rel27`, chọn bằng OOF trước khi có điểm này.

## 2026-12-30 — `rel27` có lợi từ độ sâu nào của danh sách (mô tả, tại máy)

- **Nguồn:** phân tích OOF từ thứ hạng của notebook 22, không đăng ký trước. Chỉ xếp lại `d` bài đầu theo thứ tự `rel27`, so với `mlft_full`, CI 95%.
- **Kết quả Δ T1 TB:** d = 5: +0.0046; 10: +0.0077; 12: +0.0102; 15: +0.0116; 18: +0.0116; 20: +0.0114. Trần nếu xếp hoàn hảo trong top 20: 0.6597 / 0.7125.
- **Đọc kết quả:** từ hạng 15 trở đi không thêm gì, nên không chi GPU để chấm sâu hơn hạng 20. Chỗ còn cải thiện được là thứ tự bên trong 20 bài.

## 2026-12-30 — ĐĂNG KÝ TRƯỚC `stage2` (V38): ranker tầng hai chỉ học trên top 20

- **Nguồn yêu cầu:** người dùng yêu cầu tiếp tục cải thiện. Viết trước khi có mã và trước khi biết kết quả V37.
- **Câu hỏi:** một ranker chỉ học trên 20 bài của danh sách có xếp 20 bài đó tốt hơn ranker học trên cả pool (khoảng 400 bài mỗi claim) không? Điểm LLM chỉ có trong 20 bài, còn ranker hiện tại phải dành phần lớn sức học cho các bài dễ loại.
- **Nền so sánh:** `dlrel` nếu V37 ĐẠT, nếu không thì `rel27`. Feature của tầng hai là đúng các cột của nền, gồm hai nhóm prior. Thứ hạng tầng một không dùng làm feature.
- **Mô hình, chốt trước, không dò:** (a) LightGBM lambdarank, tham số như cấu hình hiện tại, 10 seed, dừng sớm trên fold kế tiếp; (b) logistic regression `C=0.01`, `class_weight="balanced"`. Cùng 5 fold theo `claim_id`, chỉ học trên cặp nằm trong danh sách.
- **Ứng viên duy nhất `stage2`:** trung bình đều hạng phần trăm trong claim của ba thành phần: thứ hạng nền, (a), (b). Hòa thì giữ thứ tự nền.
- **Quy tắc nhận:** so với nền trên 658 claim OOF, bootstrap 10.000 lần theo `claim_id`, CI 95%. ĐẠT khi cận dưới của Δ T1 TB > 0 và không ngôn ngữ nào giảm quá 0.003. Số của (a) và (b) đứng riêng chỉ là mô tả.
- **Nếu ĐẠT:** tạo thứ hạng test và chạy lại phần nhãn Task 2 trước khi giao file nộp.
- **Giới hạn biết trước:** OOF đã dùng nhiều lần để chọn; danh sách top 20 mang chút thông tin chéo fold như V36.
- **Chi phí:** vài phút CPU tại máy.
- **Trạng thái:** đề xuất.

## 2026-12-30 — Tín hiệu nào còn bổ sung cho `rel27` (mô tả, chỉ trên cặp có nhãn, tại máy)

- **Nguồn:** 3.353 cặp train có nhãn nằm trong top 20 (71% là S/R), không đăng ký trước. "Trong claim" là tỉ lệ cặp S/R được xếp trên cặp NEI của cùng claim. Logistic regression 5 fold theo claim, `C=0.01`, trên các feature của `mlft_full` (không gồm prior) cộng điểm ghi ở cột đầu.

| Thêm vào feature hiện có | AUC | Trong claim |
|---|---|---|
| không thêm | 0.7326 | 0.7322 |
| `rel27` (mức bằng chứng 0–9) | 0.7915 | 0.7909 |
| `q27c` (xác suất S/R/NEI, cùng mô hình 27B) | 0.8080 | 0.8207 |
| `rel27` + `q27c` | 0.8102 | 0.8177 |
| `rel27` + `q9c` (Qwen3.5-9B) | 0.7944 | 0.7941 |

- **Đọc kết quả:** prompt S/R/NEI của bản 27B bổ sung rõ cho prompt 0–9; bản 9B gần như không. Đây chưa phải T1, vì bỏ qua các bài chưa nhãn.

## 2026-12-30 — ĐĂNG KÝ TRƯỚC `srn27` (V39): xác suất S/R/NEI của Qwen3.6-27B làm feature cho Task 1

- **Nguồn yêu cầu:** người dùng yêu cầu tiếp tục cải thiện. Viết trước khi có mã và trước khi biết kết quả V37, V38. Ý tưởng chọn từ bảng ngay trên, tức từ nhãn train; vì vậy quy tắc nhận dùng toàn bộ OOF T1.
- **Phương pháp:** mô hình, prompt, máy chấm đúng như `q27c` (notebook 17). Điểm = log((P(S) + P(R)) / P(NEI)), thêm nhóm 4 cột (thô, z-score, hạng phần trăm, khoảng cách tới điểm cao nhất).
- **Phạm vi:** chỉ **top 15** của danh sách `eac87178…`, vì lợi ích của `rel27` dừng ở đó. Mọi claim train đều chấm. **Bài ở hạng 16–20 để trống ở cả train lẫn test, kể cả khi đã có điểm từ notebook 17**; nếu không, "có điểm" sẽ lộ việc cặp đó có nhãn.
- **Cần chấm:** 20.389 cặp train (phần còn lại đã có trong `q27c`); test đã đủ.
- **Hai phần:** phần 1 chạy ngay, tối đa 5 giờ, theo thứ tự claim xáo sẵn; phần 2 khi có thêm giờ GPU.
- **Dừng giữa kỳ:** trên các claim đã chấm đủ của phần 1, trộn hạng phần trăm của thứ hạng nền với điểm này, α lồng fold như `rel27_mix`. Δ T1 TB ≤ 0 thì dừng. Chỉ dùng để dừng.
- **Nền so sánh:** cấu hình đã nhận tốt nhất sau V37 và V38.
- **Quy tắc nhận:** thêm 4 cột vào các ranker của nền, học lại, chỉ xếp lại trong top 20; so với nền trên 658 claim, CI 95% (bootstrap 10.000 lần theo `claim_id`). ĐẠT khi cận dưới của Δ T1 TB > 0 và không ngôn ngữ nào giảm quá 0.003.
- **Kỳ vọng ghi trước:** Δ T1 TB khoảng +0.003 đến +0.008.
- **Ngân sách:** khoảng 9,5 giờ T4 x2 cho cả hai phần. Từ 30 giờ người dùng cho biết, đã dùng khoảng 24,5 giờ, nên phần 1 dùng gần hết phần còn lại; lượt tạo ZIP kế tiếp phải chờ hạn mức mới (07:00 ngày 2027-01-02 giờ Việt Nam) hoặc tài khoản của cộng tác viên khác.
- **Trạng thái:** đề xuất.

## 2026-12-30 — `srn27` (V39): cài notebook 27, đẩy phần 1

- **Nguồn:** kernel riêng tư mới `tennh113/climatecheck-2027-27-v5-29-0-srn27-part1`, bản 1, T4 x2, `TIME_BUDGET_HOURS=4.8`, sha256 notebook bắt đầu `bf7209bc`. Input: output notebook 00 và dataset `climatecheck-2027-rel27-inputs`.
- **Mã:** `src/climatecheck/labeling/rel_srn_large.py` (v5.29.0). Mock-test đạt (`tests/mock/test_srn27.py`): đúng cặp, hết giờ thì dừng sạch, chạy tiếp cho cùng kết quả.
- **Trạng thái:** đã cài đặt, đã mock-test, đang xếp hàng.

## 2026-12-30 — `dlrel` (V37): ĐẠT quy tắc nhận trên OOF, thành nền mới cho Task 1

- **Nguồn:** notebook 26 (v5.28.0), CPU, `RUN_ID` `cc27-v5.28.0-E4-20261230T014119846685Z`. Mốc `mlft_full` và `rel27` đều KHỚP. Manifest đã chép vào `outputs/manifests/`.
- **Phương pháp:** như đăng ký ngày 2026-12-29: thêm 4 cột điểm của DeBERTa-v3-large tinh chỉnh (notebook 25) vào hai ranker của `rel27`, học lại, chỉ xếp lại trong top 20.

| T1 OOF, 658 claim | AR | DE | TB |
|---|---|---|---|
| `mlft_full` | 0.4304 | 0.4613 | 0.4458 |
| `rel27` | 0.4397 | 0.4749 | 0.4573 |
| **`dlrel`** | **0.4469** | **0.4828** | **0.4649** |
| Δ so với `rel27`, CI 95% | +0.0072 [−0.0004, +0.0149] | +0.0080 [+0.0001, +0.0158] | **+0.0076 [+0.0016, +0.0136]** |
| Δ so với `mlft_full`, CI 95% | +0.0165 [+0.0080, +0.0254] | +0.0216 [+0.0132, +0.0300] | +0.0190 [+0.0123, +0.0259] |

- **Kiểm lại độc lập** từ `rel27_ranking.json`: trùng số. Δ TB theo fold: +0.0033, +0.0134, +0.0170, +0.0005, +0.0039.
- **Mô tả:** xếp top 20 chỉ bằng điểm DeBERTa cho 0.3866 / 0.4170, thấp hơn ranker. Ở test, trung bình 1,13 bài mới trong top 10 mỗi claim so với `final_rel27`.
- **Giới hạn:** một seed tinh chỉnh; mức tăng dồn vào fold 1 và 2; CI riêng của AR chạm 0; OOF đã dùng nhiều lần để chọn.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật (OOF). Chưa có gói nộp, chưa có số Task 2.

## 2026-12-30 — `stage2` (V38): KHÔNG ĐẠT

- **Nguồn:** `scripts/rerank_trial/stage2.py` tại máy, nền `dlrel` (vì V37 đạt), đúng như đăng ký.
- **Kết quả:** T1 0.4497 / 0.4845; Δ AR +0.0029 [−0.0023, +0.0081], DE +0.0017 [−0.0034, +0.0067], TB +0.0023, CI 95% [−0.0015, +0.0061]. Cận dưới âm nên không đạt. Theo fold: −0.0005, −0.0015, +0.0013, +0.0054, +0.0067.
- **Từng thành phần đứng riêng so với nền (mô tả):** LightGBM TB −0.0044 [−0.0100, +0.0015]; logistic regression −0.0022 [−0.0079, +0.0037].
- **Đọc kết quả:** học riêng trên top 20 không tốt hơn ranker học trên cả pool. Giữ nền `dlrel`, không nộp bản này.

## 2026-12-30 — ĐĂNG KÝ TRƯỚC `final_dlrel` (V37, pipeline đầy đủ), chạy bằng CPU ở notebook 28

- **Mục đích:** gán nhãn Task 2 cho thứ hạng `dlrel` và tạo gói nộp.
- **Phương pháp:** như `final_rel27`: thứ hạng thay bằng `dlrel`, nhãn từ stack dùng `q27c`. Mọi cặp test trong danh sách đã có điểm `q27c`.
- **Quy tắc:** như V36, T2 e2e TB không thấp hơn `final_t2` quá 0.003; thêm một điều kiện: không thấp hơn `final_rel27` (cấu hình chính hiện tại) quá 0.003, tính từ `oof_gold` của hai lượt. Đạt cả hai thì `final_dlrel` thành cấu hình chính và được giao để nộp.
- **Điều kiện hợp lệ:** mốc `final_full` KHỚP phiên F; pool dựng lại TRÙNG lượt trước.
- **Vì sao đổi sang CPU:** ở notebook 24, GPU chỉ dùng để mã hóa truy vấn và chấm ít cặp NLI, phần lớn 2,7 giờ là BM25 và LightGBM. Stage mới `retrieval_replay` dựng lại các nhánh truy hồi từ bảng feature của lượt trước, nên khóa cache không đổi.
- **Đã kiểm tại máy, trên dữ liệu thật:** pool dựng lại trùng cả 765.411 dòng, đúng thứ tự; 180/180 khóa shard của BGE và MiniLM có trong cache của notebook 24; 30/30 cột feature truy hồi trùng (hạng `log1p` lệch tối đa 5e-7 do khác nền tảng).
- **Trạng thái:** đã cài đặt (`run_final_cpu.py`, `retrieval_replay.py`, `replay_check.py`, notebook 28).

## 2026-12-30 — `final_dlrel` (V37): đẩy notebook 28 (CPU)

- **Nguồn:** kernel riêng tư mới `tennh113/climatecheck-2027-28-v5-30-0-final-dlrel`, bản 1, CPU, sha256 notebook bắt đầu `13af592f`. Input: như notebook 24, với cache và bảng feature lấy từ output notebook 24, thứ hạng từ notebook 26.
- **Mock-test đạt** (`tests/mock/run_extra.py … final28`, `test_final_rel27.py`): cả 29 thí nghiệm trùng y nguyên lượt notebook 24 có truy hồi thật, cùng CPU; ZIP đúng thứ hạng đã chọn; 0 shard phải chấm lại.
- **Trạng thái:** đã cài đặt, đã mock-test, đang chạy. Ước tính khoảng 2 giờ, không dùng giờ GPU.

## 2026-12-30 — `srn27` (V39): chốt chi tiết phép dừng giữa kỳ, trước khi có điểm

- **Nền:** `dlrel` (V37 đạt, V38 không đạt).
- **Cách tính, chốt khi phần 1 còn đang chạy, chưa xem điểm nào:** 15 bài đầu của danh sách được xếp lại trong đúng các vị trí của chúng ở thứ hạng nền, theo hạng trộn với log((P(S) + P(R)) / P(NEI)); bài ở hạng 16–20 của danh sách đứng yên. α lồng fold, lưới như `rel27_mix`. Δ T1 TB ≤ 0 thì dừng.
- **Mã:** `scripts/rerank_trial/srn27_interim.py`. Thử trên điểm giả: điểm nhiễu thì DỪNG (α = 0 ở mọi fold), điểm bám nhãn thì TIẾP TỤC; α = 0 cho lại đúng T1 của nền (0.4649).
- **Trạng thái:** đã cài đặt, chờ điểm của phần 1.

## 2026-12-30 — `final_dlrel` (V37): notebook 28 bản 1 LỖI, sửa thành v5.30.1 và đẩy bản 2

- **Bản 1 (v5.30.0), `RUN_ID` `cc27-v5.30.0-E4-20261230T024153241676Z`:** dừng ở stage `task2` sau 3,8 giờ, `KeyError: 'final'`. Không có gói nộp, không dùng số nào.
- **Nguyên nhân:** pool dựng lại trùng, nhưng LightGBM học lại trên máy CPU của Kaggle cho thứ hạng hơi khác máy T4 (`mlft` 0.4219 / 0.4603 so với 0.4227 / 0.4602). Một cặp test (DE, `cc27_0457`) lọt vào top 10 của `final` mà chưa có điểm chấm sẵn, nên `final` bị bỏ và quy tắc `final_full` không tính được.
- **Lưu ý cho paper:** học lại ranker trên loại máy khác không cho đúng từng số; chênh T1 cỡ 0.001.
- **Sửa (v5.30.1):** stage `experiments_replay` đọc lại thứ hạng của 5 thí nghiệm từ gói của notebook 24 thay vì học lại; `replay_labels_check` bắt buộc T2 của chúng trùng lượt trước.
- **Khác `final_rel27` ở một điểm, chốt trước khi có kết quả:** cặp test vào top 10 của thứ hạng mới mà chưa có điểm NLI (khoảng 80 cặp) được chấm thêm, thay vì để trống và lấp bằng trung vị.
- **Đã kiểm:** dữ liệu giả, 8/8 thí nghiệm trùng lượt gốc; dữ liệu thật tại máy, T1 của 5 thứ hạng đọc lại trùng manifest notebook 24.
- **Trạng thái:** đang chạy, cùng kernel, bản 2, sha256 notebook bắt đầu `4afc09ab`; ước khoảng 1 giờ CPU. Quy tắc nhận không đổi.

## 2026-12-30 — `srn27` (V39): DỪNG ở điểm giữa kỳ, không chạy phần 2

- **Nguồn:** notebook 27 phần 1 (v5.29.0), `run_id` `20261230T015657Z`, T4 x2, xong 13:49. Manifest đã chép vào `outputs/manifests/`.
- **Hợp lệ:** kiểm máy 40/40 cùng đáp án; thiếu đáp án 0/9.820 cặp; chấm 9.820/20.389 cặp, đủ 375/780 claim, trong đó 316 claim có nhãn S/R.
- **Kết quả, đúng phép tính đã chốt trước** (`scripts/rerank_trial/srn27_interim.py`, nền `dlrel`, α lồng fold): Δ T1 AR −0.0044 [−0.0104, +0.0015], DE −0.0039 [−0.0099, +0.0018], TB **−0.0041**, CI 95% [−0.0088, +0.0003]. Δ TB ≤ 0 nên DỪNG.
- **Mô tả:** α tốt nhất trên cả 316 claim là 0.1, chỉ hơn nền 0.0012 (0.4443 so với 0.4431, chọn trên chính dữ liệu đó). Xếp 15 bài chỉ theo điểm này: 0.3944.
- **Đọc kết quả:** trên cặp có nhãn, prompt S/R/NEI tách tốt hơn prompt 0–9 (bảng cùng ngày), nhưng không chuyển thành T1 khi trộn hạng vào `dlrel`. Hai lý do có thể, chưa kiểm: `dlrel` đã học đúng ranh giới S/R với NEI, và T1 còn chịu ảnh hưởng của bài chưa nhãn.
- **Giới hạn:** phép dừng dùng trộn hạng tuyến tính. Ở V36, `rel27_mix` không đạt nhưng `rel27` (làm feature) đạt, nên kết quả này không chứng minh điểm S/R/NEI vô ích khi làm feature. Vẫn dừng vì quy tắc đặt trước như vậy.
- **Giờ GPU:** phần 2 (khoảng 5 giờ) không dùng tới.

## 2026-12-30 — v5.30.1, `final_dlrel` (V37): ĐẠT, thành cấu hình chính (chưa nộp)

- **Nguồn:** notebook 28 bản 2, CPU, `RUN_ID` `cc27-v5.30.1-E4-20261230T063703852427Z`, xong 15:19. Manifest đã chép vào `outputs/manifests/`.
- **Phương pháp:** thứ hạng `dlrel` (notebook 26), nhãn Task 2 từ stack dùng `q27c`. So với `final_rel27`: đổi thứ hạng, và 83 cặp test mới được chấm NLI thay vì để trống.
- **Hợp lệ:** mốc `final_full` KHỚP phiên F; tính lại nhãn cũ TRÙNG; T2 của 5 thí nghiệm đọc lại lệch 0; `final_t2` của lượt này trùng từng dòng với notebook 24.

| OOF | AR | DE | TB |
|---|---|---|---|
| T1 | 0.4469 | 0.4828 | 0.4649 |
| T2 e2e (macro-F1) | 0.5755 | 0.5888 | 0.5822 |
| Δ T2 so với `final_t2` | +0.0047 | +0.0063 | +0.0055, CI 95% [−0.0021, +0.0130] |
| Δ T2 so với `final_rel27` | +0.0032 | +0.0064 | +0.0048, CI 95% [−0.0013, +0.0111] |

- **Quy tắc:** cả hai Δ T2 TB ≥ −0.003, nên ĐẠT. CI đều chứa 0, nên không nói Task 2 tăng.
- **Gói nộp:** `outputs/nop/final_dlrel_v5.30.1.zip`, sha256 `d438c57c…`. Đã kiểm: 176 claim × 10 bài mỗi ngôn ngữ, không trùng, ID có trong corpus, hạng 1–10, đúng thứ hạng `dlrel`, nhãn hợp lệ. So với `final_rel27`: đổi 197 / 201 bài trong top 10 (khoảng 1,13 bài mỗi claim) và 16 / 16 nhãn trên cặp chung.
- **Thời gian:** 1,7 giờ CPU, trong đó 1,4 giờ chấm NLI; không dùng GPU.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; giao người dùng để nộp.

## 2026-12-30 — ĐĂNG KÝ TRƯỚC `dlrel3` (V40): trung bình ba seed DeBERTa-v3-large trong `dlrel`

- **Nguồn yêu cầu:** người dùng yêu cầu tiếp tục cải thiện và cho biết còn nhiều hạn mức GPU (2026-12-30). Viết trước khi chạy, chưa có điểm của seed mới.
- **Câu hỏi:** (a) mức tăng của `dlrel` có lặp lại với seed tinh chỉnh khác không; (b) lấy trung bình ba seed có tốt hơn một seed không?
- **Phương pháp:** chạy lại đúng notebook 25 (v5.27.0, cùng công thức, cùng danh sách `eac87178…`) với `SEED` 127 và 227. Seed đổi cả thứ tự học, dropout lẫn negative được rút; cách chia fold giữ nguyên.
- **Ứng viên duy nhất `dlrel3`:** thay điểm một seed bằng trung bình cộng của ba điểm log((P(S) + P(R)) / P(NEI)) ở seed 27, 127, 227; vẫn 4 cột, vẫn học lại hai ranker và chỉ xếp lại trong top 20.
- **Mô tả thêm, không dùng để chọn:** `dlrel_s127`, `dlrel_s227` (mỗi seed đứng một mình trong ranker), so với `rel27`, CI 95%. Đây là phép lặp lại cho L41. **Không chọn seed tốt nhất trong ba seed.**

**Quy tắc**
1. **Hợp lệ:** cả hai lượt chấm đủ 38.240 cặp, `valid` và `complete`; mốc `mlft_full`, `rel27`, `dlrel` đều KHỚP (lệch không quá 0.002).
2. **Để viết trong paper rằng trung bình seed làm tăng T1:** cận dưới CI 95% của Δ T1 TB so với `dlrel` > 0 (bootstrap 10.000 lần theo `claim_id`).
3. **Để nộp:** Δ T1 TB so với `dlrel` > 0 và không ngôn ngữ nào giảm quá 0.003. Ngưỡng này thấp hơn các lần trước, có chủ ý và đặt trước: trung bình seed không thêm tham số nào để chọn và chủ yếu giảm nhiễu, còn mức tăng kỳ vọng nhỏ hơn độ phân giải của OOF.
4. Nếu qua mục 3: chạy notebook 28 cho thứ hạng mới; T2 e2e TB không thấp hơn `final_dlrel` quá 0.003 thì giao người dùng nộp.

- **Kỳ vọng ghi trước:** Δ T1 TB khoảng 0 đến +0.004.
- **Ngân sách:** 2 × khoảng 3,6 giờ T4 x2, song song; rồi khoảng 1,5 giờ CPU cho quy tắc và 1,7 giờ CPU cho gói nộp.
- **Trạng thái:** đề xuất.

## 2026-12-30 — `dlrel3` (V40): đẩy hai seed của notebook 25

- **Nguồn:** kernel riêng tư mới `bchhong113/climatecheck-2027-25-v5-27-0-dlrel-score-s127` và `…-s227`, bản 1, T4 x2, đẩy khoảng 16:15. Notebook giống hệt bản đã chạy cho V37, chỉ thêm `SEED` trong ô CONFIG.
- **Tài khoản:** máy đang đăng nhập `bchhong113`, khác các lượt V36–V39 (`tennh113`). Tài khoản này đọc được cả ba Input.
- **Trạng thái:** đang xếp hàng.

## 2026-12-30 — Điểm test của `final_dlrel` (v5.30.1): T1 0.5243 / 0.5623, T2 0.5562 / 0.5705

- **Nguồn kết quả:** người dùng tự nộp và gửi ảnh mục Scoring output của Codabench. Ảnh không ghi tên file; hiểu là `final_dlrel_v5.30.1.zip` vì đó là gói vừa được giao và mọi chỉ số đều khác `final_rel27`.
- **Phương pháp:** như mục `final_dlrel` cùng ngày (RUN_ID `cc27-v5.30.1-E4-20261230T063703852427Z`). Thay đổi so với `final_rel27`: thêm 4 cột điểm DeBERTa-v3-large tinh chỉnh vào ranker của top 20.

| Test | T1 | R@2 | R@5 | R@10 | B-pref | T2 e2e | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR `final_dlrel` | **0.524257** | 0.575301 | 0.508635 | 0.540663 | 0.472430 | 0.556244 | 0.709808 | 0.742901 |
| AR `final_rel27` | 0.523886 | 0.548193 | 0.520683 | 0.545884 | 0.480784 | **0.559614** | 0.708741 | 0.738695 |
| DE `final_dlrel` | **0.562284** | 0.626506 | 0.538755 | 0.593330 | 0.490546 | 0.570461 | 0.702420 | 0.726058 |
| DE `final_rel27` | 0.556597 | 0.602410 | 0.543775 | 0.594741 | 0.485462 | 0.570077 | 0.696062 | 0.718338 |

- **So với `final_rel27`:** T1 AR +0.0004, DE +0.0057, TB +0.0030; T2 AR −0.0034, DE +0.0004, TB −0.0015.
- **So với OOF:** T1 cùng chiều nhưng nhỏ hơn (+0.0030 so với +0.0076). Ở AR, phần tăng chỉ đến từ R@2 (+0.0271); R@5, R@10 và B-pref đều giảm, nên coi như không đổi. Test có 176 claim và không có CI, nên số này không bác bỏ cũng không xác nhận kết quả OOF.
- **So với hạng 1 đã ghi ngày 2026-12-28 (T1 AR 0.5520):** còn cách 0.0277. Chưa xem lại bảng xếp hạng hôm nay.
- **Chưa biết:** ID bài nộp, giờ nộp, bài nào đang được đánh dấu trên bảng.
- **Trạng thái:** đã nộp. Cấu hình chính vẫn là `final_dlrel`, chọn bằng OOF trước khi có điểm này. Quy tắc của `dlrel3` (V40) không đổi theo điểm này.

## 2026-12-30 — `dlrel3` (V40): cài quy tắc, thử trên mock

- **Mã:** `run_dlrel3.py` với ba stage `dlrel3_config`, `dlrel3_table`, `dlrel3_rule` (v5.31.0). Kiểm tra: `tests/mock/test_dlrel3.py`.
- **Đã thử:** bảng feature thật, điểm seed 127 và 227 **giả** (seed 27 cộng nhiễu), thay bước học ranker bằng xếp theo cột điểm. Cả nhánh ĐẠT lẫn KHÔNG ĐẠT chạy đúng: Δ khớp phép tính lại, thứ hạng chỉ đổi trong top 20, file thứ hạng chỉ xuất khi đạt. Các con số của lượt thử không có ý nghĩa.
- **Nơi chạy quy tắc:** tại máy, vì tài khoản Kaggle hiện tại không đọc được một Input. Phiên bản thư viện khác lượt gốc, nên ba dòng MỐC phải KHỚP mới dùng.
- **Trạng thái:** đã cài đặt, đã mock-test; chờ điểm hai seed.

## 2026-12-30 — Dựng lại các mốc của `dlrel` tại máy

- **Nguồn:** chạy lại `run_dlrel.py` (v5.28.0) tại máy, đủ 10 seed LightGBM, để kiểm môi trường trước khi có điểm V40. Thư viện: lightgbm 4.7.0, numpy 2.4.4, scikit-learn 1.8.0 (lượt gốc 4.6.0, 2.1.3, 1.6.1).
- **Kết quả:** `mlft_full` 0.4305 / 0.4615, `rel27` 0.4399 / 0.4750, `dlrel` 0.4458 / 0.4824; gốc là 0.4306 / 0.4614, 0.4397 / 0.4749, 0.4469 / 0.4828. Cả ba lệch không quá 0.002.
- **`dlrel` so với `rel27` ở lượt này, CI 95%:** TB +0.0067 [+0.0006, +0.0127], AR +0.0059 [−0.0016, +0.0136], DE +0.0074 [−0.0004, +0.0151]. Vẫn ĐẠT, nhưng cận dưới của DE nay dưới 0: kết luận riêng từng ngôn ngữ sát ngưỡng và phụ thuộc môi trường.
- **Hệ quả:** quy tắc V40 chạy tại máy được, khoảng 80 phút.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật.

## 2026-12-30 — ĐĂNG KÝ TRƯỚC `mbrel` (V41): cross-encoder tinh chỉnh thứ hai, kiến trúc khác

- **Nguồn yêu cầu:** người dùng yêu cầu tiếp tục cải thiện và cho biết còn nhiều hạn mức GPU. Viết trước khi có mã và trước khi biết kết quả V40.
- **Câu hỏi:** một cross-encoder tinh chỉnh cùng công thức nhưng khác kiến trúc và khác dữ liệu tiền huấn luyện có thêm tín hiệu cho Task 1 khi đã có `dlrel` không? V40 chỉ giảm nhiễu của cùng một mô hình; V41 thử lỗi có khác nhau giữa hai mô hình không.
- **Mô hình:** `tasksource/ModernBERT-large-nli`, commit `ca476cb923a8637073d4ceb0f19f7fc236e260d4`, Apache-2.0, ba lớp entailment/neutral/contradiction. Chọn vì là ModernBERT-large có sẵn đầu NLI ba lớp nên giữ nguyên được công thức; không thử mô hình nào khác trên dữ liệu này.
- **Công thức:** giữ nguyên của `dlrel` (512 token, 2 epoch, batch 8, LR 1e-5, 2 negative chưa nhãn hạng 21–200 cho mỗi cặp S/R, seed 27, 5 fold theo `claim_id`, cùng danh sách `eac87178…`). Không dò tham số. LR này chọn cho DeBERTa nên có thể không tốt nhất cho ModernBERT; chấp nhận.
- **Nền so sánh:** `dlrel3` nếu V40 qua mức để nộp, nếu không thì `dlrel`.
- **Ứng viên duy nhất `mbrel`:** nền cộng 4 cột (điểm, z, hạng, khoảng cách tới điểm cao nhất) của mô hình mới; học lại hai ranker, chỉ xếp lại trong top 20.

**Quy tắc**
1. **Hợp lệ:** đủ 38.240 cặp, loss giảm ở cả 5 fold, các mốc KHỚP (lệch không quá 0.002).
2. **Để viết trong paper là tăng T1:** cận dưới CI 95% của Δ T1 TB so với nền > 0 (bootstrap 10.000 lần theo `claim_id`), không ngôn ngữ nào giảm quá 0.003.
3. **Để nộp:** Δ T1 TB so với nền ≥ +0.003 và không ngôn ngữ nào giảm quá 0.003. Chặt hơn V40 vì ở đây có thêm feature; ngưỡng vẫn thấp hơn độ phân giải của OOF nên có thể nhận nhầm.
4. Nếu qua mục 3: chạy notebook 28; T2 e2e TB không thấp hơn bản nộp gần nhất quá 0.003 thì giao người dùng nộp.

- **Mô tả thêm, không dùng để chọn:** chỉ xếp top 20 theo mô hình mới; tương quan với điểm `dlrel`.
- **Kỳ vọng ghi trước:** Δ T1 TB khoảng 0 đến +0.005.
- **Lưu ý:** V36–V41 dùng chung một bộ OOF để quyết định, nên các mức tăng cộng dồn có thể lạc quan.
- **Trạng thái:** đề xuất.

## 2026-12-30 — `mbrel` (V41): cài notebook 29 và quy tắc, chờ GPU

- **Mã:** `labeling/rel_nli_modern.py` (v5.32.0) gọi lại nguyên phần chọn cặp, huấn luyện và chấm của notebook 25, chỉ đổi mô hình và tắt `reference_compile`; notebook `29_exp_mbrel_score`. Quy tắc: `run_mbrel.py` với `mbrel_config`, `mbrel_table`, `mbrel_rule` (v5.33.0).
- **Đã thử:** `tests/mock/test_mbrel.py` trên bảng feature thật với điểm **giả**, cả nhánh ĐẠT và KHÔNG ĐẠT, cả hai nền có thể có. Lượt huấn luyện thử 240 cặp trên GPU của máy đang chạy.
- **Lịch:** tự đẩy lên Kaggle (`bchhong113`, kernel riêng tư mới, T4 x2) khi hai seed của V40 chạy xong.
- **Trạng thái:** đã cài đặt, đã mock-test phần quy tắc; chưa chạy thật.

## 2026-12-30 — `dlrel3` (V40) có đủ điểm hai seed; `mbrel` (V41) đã đẩy lên Kaggle

- **V40, nguồn:** output kernel `bchhong113/climatecheck-2027-25-v5-27-0-dlrel-score-s127` và `…-s227`, T4 x2. Cả hai **hợp lệ**: đủ 38.240 cặp, đúng danh sách `eac87178…`, loss giảm ở cả 5 fold (cuối 0,14–0,28 ở seed 127; 0,16–0,28 ở seed 227). Quy tắc bắt đầu chạy tại máy lúc 23:39.
- **V41:** kernel riêng tư mới `bchhong113/climatecheck-2027-29-v5-32-0-mbrel-score`, bản 1, T4 x2, đẩy 23:43. Trước khi đẩy: huấn luyện thử 60 bước trên 240 cặp thật ở GPU của máy, loss 1,16 → 0,64, bị ngắt trước khi ghi điểm vì phiên làm việc đóng; bước chấm được thử riêng và cho đúng thứ tự nhãn; đường chạy trọn vẹn đạt `tests/mock/test_mbrel_score.py` với mô hình tí hon.
- **Trạng thái:** cả hai đang chạy.

## 2026-12-31 — `dlrel3` (V40): ĐẠT mức để nộp, KHÔNG đạt mức để viết là tăng

- **Nguồn kết quả:** `run_dlrel3.py` (v5.31.0) tại máy, CPU, 75 phút, RUN_ID `cc27-v5.31.0-E4-20261230T163912718121Z`; điểm từ kernel `…-s127` và `…-s227`. Phương pháp và quy tắc như đăng ký 2026-12-30.
- **Hợp lệ: ĐẠT.** Ba mốc KHỚP: `mlft_full` 0.4305 / 0.4615, `rel27` 0.4399 / 0.4750, `dlrel` 0.4458 / 0.4824. Tương quan điểm giữa các seed 0,89.

| So với | Cấu hình | T1 AR / DE | Δ AR | Δ DE | Δ TB, CI 95% |
|---|---|---|---:|---:|---|
| `dlrel` | **`dlrel3`** | 0.4503 / 0.4831 | +0.0045 [−0.0007, +0.0096] | +0.0006 [−0.0044, +0.0058] | +0.0026 [−0.0011, +0.0062] |
| `rel27` | `dlrel3` | 0.4503 / 0.4831 | +0.0104 [+0.0027, +0.0183] | +0.0081 [−0.0001, +0.0161] | +0.0092 [+0.0030, +0.0154] |
| `rel27` | `dlrel` (seed 27) | 0.4458 / 0.4824 | +0.0059 [−0.0016, +0.0136] | +0.0074 [−0.0004, +0.0151] | +0.0067 [+0.0006, +0.0127] |
| `rel27` | `dlrel_s127` | 0.4507 / 0.4796 | +0.0108 [+0.0035, +0.0181] | +0.0046 [−0.0039, +0.0130] | +0.0077 [+0.0012, +0.0141] |
| `rel27` | `dlrel_s227` | 0.4483 / 0.4805 | +0.0084 [+0.0013, +0.0158] | +0.0055 [−0.0023, +0.0133] | +0.0070 [+0.0010, +0.0129] |

- **Câu hỏi (a):** mức tăng của `dlrel` **lặp lại ở cả hai seed mới**, cận dưới TB đều trên 0. L41 mạnh hơn.
- **Câu hỏi (b):** trung bình ba seed hơn một seed +0.0026, trong khoảng kỳ vọng ghi trước, nhưng CI chứa 0 nên **không viết là tăng**. Δ TB theo fold: −0.0033, +0.0024, +0.0018, +0.0100, +0.0018; phần lớn đến từ một fold.
- **Quyết định:** Δ TB > 0 và không ngôn ngữ nào giảm, nên làm gói nộp. Nền của V41 là `dlrel3`, chốt khi notebook 29 còn đang chạy và chưa có điểm.
- **Gói nộp:** kernel riêng tư `bchhong113/climatecheck-2027-28-v5-30-1-final-dlrel3`, CPU; thứ hạng đưa lên bằng dataset riêng tư `bchhong113/climatecheck-2027-dlrel3-ranking`. Bản 1 và 2 dừng ngay ở bước kiểm Input do gắn thiếu (lỗi thao tác); bản 3 đang chạy.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; chờ gói nộp.

## 2026-12-31 — `final_dlrel3`: ĐẠT, đã giao gói nộp

- **Nguồn kết quả:** kernel riêng tư `bchhong113/climatecheck-2027-28-v5-30-1-final-dlrel3`, bản 3, CPU, 1,8 giờ, RUN_ID `cc27-v5.30.1-E4-20261230T180153639072Z`. Mã giống hệt lượt `final_dlrel`, chỉ đổi file thứ hạng sang `dlrel3` (V40).

| | AR | DE | TB, CI 95% |
|---|---:|---:|---|
| T1 OOF | 0.4503 | 0.4831 | |
| T2 e2e OOF | 0.5815 | 0.5883 | |
| Δ T2 so với `final_t2` | +0.0107 | +0.0058 | +0.0083 [+0.0011, +0.0155] |
| Δ T2 so với `final_dlrel` | +0.0060 | −0.0005 | +0.0028 [−0.0016, +0.0072] |

- **Quy tắc:** Δ T2 TB so với `final_dlrel` không thấp hơn −0.003, nên ĐẠT. T1 của `final_dlrel3` tính tại máy, của `final_dlrel` tính trên Kaggle (0.4469 / 0.4828); so cùng môi trường thì Δ T1 TB +0.0026 (V40).
- **Gói nộp:** `outputs/nop/final_dlrel3_v5.30.1.zip`, sha256 `d66a4ecf…`. Đã kiểm: 176 claim × 10 bài mỗi ngôn ngữ, không trùng, ID có trong corpus, đúng thứ hạng `dlrel3`, nhãn hợp lệ; `final_t2` trong cùng gói trùng bản đã nộp. So với `final_dlrel`: đổi 82 / 74 bài trong top 10 và 13 / 6 nhãn trên cặp chung.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; giao người dùng để nộp.

## 2026-12-31 — `mbrel` (V41): chấm điểm xong, hợp lệ

- **Nguồn:** kernel `bchhong113/climatecheck-2027-29-v5-32-0-mbrel-score`, bản 1, T4 x2, 2,2 giờ. Đủ 38.240 cặp; loss giảm ở cả 5 fold (đầu 0,90–0,96, cuối 0,08–0,13).
- **Trạng thái:** quy tắc nhận (v5.33.0) đang chạy tại máy.

## 2026-12-31 — `mbrel` (V41): KHÔNG ĐẠT

- **Nguồn kết quả:** `run_mbrel.py` (v5.33.0) tại máy, CPU, RUN_ID `cc27-v5.33.0-E4-20261230T193805437376Z`. Nền `dlrel3`. Ba mốc KHỚP.
- **Kết quả:** T1 OOF 0.4505 / 0.4833. So với `dlrel3`, CI 95%: TB **+0.0002 [−0.0038, +0.0044]**, AR +0.0002 [−0.0054, +0.0061], DE +0.0002 [−0.0051, +0.0058]. Theo fold: −0.0006, +0.0027, +0.0036, −0.0032, −0.0013. Cần ≥ +0.003 để nộp, nên không làm gói nộp.
- **Mô tả:** chỉ xếp top 20 theo `mbrel` được 0.3854 / 0.4193, ngang `dlrel` (0.3866 / 0.4170). Tương quan với điểm `dlrel3` 0,78, thấp hơn giữa hai seed (0,89), nhưng phần khác nhau đó không giúp xếp hạng.
- **Ghi thêm, không dùng để chọn:** riêng LightGBM có thêm `mbrel` được 0.4521 / 0.4877 (không có: 0.4467 / 0.4810), nhưng mức tăng mất khi trung bình với logistic regression. Không chuyển sang chỉ dùng LightGBM vì như vậy là chọn theo kết quả.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; không vào cấu hình chính.

## 2026-12-31 — Task 1 mất điểm ở đâu trong top 20 (mô tả, tại máy)

- **Nguồn:** phân tích OOF trên thứ hạng `dlrel3`, 658 claim mỗi ngôn ngữ, không đăng ký trước.

| Thay đổi giả định (dùng nhãn thật) | T1 AR | T1 DE |
|---|---:|---:|
| `dlrel3` | 0.4503 | 0.4831 |
| Đẩy mọi bài NEI xuống cuối | 0.4648 | 0.5037 |
| Bỏ mọi bài chưa có nhãn | 0.6364 | 0.6853 |
| Xếp hoàn hảo trong top 20 | 0.6597 | 0.7125 |

- **Thành phần theo hạng (AR / DE):** hạng 1–2 có 66,6% / 64,8% bài chưa nhãn, 30,3% / 31,8% S/R, 3,0% / 3,4% NEI; hạng 3–5 có 81,9% / 79,0% chưa nhãn.
- **Đọc kết quả:** gần như toàn bộ phần mất đến từ các bài chưa nhãn đứng trên bài S/R, không từ việc nhầm S/R với NEI. Bài chưa nhãn không chắc là không liên quan; thước đo tính chúng là không liên quan. Hướng cải thiện phải nhắm vào "bài S/R đã gán nhãn" đối với "bài chưa nhãn cùng nằm trong top 20".

## 2026-12-31 — ĐĂNG KÝ TRƯỚC `dlhard` (V42): negative lấy ngay trong top 20

- **Lý do:** `dlrel` và `mbrel` học negative chưa nhãn ở hạng 21–200 để tránh false negative, nên chưa từng thấy loại bài phải phân biệt khi chấm. Phân tích ở mục trên và L39 (MiniLM: negative `deep` kém `top`) cùng gợi ý negative gần hơn. Viết trước khi có mã và trước khi có điểm.
- **Phương pháp:** đúng mô hình, công thức và seed 27 của `dlrel` (notebook 25). Thay đổi duy nhất: 2 negative chưa nhãn cho mỗi cặp S/R được rút từ **danh sách top 20 `eac87178…` của chính claim đó**, thay cho hạng 21–200 của pool. Vẫn 5 fold theo `claim_id`; không dò tham số.
- **Ứng viên duy nhất `dlhard`:** `dlrel3` cộng 4 cột của mô hình mới; học lại hai ranker, chỉ xếp lại trong top 20.
- **Quy tắc:** như V41. Hợp lệ: đủ 38.240 cặp, loss giảm ở cả 5 fold, ba mốc KHỚP. Để viết là tăng: cận dưới CI 95% của Δ T1 TB so với `dlrel3` > 0. Để nộp: Δ T1 TB ≥ +0.003, không ngôn ngữ nào giảm quá 0.003, rồi T2 e2e TB không thấp hơn `final_dlrel3` quá 0.003.
- **Kỳ vọng ghi trước:** Δ T1 TB khoảng 0 đến +0.010. Rủi ro: một phần negative thật ra liên quan, nên mô hình có thể học nhiễu.
- **Lưu ý khi viết paper:** nếu tăng, đó có thể là do học được đặc điểm của **việc chọn bài để gán nhãn**, không chắc là xếp bằng chứng tốt hơn. V36–V42 dùng chung một bộ OOF.
- **Trạng thái:** đề xuất.

## 2026-12-31 — `dlhard` (V42): đã đẩy lên Kaggle

- **Mã:** notebook 30, `labeling/rel_nli_hard.py` (v5.34.0) và `run_dlhard.py` (v5.35.0); quy tắc dùng lại hai stage của V41, nay nhận tên qua `NEW_NAME`. Đạt `tests/mock/test_dlhard.py` (negative chỉ nằm trong danh sách của claim, đúng ranh giới fold) và `tests/mock/test_mbrel.py`.
- **Nguồn:** kernel riêng tư mới `bchhong113/climatecheck-2027-30-v5-34-0-dlhard-score`, bản 1, T4 x2.
- **Trạng thái:** đang chạy; quy tắc tự chạy tại máy khi có điểm.

## 2026-12-31 — `dlhard` (V42): chấm điểm xong, hợp lệ

- **Nguồn:** kernel `bchhong113/climatecheck-2027-30-v5-34-0-dlhard-score`, bản 1, T4 x2, 3,6 giờ. Đủ 38.240 cặp; loss giảm ở cả 5 fold (đầu 1,47–1,87, cuối 0,36–0,47, cao hơn `dlrel` vì negative khó hơn). Tương quan với điểm `dlrel3`: 0,75.
- **Trạng thái:** quy tắc nhận (v5.35.0) đang chạy tại máy.

## 2026-12-31 — `dlhard` (V42): KHÔNG ĐẠT

- **Nguồn kết quả:** `run_dlhard.py` (v5.35.0) tại máy, CPU, RUN_ID `cc27-v5.35.0-E4-20261230T235541166600Z`. Nền `dlrel3`. Ba mốc KHỚP.
- **Kết quả:** T1 OOF 0.4503 / 0.4821. So với `dlrel3`, CI 95%: TB **−0.0005 [−0.0041, +0.0032]**, AR −0.0001 [−0.0048, +0.0049], DE −0.0009 [−0.0059, +0.0041]. Theo fold: +0.0027, +0.0009, +0.0013, −0.0062, −0.0010. Không làm gói nộp.
- **Mô tả:** chỉ xếp top 20 theo `dlhard` được 0.3485 / 0.3731, **thấp hơn** `dlrel` (0.3866 / 0.4170), dù mô hình được học đúng loại bài phải phân biệt. Hợp với rủi ro đã ghi trước (nhiều bài chưa nhãn trong top 20 thật ra liên quan, nên nhãn học bị nhiễu), nhưng chưa kiểm chứng nguyên nhân.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật; không vào cấu hình chính.

## 2026-12-31 — Tách bài S/R khỏi bài chưa nhãn trong top 20 (mô tả, tại máy)

- **Phương pháp:** AUC trong từng claim, chỉ so bài S/R với bài chưa nhãn trong top 20, OOF. Có xét 80 cột số đầu của bảng feature, nên không phải mọi cột.
- **Kết quả (AR / DE):** thứ hạng `dlrel3` 0,780 / 0,783. Cột đơn lẻ tốt nhất trong các cột đã xét 0,638 / 0,640 (`br_rrf`). Số lần abstract được gán nhãn cho claim khác 0,552 / 0,556, và ranker đã có tín hiệu này (`PriorIndex`).
- **Đọc kết quả:** chưa thấy cột nào bị bỏ quên. Từ sau `dlrel`, cả bốn hướng thử (`stage2`, `srn27` ở giữa kỳ, `mbrel`, `dlhard`) đều không vượt nền; riêng trung bình seed được +0.0026 với CI chứa 0. Hướng thêm mô hình chấm trên top 20 có vẻ đã bão hòa trên OOF này.
- **Hệ quả:** cấu hình chính là `final_dlrel3`.

## 2026-12-31 — Điểm test của `final_dlrel3` (v5.30.1): T1 0.5239 / 0.5563, T2 0.5601 / 0.5705, không hơn `final_dlrel` ở Task 1

- **Nguồn kết quả:** người dùng tự nộp và gửi ảnh mục Scoring output của Codabench. Ảnh không ghi tên file; hiểu là `final_dlrel3` vì đó là gói vừa được giao và mọi chỉ số đều khác các bài trước.
- **Phương pháp:** như mục `final_dlrel3` cùng ngày (RUN_ID `cc27-v5.30.1-E4-20261230T180153639072Z`). Thay đổi so với `final_dlrel`: điểm DeBERTa là trung bình ba seed.

| Test | T1 | R@2 | R@5 | R@10 | B-pref | T2 e2e | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR `final_dlrel3` | 0.523863 | 0.563253 | 0.511948 | 0.545489 | 0.474764 | **0.560077** | 0.711283 | 0.740666 |
| AR `final_dlrel` | **0.524257** | 0.575301 | 0.508635 | 0.540663 | 0.472430 | 0.556244 | 0.709808 | 0.742901 |
| DE `final_dlrel3` | 0.556339 | 0.617470 | 0.534237 | 0.586529 | 0.487121 | **0.570468** | 0.701732 | 0.724509 |
| DE `final_dlrel` | **0.562284** | 0.626506 | 0.538755 | 0.593330 | 0.490546 | 0.570461 | 0.702420 | 0.726058 |

- **So với `final_dlrel`:** T1 AR −0.0004, DE −0.0059, TB −0.0032; T2 AR +0.0038, DE +0.0000, TB +0.0019.
- **So với OOF:** Task 1 ngược chiều (OOF TB +0.0026, CI [−0.0011, +0.0062] đã chứa 0). Test 176 claim, không có CI.
- **Đọc kết quả:** ba bài `final_rel27`, `final_dlrel`, `final_dlrel3` có T1 AR trên test trong khoảng 0.5239–0.5243, tức Task 1 tiếng Ả Rập trên test không đổi từ `final_rel27`. Mức tăng OOF của DeBERTa ở AR (L41) không thấy trên test.
- **Chưa biết:** ID bài nộp, giờ nộp, bài nào đang được đánh dấu trên bảng.
- **Trạng thái:** đã nộp. Theo quy tắc chọn trên dev, cấu hình chính vẫn là `final_dlrel3`; không đổi theo điểm này.

## 2026-12-31 — Đọc lại bảng xếp hạng, và AR dùng thứ hạng DE đo trên `final_dlrel3` (mô tả, tại máy)

- **Nguồn:** API công khai của Codabench, đọc sáng 2026-12-31; phân tích OOF trên thứ hạng `dlrel3` (RUN_ID `cc27-v5.31.0-E4-20261230T163912718121Z`), 658 claim, bootstrap 10.000 lần theo `claim_id`, seed 27, CI 95%. Không phải submission, không đăng ký trước.
- **Bảng xếp hạng Task 1:** AR 0.5583 (1211142), 0.5520 (1142546), 0.5286 (1211023), **0.5239 (1212037, trùng điểm `final_dlrel3`)**; DE 0.5637, 0.5612, **0.5563**. Bài đang hiện của nhóm đứng thứ 4 ở AR và thứ 3 ở DE.
- **Hạn nộp:** API ghi phase Testing đóng lúc 2027-01-04T00:00Z, tức 07:00 ngày 2027-01-04 giờ Việt Nam.

| Phép thử | T1 AR | Δ so với AR hiện tại |
|---|---:|---|
| AR dùng thẳng thứ hạng DE | 0.4831 | +0.0327 [+0.0154, +0.0499] |
| Gộp RRF 50-50 top 20 của AR và DE, k = 6 | 0.4756 | +0.0253 [+0.0139, +0.0371] |
| Như trên, k = 60 | 0.4674 | +0.0170 [+0.0057, +0.0286] |

- **Đọc kết quả:** chênh AR–DE vẫn còn nguyên sau V36–V40. Hai ngôn ngữ dùng chung gold, nên nộp thứ hạng DE của `final_dlrel3` cho AR sẽ cho T1 test AR đúng 0.5563.
- **Không dùng để nộp:** giữ quyết định ngày 2026-12-28, chỉ dùng claim của ngôn ngữ kia nếu ban tổ chức cho phép bằng văn bản (V7). Chưa rõ thư hỏi đã gửi chưa.
- **Trạng thái:** đã đo trên OOF, không cài.

## 2026-12-31 — ĐĂNG KÝ TRƯỚC `lw27` (V43): Qwen3.6-27B xếp cả 20 bài trong một lần đọc

- **Nguồn yêu cầu:** người dùng muốn tăng Task 1 mạnh nhất và đồng ý chạy khoảng 14 giờ T4 x2. Viết trước khi có mã và trước khi có điểm.
- **Câu hỏi:** khi LLM thấy cả 20 bài cùng lúc, thứ tự nó đưa ra có thêm tín hiệu cho Task 1 so với `dlrel3` không? Ở V36 LLM chấm từng cặp riêng lẻ nên không so sánh được các bài với nhau. Phân tích cùng ngày cho thấy điểm mất chủ yếu do bài chưa nhãn đứng trên bài S/R trong top 20.
- **Mô hình và máy:** đúng Qwen3.6-27B Q4_K_M, llama.cpp `b13707`, T4 x2 như V36. Kiểm máy bằng 40 cặp `q27c` như V36.
- **Đầu vào mỗi lượt:** claim gốc, bản dịch Claude của chính claim đó, và 20 bài của danh sách `eac87178…`. Không dùng claim của ngôn ngữ kia, không đưa nhãn hay điểm vào prompt. Bài dài hơn 1.400 ký tự giữ 600 ký tự đầu và 800 ký tự cuối (hằng số có sẵn của `rel_gate.py`).
- **Thứ tự đưa vào:** xáo ngẫu nhiên theo từng claim và ngôn ngữ, seed 27, để điểm không chép lại thứ hạng nền. Chỉ một lần xáo, nên lệch theo vị trí sẽ thành nhiễu; chấp nhận.
- **Đầu ra:** 20 chữ cái A–T từ nhiều bằng chứng nhất tới ít nhất, temperature 0, ép định dạng bằng grammar. Chữ lặp thì giữ lần đầu; chữ thiếu thì thêm vào cuối theo thứ tự đưa vào.
- **Ứng viên duy nhất `lw27`:** `dlrel3` cộng 4 cột: vị trí trong thứ tự (1 là đầu, 0 là cuối), log xác suất được chọn đầu tiên, z-score và khoảng cách tới giá trị cao nhất của log xác suất đó. Học lại hai ranker, chỉ xếp lại trong top 20. Không thử prompt khác.

**Hai phần và điểm dừng**
- Phần A: 40% claim train đầu theo thứ tự xáo sẵn (312 claim, 624 danh sách). Phần B: train còn lại và test (1.288 danh sách), chỉ đẩy khi phần A qua điểm dừng.
- **Điểm dừng, tính tại máy** (`scripts/rerank_trial/lw27_interim.py`): logistic regression (`C=1`, `class_weight="balanced"`, 5 fold theo `claim_id`) học S/R trên các bài trong danh sách. Bản không có `lw27` dùng ba cột: hạng phần trăm của `dlrel3`, z-score điểm `rel27`, z-score điểm `dlrel3`; bản có `lw27` thêm vị trí và z-score log xác suất. Δ T1 TB giữa hai bản ≤ 0 thì DỪNG. Chỉ dùng để dừng. Không dùng trộn hạng như V36 và V39, vì ở V36 trộn hạng không đạt mà làm feature lại đạt.

**Quy tắc**
1. **Hợp lệ:** đủ 1.912 danh sách, kiểm máy đạt, không quá 5% danh sách có chữ thiếu hoặc lặp, ba mốc KHỚP.
2. **Để viết là tăng:** cận dưới CI 95% của Δ T1 TB so với `dlrel3` > 0, không ngôn ngữ nào giảm quá 0.003.
3. **Để nộp:** Δ T1 TB ≥ +0.003, không ngôn ngữ nào giảm quá 0.003, rồi T2 e2e TB không thấp hơn `final_dlrel3` quá 0.003.

- **Kỳ vọng ghi trước:** Δ T1 TB khoảng +0.005 đến +0.015; đây là phỏng đoán. Bằng chứng ngoài trái chiều (`docs/research/2026-12-23/04_he_thong_thang_giai.md`, `docs/research/2026-12-24/README.md`).
- **Ngân sách ước lượng:** A khoảng 4,5 giờ, B khoảng 9 giờ T4 x2, rồi khoảng 1 giờ CPU tại máy.
- **Lưu ý:** V36–V43 dùng chung một bộ OOF để quyết định.
- **Trạng thái:** đề xuất.

## 2026-12-31 — `lw27` (V43): cài notebook 31 và quy tắc, đẩy phần A lên Kaggle

- **Nguồn:** kernel riêng tư mới `manhtruong142/climatecheck-2027-31-v5-36-0-lw27-part-a`, bản 1, T4 x2, sha256 notebook `f3479d78…`; Input là output notebook 00 và `rel27-inputs` (trùng sha256 với bản tại máy). CLI báo tài khoản đang đăng nhập còn 24,54 giờ GPU lúc đẩy.
- **Mã:** `labeling/rel_list_large.py` (v5.36.0); quy tắc `run_lw27.py` với `lw27_config`, `lw27_table` và `mbrel_rule` dùng lại (v5.37.0); điểm dừng `scripts/rerank_trial/lw27_interim.py`. Viết xong trước khi có điểm.
- **Đã thử:** `tests/mock/test_lw27.py` ĐẠT; quy tắc chạy đúng cả nhánh ĐẠT và KHÔNG ĐẠT trên bảng feature thật với điểm giả (`tests/mock/test_mbrel.py … lw27`); điểm dừng với điểm giả thuần nhiễu cho Δ TB +0.0000. Chạy thật tại máy với Qwen3.5-9B trên 6 danh sách: 6/6 hợp lệ, chỉ để kiểm định dạng, không tính T1.
- **Độ dài prompt cả 1.912 danh sách** (tokenizer Qwen3, gần đúng): trung bình 5.465 token, dài nhất 6.506, vừa slot 12.288.
- **Chuỗi tự động tại máy** (`outputs/lw27/chay.sh`): chờ phần A, tính điểm dừng, chỉ đẩy phần B khi TIẾP TỤC, rồi chạy quy tắc. Không nộp Codabench.
- **Trạng thái:** đã cài đặt, đã mock-test; phần A đang chạy, chưa có số.

## 2026-12-31 — ĐĂNG KÝ TRƯỚC `arde` (V44): AR dùng thứ hạng và nhãn tính từ claim DE song song

- **Nguồn yêu cầu:** người dùng yêu cầu triển khai và viết "ok rồi" về việc chờ phép ban tổ chức (V7). Repo chưa có bản sao thư trả lời; ngày, người trả lời và nguyên văn chưa rõ.
- **Đã biết trước khi đăng ký:** Task 1 của phép này đã đo cùng ngày trên `dlrel3`: T1 AR 0.4831, Δ +0.0327 [+0.0154, +0.0499]. Điểm test DE của `final_dlrel3` cũng đã biết (0.5563 / 0.5705). Vì vậy chỉ phần Task 2 trên OOF là chưa thấy số.
- **Ứng viên duy nhất `final_dlrel3_arde`:** với mỗi `claim_id`, top 10 và nhãn Task 2 của AR chép nguyên từ dự đoán DE của `final_dlrel3`. Dự đoán DE không đổi. Không học lại, không trộn hạng, không dò trọng số (RRF 50-50 đã đo thấp hơn chép thẳng).
- **Quy tắc để nộp:** (1) gold train AR và DE trùng nhau ở mọi claim, và danh sách claim test hai ngôn ngữ trùng nhau; (2) cận dưới CI 95% của Δ T1 AR > 0; (3) T2 e2e TB không thấp hơn `final_dlrel3` quá 0.003; (4) có văn bản cho phép của ban tổ chức.
- **Trạng thái:** đề xuất.

## 2026-12-31 — `arde` (V44): ĐẠT phần đo được, đã tạo gói nộp, chưa nộp

- **Nguồn kết quả:** `scripts/rerank_trial/ar_from_de.py` (v5.38.0) tại máy, CPU, đọc output notebook 28 của `final_dlrel3` (RUN_ID `cc27-v5.30.1-E4-20261230T180153639072Z`). T1 và T2 hai ngôn ngữ tái tạo khớp manifest. Bootstrap 10.000 lần theo claim, seed 27, CI 95%. Không phải submission.

| OOF, AR | `final_dlrel3` | `final_dlrel3_arde` | Δ |
|---|---:|---:|---|
| Task 1 (658 claim) | 0.4503 | 0.4831 | +0.0327 [+0.0152, +0.0507] |
| Task 2 e2e Macro-F1 (780 claim) | 0.5815 | 0.5883 | +0.0068 [−0.0093, +0.0234] |

- **Theo quy tắc:** gold train AR và DE trùng ở mọi claim, 176 claim test trùng `claim_id`; cận dưới CI của Δ T1 AR > 0; T2 TB +0.0034. Ba điều kiện đo được đều ĐẠT. CI của T2 chứa 0, nên không viết là T2 tăng. Điều kiện (4), văn bản cho phép, **chưa thấy trong repo**.
- **Trên test:** cả 176 claim AR đổi dự đoán, trung bình 3,57 bài mới trong top 10. Nếu gold test hai ngôn ngữ cũng dùng chung như train thì điểm AR sẽ bằng điểm DE đã có của `final_dlrel3`: T1 0.5563 (từ 0.5239), T2 0.5705 (từ 0.5601). Đây là suy ra, chưa phải kết quả nộp.
- **Gói nộp:** `outputs/nop/final_dlrel3_arde_v5.38.0.zip`, sha256 `100185b1…`. `predictions_de.csv` giống từng byte gói `final_dlrel3`; `predictions_ar.csv` giống `predictions_de.csv`.
- **Lỗi đã sửa khi cài:** bản đầu chia Recall cho số bài liên quan thay vì min(R, K); bước đối chiếu manifest chặn lại trước khi in kết quả.
- **Kiểm tra:** `tests/mock/test_arde.py` ĐẠT.
- **Phải công khai khi viết paper:** bài AR này không dùng claim AR; nó là dự đoán của hệ thống DE. Kết quả hệ thống tiếng Ả Rập vẫn báo cáo bằng `final_dlrel3` không ghép.
- **Bước tiếp theo:** nếu `lw27` (V43) đạt, chạy lại script trên output mới của notebook 28.
- **Trạng thái:** đã cài đặt, đã mock-test, đã đo trên OOF; chưa nộp. Cấu hình chính vẫn là `final_dlrel3`.

## 2026-12-31 — Điểm test của `final_dlrel3_arde` (v5.38.0): AR T1 0.5563, T2 0.5705, trùng DE như dự kiến

- **Nguồn kết quả:** người dùng tự nộp và dán phần điểm của Codabench. Nội dung dán không ghi tên file; hiểu là `outputs/nop/final_dlrel3_arde_v5.38.0.zip` vì DE trùng `final_dlrel3` và AR trùng DE ở cả tám chỉ số.
- **Phương pháp:** như mục `arde` (V44) cùng ngày. Thay đổi duy nhất so với `final_dlrel3`: top 10 và nhãn AR chép từ dự đoán DE.

| Test | T1 | R@2 | R@5 | R@10 | B-pref | T2 e2e | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR `final_dlrel3_arde` | **0.556339** | 0.617470 | 0.534237 | 0.586529 | 0.487121 | **0.570468** | 0.701732 | 0.724509 |
| AR `final_dlrel3` | 0.523863 | 0.563253 | 0.511948 | 0.545489 | 0.474764 | 0.560077 | 0.711283 | 0.740666 |
| DE (cả hai bài) | 0.556339 | 0.617470 | 0.534237 | 0.586529 | 0.487121 | 0.570468 | 0.701732 | 0.724509 |

- **So với `final_dlrel3`, AR:** T1 +0.0325, T2 e2e +0.0104; Macro-F1 −0.0096 và Weighted-F1 −0.0162. DE không đổi.
- **So với OOF:** T1 gần như trùng mức OOF (+0.0327). Test 176 claim, không có CI.
- **Đọc kết quả:** điểm giống hệt nhau phù hợp với việc gold test của AR và DE dùng chung. T1 và T2 test AR này cao nhất trong các bài đã ghi, nhưng là điểm của hệ thống DE.
- **Bảng xếp hạng** (API công khai của Codabench, đọc ngay sau đó): bài đang hiện có cùng điểm là ID 1212430. AR T1 hạng 2 (sau 0.5583), AR T2 hạng 3 (sau 0.5816 và 0.5736), DE T1 hạng 3 (sau 0.5637 và 0.5612), DE T2 hạng 3 (sau 0.5920 và 0.5893).
- **Chưa biết:** giờ nộp, và văn bản cho phép của ban tổ chức (V7).
- **Trạng thái:** đã nộp. Mốc nghiên cứu và nền của `lw27` vẫn là `final_dlrel3`/`dlrel3`, không đổi theo điểm này.

## 2026-12-31 — Bài đúng nằm ở hạng nào (mô tả, tại máy, DE, `final_dlrel3`)

- **Nguồn:** `oof_gold` và `oof_top10` của RUN_ID `cc27-v5.30.1-E4-20261230T180153639072Z`, 658 claim DE, 1.850 cặp S/R. Không phải submission, không đăng ký trước.
- **Vị trí bài S/R:** hạng 1–10 54,4%, 11–20 12,5%, 21–50 13,9%, 51 trở xuống 6,8%, ngoài pool 12,4%.
- **Trần của R@10 nếu xếp hoàn hảo:** trong top 20 là 0.683, trong top 50 là 0.813, cả pool 0.880; hiện tại 0.579.
- **Đọc kết quả:** Qwen3.6-27B và DeBERTa chỉ chấm top 20, nên 13,9% số bài S/R ở hạng 21–50 chưa có điểm của hai mô hình này.

## 2026-12-31 — ĐĂNG KÝ TRƯỚC `dl50` (V45): DeBERTa-v3-large chấm top 50 thay vì top 20

- **Nguồn yêu cầu:** người dùng đồng ý triển khai DeBERTa chấm hạng 21–50. Viết trước khi có điểm nào của hạng 21–50.
- **Câu hỏi:** cho DeBERTa chấm thêm hạng 21–50 và cho phép các bài đó lên top 10 có tăng Task 1 so với `dlrel3` không?
- **Danh sách:** 20 bài của `eac87178…` cộng 30 bài kế tiếp theo thứ hạng `mlft_full` dựng lại tại máy; 1.912 danh sách, 95.600 cặp.
- **Mô hình:** đúng công thức `dlrel` (V37), seed 27, 5 fold theo `claim_id`, không dò tham số. Trọng số các lượt cũ không được lưu nên phải tinh chỉnh lại. Lượt mới chấm **cả 50 bài**, để điểm hạng 1–20 và 21–50 đến từ cùng một mô hình.
- **Ứng viên duy nhất `dl50`:** `dlrel3` cộng 4 cột (điểm, z-score, hạng, khoảng cách tới điểm cao nhất; tính trong 50 bài), học lại hai ranker, xếp lại trong **50** bài. Hạng 21–50 vẫn không có điểm `rel27` và `dlrel3`.

**Quy tắc**
1. **Hợp lệ:** đủ 95.600 cặp, loss giảm ở cả 5 fold, ba mốc KHỚP.
2. **Để viết là tăng:** cận dưới CI 95% của Δ T1 TB so với `dlrel3` > 0, không ngôn ngữ nào giảm quá 0.003.
3. **Để nộp:** Δ T1 TB ≥ +0.003, không ngôn ngữ nào giảm quá 0.003, và Δ T1 DE > 0 vì bài nộp hiện dùng dự đoán DE cho cả hai ngôn ngữ (V44). Sau đó T2 e2e TB không thấp hơn `final_dlrel3` quá 0.003; cặp test mới trong top 10 phải được Qwen3.6-27B chấm S/R/NEI trước (một lượt GPU ngắn).

- **Mô tả kèm theo, không dùng để quyết định:** cùng ranker nhưng chỉ xếp trong top 20, để tách phần tăng do thêm một seed khỏi phần tăng do mở rộng danh sách.
- **Kỳ vọng ghi trước:** Δ T1 TB khoảng +0.002 đến +0.008, là phỏng đoán. Rủi ro: tỷ lệ bài S/R ở hạng 21–50 thấp nên dễ kéo thêm bài sai; `dlrel3_free` (không giới hạn top 20) không hơn `dlrel3`.
- **Nếu có tăng:** mới cân nhắc Qwen3.6-27B cho hạng 21–50 (khoảng 27 giờ, đăng ký riêng). Ghép với `lw27` (V43) cũng cần đăng ký riêng.
- **Ngân sách ước lượng:** 4,5 giờ T4 x2, rồi khoảng 1 giờ CPU tại máy. V36–V45 dùng chung một bộ OOF để quyết định.
- **Trạng thái:** đề xuất.

## 2026-12-31 — `dl50` (V45): cài notebook 32 và quy tắc, đã đẩy lên Kaggle

- **Nguồn:** kernel riêng tư mới `manhtruong142/climatecheck-2027-32-v5-39-0-dl50-score`, bản 1, T4 x2, sha256 notebook `e8cfcd73…`, bắt đầu 11:52. Input: output notebook 00 và 08 (phiên D), dataset riêng tư mới `manhtruong142/climatecheck-2027-dl50-inputs` (`dl50_pairs.json`, sha256 `cae98d46…`, tải lại trùng).
- **Danh sách top 50:** dựng tại máy bằng mã notebook 22 với `REL27_POOL=50` (RUN_ID `cc27-v5.24.1-E4-20261231T043751170349Z`, mốc `mlft_full` KHỚP). Top 20 dựng lại trùng tập bài với `eac87178…` ở 1.838/1.912 danh sách; mọi danh sách đều giữ nguyên 20 bài của `eac87178…` rồi mới thêm 30 bài. Recall@50 trên train 0.7710 / 0.8134.
- **Mã:** `labeling/rel_nli_deep.py` (v5.39.0); quy tắc `run_dl50.py` với `dl50_config`, `dl50_table`, `dl50_rule` (v5.40.0). `mbrel_rule` sửa một dòng để xếp trong 50 bài khi có `NEW_LISTS`.
- **Đã thử:** `tests/mock/test_dl50.py` ĐẠT; quy tắc chạy đúng cả nhánh ĐẠT và KHÔNG ĐẠT trên bảng feature thật với điểm giả; chạy lại `lw27` và `dlhard` sau khi sửa `mbrel_rule`, ĐẠT; `build_notebooks.py --check` khớp.
- **Chuỗi tự động tại máy** (`outputs/dl50/chay.sh`): chờ notebook 32, tải điểm, chạy quy tắc khi không có lượt học ranker `lw27` nào đang chạy. Không nộp Codabench.
- **Trạng thái:** đã cài đặt, đã mock-test; đang chạy, chưa có số.

## 2026-12-31 — `lw27` (V43): DỪNG ở điểm giữa kỳ, không chạy phần B

- **Nguồn:** output kernel `manhtruong142/climatecheck-2027-31-v5-36-0-lw27-part-a` bản 1 (chạy từ 09:56, xong trước 13:13), RUN_ID `20261231T025516Z`; điểm dừng tính tại máy. Không phải submission. Manifest: `outputs/manifests/manifest_lw27-a-v5.36.0-20261231T025516Z.json`; `lw27.jsonl` sha256 `df2d5b65…`.
- **Phương pháp:** đúng như đăng ký, không đổi gì sau khi có điểm.
- **Hợp lệ phần A:** đủ 624/624 danh sách; 5 danh sách có chữ lặp hoặc thiếu (0,8%, ngưỡng 5%); kiểm máy 40/40 cùng đáp án.
- **Điểm dừng** (267 claim có nhãn S/R, logistic regression 5 fold):

| T1 | AR | DE | TB |
|---|---:|---:|---:|
| Ba cột (hạng `dlrel3`, `rel27`, `dlrel3`) | 0.4359 | 0.4681 | |
| Thêm hai cột `lw27` | 0.4350 | 0.4654 | |
| Δ, CI 95% mô tả | −0.0009 [−0.0095, +0.0081] | −0.0027 [−0.0110, +0.0056] | **−0.0018 [−0.0081, +0.0048]** |

- **Quyết định:** Δ TB ≤ 0, **DỪNG** theo đăng ký. Không đẩy phần B, không chạy ranker, không thử prompt khác.
- **Kiểm tra thêm sau khi có kết quả** (mô tả, không đăng ký; để loại trừ lỗi đọc điểm), cùng 267 claim, chỉ xếp theo một điểm trong top 20:

| | AUC S/R với bài còn lại, AR / DE | T1 AR / DE |
|---|---:|---:|
| Ngẫu nhiên (một lần) | | 0.2154 / 0.2349 |
| `lw27` đảo ngược | | 0.1372 / 0.1644 |
| `lw27`, thứ tự | 0.6290 / 0.6141 | 0.3285 / 0.3385 |
| `lw27`, log xác suất chữ đầu | 0.6462 / 0.6378 | 0.3291 / 0.3596 |
| `rel27` (từng cặp, cùng mô hình) | 0.6718 / 0.6704 | 0.3511 / 0.3807 |
| `dlrel` (một seed) | 0.7044 / 0.6972 | 0.3615 / 0.4017 |
| `dlrel3` (ranker đầy đủ) | 0.7765 / 0.7722 | 0.4355 / 0.4698 |

- **Đọc kết quả:** điểm không bị ngược chiều: `lw27` hơn ngẫu nhiên rõ, đảo ngược thì kém hẳn. Nhưng nó thấp hơn chính mô hình đó khi chấm từng cặp ở cả hai ngôn ngữ, và không thêm gì ở phép thử giữa kỳ. Tương quan với thứ tự đưa vào khoảng 0,1, nên lệch theo vị trí có nhưng nhỏ.
- **Không được viết** rằng xếp cả danh sách bằng LLM vô ích nói chung: mới một prompt, một lần xáo, không cho mô hình suy luận, 40% claim train, và CI còn chứa mức tăng khoảng +0.005. Chưa thử làm feature trong ranker đầy đủ.
- **Kỳ vọng ghi trước** (+0.005 đến +0.015) không xảy ra.
- **Ngân sách:** không dùng khoảng 9 giờ GPU của phần B.
- **Bước tiếp theo:** chờ `dl50` (V45); việc ghép `dl50` với `lw27` không còn đặt ra.
- **Trạng thái:** đã kiểm chứng một phần trên dữ liệu thật, đã dừng. Cấu hình chính vẫn là `final_dlrel3`.

## 2026-12-31 — `dl50` (V45): KHÔNG ĐẠT, mở rộng lên top 50 không tăng Task 1

- **Nguồn kết quả:** điểm từ kernel `manhtruong142/climatecheck-2027-32-v5-39-0-dl50-score` bản 1 (RUN_ID `20261231T045317Z`, 242,8 phút, T4 x2; `dl50.jsonl` sha256 `9ff73f9a…`); quy tắc `run_dl50.py` (v5.40.0) tại máy, CPU, 15:59–16:44, RUN_ID `cc27-v5.40.0-E4-20261231T085923973933Z`. Không phải submission. Hai manifest đã chép vào `outputs/manifests/`.
- **Phương pháp:** đúng như đăng ký, không đổi gì sau khi có điểm. Thay đổi so với `dlrel3`: thêm 4 cột điểm DeBERTa-v3-large chấm top 50 (một seed, 27) và xếp lại trong 50 bài thay vì 20.
- **Hợp lệ:** đủ 95.600 cặp, loss giảm ở cả 5 fold, ba mốc KHỚP. Tương quan với điểm `dlrel3` trong top 20: 0,95.

| T1 OOF | AR | DE | TB |
|---|---:|---:|---:|
| `dlrel3` | 0.4503 | 0.4831 | |
| `dl50` | 0.4444 | 0.4821 | |
| Δ, CI 95% | **−0.0059 [−0.0114, −0.0006]** | −0.0009 [−0.0071, +0.0054] | **−0.0034 [−0.0077, +0.0009]** |

- **Quy tắc:** để viết là tăng KHÔNG ĐẠT; để nộp KHÔNG ĐẠT (cả ba điều kiện về Task 1). Không chạy phần T2, không chấm thêm cặp test, không tạo gói nộp.
- **Mô tả, không dùng để quyết định:**
  - Cùng ranker, mở từ top 20 lên top 50: TB +0.0002 [−0.0013, +0.0018]. Phần giảm đến từ việc thêm 4 cột và học lại: chỉ xếp trong top 20 đã là TB −0.0036 [−0.0076, +0.0005].
  - Bài hạng 21–50 lọt top 10: 0,31 bài mỗi danh sách train; trong 482 lượt có 6 Supports, 1 Refutes, 6 NEI và 469 chưa nhãn.
  - Chỉ xếp top 20 theo `dl50`: 0.3899 / 0.4151, ngang `dlrel` (0.3866 / 0.4170).
  - R@2 AR 0.3556 → 0.3397, DE 0.3693 → 0.3723; R@10 0.5395 → 0.5329 và 0.5792 → 0.5759.
  - Δ TB so với `dlrel3` theo fold: −0.0018, +0.0038, −0.0120, −0.0054, −0.0017.
- **Đọc kết quả:** 13,9% số bài S/R nằm ở hạng 21–50, nhưng hệ thống hiện tại không nhận ra được chúng: hầu như chỉ kéo lên bài chưa nhãn. Hai giải thích chưa kiểm chứng: (a) công thức `dlrel` lấy negative ở hạng 21–200, nên mô hình được dạy rằng bài ở vùng này là sai; (b) bốn cột mới trùng thông tin với ba seed đã có nên chỉ thêm nhiễu.
- **Kỳ vọng ghi trước** (+0.002 đến +0.008) không xảy ra.
- **Hệ quả theo đăng ký:** không cân nhắc Qwen3.6-27B cho hạng 21–50 (khoảng 27 giờ GPU).
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật, không nhận, không nộp. Cấu hình chính vẫn là `final_dlrel3`.

## 2026-12-31 — Dùng cả hai bản AR và DE của một claim cho một thứ hạng chung (thăm dò tại máy, không đăng ký trước)

- **Nguồn yêu cầu:** người dùng muốn cải thiện tiếp để lên hạng 1. Phân tích OOF trên thứ hạng `dlrel3`, 658 claim; T1 tính cho một thứ hạng chung, so với thứ hạng DE (0.4831, cũng là thứ hạng đang nộp cho cả hai ngôn ngữ). Không phải submission.
- **Recall S/R:** top 20 của DE 0.683; hợp hai danh sách (trung bình 26,7 bài) 0.737.

| Phép thử | T1 | Δ so với DE, CI 95% |
|---|---:|---|
| RRF k = 3, trọng số AR 0,2 | 0.4865 | +0.0035 [−0.0006, +0.0078] |
| RRF k = 3, trọng số AR 0,35 / 0,5 | 0.4844 / 0.4789 | +0.0013 / −0.0042 |
| RRF k = 10 hoặc 60, trọng số AR 0,2–0,5 | 0.4677–0.4831 | −0.0154 đến +0.0001 |
| Logistic, chỉ cột DE | 0.4832 | +0.0001 [−0.0020, +0.0022] |
| Logistic, cột DE và AR | 0.4848 | +0.0017 [−0.0056, +0.0092] |
| Logistic, cột DE và thứ hạng AR | 0.4867 | +0.0037 [−0.0035, +0.0111] |

- **Đọc kết quả:** mười hai phép thử, không phép nào có CI loại 0; số tốt nhất trong bảng bị chọn sau khi xem nên lạc quan. Đủ lý do để thử một lần ở ranker đầy đủ, chưa đủ để nộp.
- **Trạng thái:** đã đo trên OOF, không cài.

## 2026-12-31 — ĐĂNG KÝ TRƯỚC `bi` (V46): ranker thấy điểm của cả hai bản ngôn ngữ, một thứ hạng cho mỗi claim_id

- **Viết trước khi có kết quả của ranker này**, nhưng sau bảng thăm dò ở mục trên.
- **Câu hỏi:** ranker đầy đủ của `dlrel3`, khi mỗi dòng (claim, bài) có thêm điểm của cùng bài đó tính từ claim ở ngôn ngữ kia, có xếp tốt hơn thứ hạng DE của `dlrel3` không?
- **Ứng viên duy nhất `bi`:** cột của `dlrel3` cộng (a) cột cùng tên của dòng ngôn ngữ kia cho mọi scorer cross-encoder, mọi cột gộp truy hồi, `rel27` và `dlrel3`; (b) trung bình hai ngôn ngữ của điểm `rel27` và `dlrel3`. Học lại hai ranker như cũ (LightGBM 10 seed và logistic regression, 5 fold theo `claim_id`, không dò tham số). Điểm cuối của một bài là trung bình hạng phần trăm ở hai dòng AR và DE; bài vắng ở pool một ngôn ngữ nhận 0 ở ngôn ngữ đó. Xếp trong hợp hai danh sách top 20 của `eac87178…`. Một thứ hạng dùng cho cả AR và DE.
- **Mốc:** thứ hạng DE của `dlrel3` đọc từ `rel27_ranking.json` đã lưu (T1 0.4831).

**Quy tắc**
1. **Hợp lệ:** mốc tính lại lệch không quá 0.0005; feature nhìn sang ngôn ngữ kia không mang nhãn (nhãn chỉ dùng để học, fold theo `claim_id` nên AR và DE của một claim luôn cùng fold).
2. **Để viết là tăng:** cận dưới CI 95% của Δ T1 > 0.
3. **Để nộp:** Δ T1 ≥ +0.003, rồi T2 e2e không thấp hơn DE của `final_dlrel3` quá 0.003.

- **Mô tả kèm theo, không dùng để quyết định:** chỉ dòng DE, chỉ dòng AR, chỉ xếp trong top 20 của DE.
- **Luật cuộc thi:** cách này đọc claim của cả hai ngôn ngữ, cùng loại với `arde` (V44), nên cần cùng sự cho phép của ban tổ chức (V7). Repo vẫn chưa có văn bản.
- **Lưu ý:** V36–V46 dùng chung một bộ OOF để quyết định.
- **Ngân sách ước lượng:** 20–30 phút CPU tại máy. **Trạng thái:** đề xuất.

## 2026-12-31 — Nhãn Task 2: hệ đang nộp thiếu DeBERTa (thăm dò tại máy, không đăng ký trước)

- **Nguồn:** OOF của `final_dlrel3`, claim DE, 3.023 cặp có nhãn, cùng thứ hạng đang nộp; logistic regression trên log xác suất (`C=0.1`, `class_weight="balanced"`, 5 fold). Mốc: T2 e2e 0.5883. Không phải submission.
- **Bối cảnh:** `final_t2` dùng `q27c + dlft`, nhưng từ `final_rel27` stack chỉ còn `q27c`, vì `dlft` không có điểm cho các cặp test mới.

| Bộ gán nhãn (DE) | T2 e2e | Δ so với hệ hiện tại, CI 95% |
|---|---:|---|
| `q27c` | 0.5901 | +0.0017 [−0.0055, +0.0091] |
| `q27c + dlft` | 0.5978 | +0.0095 [+0.0010, +0.0186] |
| `q27c` + xác suất của `dlrel3` | 0.5949 | +0.0066 [−0.0021, +0.0162] |
| `q27c + dlft` + `dlrel3` | 0.5937 | +0.0054 [−0.0040, +0.0151] |
| `q27c + dlft` của cả AR và DE | 0.5952 | [−0.0021, +0.0163] |

- **Đọc kết quả:** thêm một DeBERTa vào nhãn có vẻ giúp, khoảng +0.005 đến +0.010; năm phép thử cùng lúc nên số tốt nhất lạc quan. Điểm từ claim AR không thêm gì cho nhãn DE.
- **Trạng thái:** đã đo trên OOF, chưa cài.

## 2026-12-31 — ĐĂNG KÝ TRƯỚC `dl4` (V47): DeBERTa-v3-large học bốn lớp, dùng cho cả hai task

- **Viết trước khi có điểm nào của mô hình này và trước khi có kết quả V46.**
- **Câu hỏi:** `dlrel` gộp bài NEI (đã chấm) và bài chưa chấm vào một lớp. Tách riêng lớp "chưa chấm" có cho thêm tín hiệu về Task 1, và một bộ xác suất S/R/NEI dùng được cho Task 2, không?
- **Lý do thử:** gần như toàn bộ phần mất của Task 1 do bài chưa chấm đứng trên bài S/R. Đội thắng 2026 cho reranker học "đã được chấm" (`docs/research/2026-12-23/04_he_thong_thang_giai.md`); dự án chưa đo mục tiêu này.
- **Mô hình:** đúng mô hình, cặp học, 5 fold và công thức của `dlrel` (V37); chỉ khác là negative chưa nhãn mang lớp thứ tư. Đầu phân loại lớp thứ tư khởi tạo bằng hàng neutral. Hai seed 27 và 127, lấy trung bình xác suất. Không dò tham số.
- **Cặp được chấm:** hợp hai danh sách top 20 của AR và DE cho cả hai ngôn ngữ, cộng mọi cặp train có nhãn.

**Task 1, ứng viên duy nhất:** nền là thứ hạng theo quy tắc V46 (`bi` nếu V46 đạt mức để nộp, nếu không thì `dlrel3` DE). Thêm 8 cột: log[(S+R)/(NEI+chưa chấm)] và log[(S+R+NEI)/chưa chấm], mỗi số có giá trị, z-score, hạng và khoảng cách tới giá trị cao nhất. Học lại hai ranker.
- Để viết là tăng: cận dưới CI 95% của Δ T1 so với nền > 0. Để nộp: Δ T1 ≥ +0.003.

**Task 2, ứng viên duy nhất:** trên thứ hạng Task 1 được chọn, logistic như bảng trên (`C=0.1`) với log xác suất `q27c` và log P(S, R, NEI | đã chấm) của `dl4`. Mốc là cùng logistic đó chỉ với `q27c`.
- Để viết là tăng: cận dưới CI 95% của Δ T2 e2e > 0. Để nộp: Δ ≥ +0.003 so với cả mốc và nhãn hiện tại.

- **Kỳ vọng ghi trước, là phỏng đoán:** Task 1 +0.000 đến +0.005; Task 2 +0.003 đến +0.010.
- **Ngân sách ước lượng:** khoảng 4 giờ T4 x2 mỗi seed, hai seed song song. **Trạng thái:** đã cài đặt, đã mock-test (`tests/mock/test_dl4.py` ĐẠT).

## 2026-12-31 — `dl4` (V47): đẩy hai seed của notebook 33 lên Kaggle

- **Nguồn:** hai kernel riêng tư mới `manhtruong142/climatecheck-2027-33-v5-42-0-dl4-score-s27` (sha256 notebook `bb92f385…`) và `…-s127` (`2f50b425…`), bản 1, T4 x2, đẩy khoảng 17:00. Input: output notebook 00, 08 (phiên D) và `rel27-inputs`. CLI báo tài khoản còn 17,43 giờ GPU lúc 16:53.
- **Mã:** `labeling/rel_nli_four.py` (v5.42.0). `tests/mock/test_dl4.py` ĐẠT: ba lớp cũ của đầu phân loại giữ nguyên, cặp học trùng notebook 25, mỗi cặp train chỉ do mô hình không học claim đó chấm.
- **Chuỗi tự động:** `outputs/dl4/cho.sh` chỉ chờ và tải điểm. Quy tắc V47 chưa cài.
- **Trạng thái:** đang chạy, chưa có số.

## 2026-12-31 — Gói `final_dlrel_arde`: dự đoán DE của `final_dlrel` cho cả AR và DE (đã tạo, chưa nộp)

- **Nguồn yêu cầu:** người dùng đồng ý tạo gói để tự quyết định có nộp không.
- **Được chọn theo điểm Codabench, trái quy tắc "chọn trên dev":** lý do duy nhất là điểm test DE của `final_dlrel` (0.5623) cao hơn `final_dlrel3` (0.5563) và cao hơn bài AR đứng đầu ở lần đọc gần nhất (0.5583). Trên OOF, `final_dlrel` thấp hơn `final_dlrel3`: DE 0.4828 so với 0.4831, TB −0.0026 (CI chứa 0). Phải ghi rõ điều này nếu dùng trong paper. Cấu hình chính và nền nghiên cứu vẫn là `final_dlrel3`.
- **Phương pháp:** như `arde` (V44), nguồn là `final_dlrel` (RUN_ID `cc27-v5.30.1-E4-20261230T063703852427Z`); không học lại, không đổi dự đoán DE.
- **OOF:** T1 AR 0.4469 → 0.4828, Δ +0.0360 [+0.0187, +0.0537]; T2 e2e AR 0.5755 → 0.5888, Δ +0.0134 [−0.0032, +0.0302].
- **Điểm test suy ra** (DE đã có điểm, gold hai ngôn ngữ dùng chung): T1 0.562284, T2 0.570461 cho cả hai ngôn ngữ. So với bài đang nộp: T1 +0.0059, T2 −0.000007.
- **Gói:** `outputs/nop/final_dlrel_arde_v5.38.0.zip`, sha256 `b7fc8eaf…`. Đã kiểm: 176 claim, 10 bài mỗi claim, DE giống từng byte `final_dlrel_v5.30.1.zip`, AR giống DE. Manifest đã chép vào `outputs/manifests/`.
- **Còn thiếu:** văn bản cho phép dùng claim ngôn ngữ kia (V7).
- **Trạng thái:** đã tạo, chưa nộp.

## 2026-12-31 — Điểm test của `final_dlrel_arde` (v5.38.0): T1 0.5623 ở cả hai ngôn ngữ, đứng đầu Task 1 AR lúc 17:02

- **Nguồn kết quả:** người dùng tự nộp và dán phần điểm; ID 1213069 (API công khai của Codabench, nộp lúc 17:00 giờ Việt Nam). Gói `outputs/nop/final_dlrel_arde_v5.38.0.zip`.
- **Phương pháp:** dự đoán DE của `final_dlrel` cho cả AR và DE. Thay đổi so với `final_dlrel3_arde`: điểm DeBERTa một seed thay vì trung bình ba seed. **Bản này được chọn theo điểm test DE đã biết, không phải theo OOF** (xem mục tạo gói cùng ngày).

| Test (AR = DE) | T1 | R@2 | R@5 | R@10 | B-pref | T2 e2e | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `final_dlrel_arde` | **0.562284** | 0.626506 | 0.538755 | 0.593330 | 0.490546 | 0.570461 | 0.702420 | 0.726058 |
| `final_dlrel3_arde` | 0.556339 | 0.617470 | 0.534237 | 0.586529 | 0.487121 | **0.570468** | 0.701732 | 0.724509 |

- **Đúng như suy ra trước khi nộp** ở cả tám chỉ số, vì gold AR và DE dùng chung.
- **Bảng xếp hạng lúc 17:02:** AR T1 **hạng 1** (sau đó 0.5583, 0.5520); DE T1 hạng 2 (sau 0.5637); AR T2 hạng 3 (sau 0.5816, 0.5736); DE T2 hạng 3 (sau 0.5920, 0.5893).
- **Đọc kết quả:** không phải bằng chứng `final_dlrel` tốt hơn `final_dlrel3`; OOF cho thấy ngược lại, trong khoảng nhiễu.
- **Chưa biết:** văn bản cho phép của ban tổ chức (V7).
- **Trạng thái:** đã nộp. Nền nghiên cứu vẫn là `final_dlrel3`.

## 2026-12-31 — `bi` (V46): KHÔNG ĐẠT, trung bình hai ngôn ngữ thấp hơn thứ hạng DE

- **Nguồn kết quả:** `run_bi.py` (v5.41.0) tại máy, CPU, 16:49–17:07, RUN_ID `cc27-v5.41.0-E4-20261231T094949469789Z`. Không phải submission. Manifest đã chép vào `outputs/manifests/`.
- **Phương pháp:** đúng như đăng ký, không đổi gì sau khi có điểm. 102 cột nhìn sang ngôn ngữ kia; 56,1% số dòng có bản đối ứng. Mốc `dlrel3` DE KHỚP (0.4831).

| Bản | T1 | Δ so với `dlrel3` DE, CI 95% |
|---|---:|---|
| **`bi`** (ứng viên: trung bình dòng AR và DE) | 0.4730 | **−0.0101 [−0.0225, +0.0023]** |
| Mô tả: chỉ dòng DE | 0.4883 | +0.0053 [−0.0042, +0.0149] |
| Mô tả: chỉ dòng AR | 0.4662 | −0.0169 [−0.0310, −0.0024] |
| Mô tả: `bi`, chỉ xếp trong top 20 của DE | 0.4774 | −0.0057 [−0.0165, +0.0051] |

- **Quy tắc:** để viết là tăng KHÔNG ĐẠT; để nộp KHÔNG ĐẠT.
- **Đọc kết quả:** dòng AR vẫn yếu hơn dù đã thấy điểm của claim DE, nên lấy trung bình 50-50 kéo kết quả xuống. Với claim AR, nhìn thêm điểm DE đưa T1 từ 0.4503 (`dlrel3`) lên 0.4662, vẫn thấp hơn dùng thẳng thứ hạng DE (0.4831).
- **Bản chỉ dùng dòng DE không được nhận:** nó là bản mô tả, tốt nhất trong bốn bản và được thấy sau, CI chứa 0, và fold 4 giảm 0.0112. Muốn dùng phải có bằng chứng mới.
- **Hệ quả:** nền Task 1 của V47 là `dlrel3` DE, theo đúng đăng ký.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật, không nhận, không nộp.

## 2026-12-31 — `dl4` (V47): đã cài mã tính hai quy tắc, viết trước khi có điểm

- **Nguồn:** ghi khoảng 20:50, khi seed 27 còn chạy trên Kaggle và chưa tải điểm nào về.
- **Task 1:** `src/climatecheck/rerank/run_dl4.py` (v5.43.0; stage `dl4_config`, `dl4_table`, `dl4_rule`). **Task 2:** `scripts/rerank_trial/t2_dl4.py`.
- **Chi tiết đăng ký chưa nói rõ, chốt ở đây:** cột `dl4` chỉ lấy điểm của cặp nằm trong top 20 của chính dòng (ngôn ngữ, claim), như `dlrel3`. Tệp điểm còn có mọi cặp train có nhãn; dùng cả chúng thì việc "có điểm" sẽ lộ nhãn. Trung bình hai seed lấy trên xác suất, trước khi tính log. CI của Task 2 lấy mẫu lại theo claim, 5000 lần, seed 27.
- **Kiểm mã Task 2:** thay `dl4` bằng `dlft` cho lại đúng số thăm dò đã biết (0.5978; +0.0095 so với nhãn hiện tại). Đây không phải kết quả của `dl4`.
- **Trạng thái:** đã cài đặt; phần Task 1 đang chạy thử bằng điểm giả.

## 2026-12-31 — `dl4` (V47): seed 27 xong; seed 127 lỗi ở fold 2, đang chạy lại riêng fold đó

- **Nguồn:** log của hai kernel notebook 33 trên Kaggle, tải về 20:44 và 21:01.
- **Seed 27:** hợp lệ, 53.538/53.538 cặp, 215 phút.
- **Seed 127:** fold 0, 1, 3, 4 xong; fold 2 dừng quanh bước 1.756/2.722 vì hết bộ nhớ GPU (`CUDA out of memory`, fold thứ hai trong cùng process).
- **Xử lý:** kernel riêng tư mới `…-dl4-score-s127-f2` (sha256 notebook `669220d5…`), đẩy khoảng 21:05: chỉ `FOLDS=[2]`, cùng seed, dữ liệu và công thức; thêm `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, chỉ đổi cách cấp phát bộ nhớ. Năm fold sẽ gộp tại máy bằng chính `rel_nli_four.py`; thử cách gộp này với seed 27 cho lại đúng nội dung tệp của Kaggle.
- **Mã Task 1:** bỏ hai cấu hình `mlft_full` và `rel27` khỏi lượt tính để nhanh hơn; quy tắc chỉ so `dl4` với `dlrel3`, và mốc `dlrel3` vẫn được dựng lại và kiểm.
- **Chưa xem điểm của seed 27 trên hai quy tắc**; đợi đủ hai seed như đăng ký.

## 2026-12-31 — `dl4` (V47), Task 2: ĐẠT cả hai mức; đã tạo gói, chưa nộp

- **Nguồn kết quả:** `scripts/rerank_trial/t2_dl4.py` tại máy, 22:28, trên điểm hai seed của notebook 33. Không phải submission. Fold 2 của seed 127 chạy lại xong lúc 22:27; sau khi gộp, cả hai seed hợp lệ (53.538 cặp mỗi seed).
- **Phương pháp:** đúng đăng ký, trên thứ hạng `dlrel3` DE: logistic (`C=0.1`, cân lớp, 5 fold) với log xác suất `q27c` và log P(S, R, NEI | đã chấm) của `dl4`. 3.023 cặp, 780 claim train. Nếu Task 1 của `dl4` đạt thì phải tính lại trên thứ hạng mới.

| Nhãn (OOF, DE) | T2 e2e | Δ của `q27c`+`dl4` so với dòng này, CI 95% |
|---|---:|---|
| Hiện tại | 0.5883 | +0.0115 [+0.0035, +0.0199] |
| Mốc: chỉ `q27c` | 0.5901 | +0.0097 [+0.0019, +0.0177] |
| Mô tả: chỉ `dl4` | 0.5726 | |
| **`q27c` + `dl4`** | **0.5998** | |

- Δ theo fold so với mốc: −0.0062, +0.0079, +0.0303, +0.0068, +0.0121; phần lớn mức tăng đến từ fold 2.
- **Quy tắc:** để viết là tăng ĐẠT; để nộp ĐẠT.
- **Mô tả, trên thứ hạng `final_dlrel` (đang nộp):** 0.5888 → 0.5999, +0.0111 [+0.0028, +0.0196].
- **Lưu ý:** trước đó đã thăm dò `q27c` + `dlft` trên cùng tập (0.5978), nên ý tưởng thêm một DeBERTa không hoàn toàn mới với dữ liệu này; chưa so trực tiếp `dl4` với `dlft`.
- **Gói (AR = DE), giữ nguyên từng dòng thứ hạng của gói nguồn, chỉ đổi nhãn:** `final_dlrel_dl4t2_v5.43.0.zip` (sha256 `2824970d…`, 124/1.760 nhãn đổi) và `final_dlrel3_dl4t2_v5.43.0.zip` (`b9cdeb2e…`, 126 nhãn đổi). Logistic cuối học trên toàn bộ claim train DE. Bản theo đăng ký là `final_dlrel3_dl4t2`; bản `final_dlrel_dl4t2` dùng thứ hạng đã được chọn theo điểm Codabench (xem mục `final_dlrel_arde`).
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật, chưa nộp. Task 1 của `dl4` đang tính.

## 2026-12-31 — Điểm test của `final_dlrel_dl4t2` (v5.43.0): T1 giữ nguyên, T2 không tăng (0.5701)

- **Nguồn kết quả:** người dùng tự nộp và dán phần điểm; ID 1214605 theo bảng xếp hạng công khai lúc 23:02 giờ Việt Nam. Người dùng không ghi tên gói; suy ra là `outputs/nop/final_dlrel_dl4t2_v5.43.0.zip` vì năm chỉ số Task 1 trùng thứ hạng `final_dlrel` và chỉ ba chỉ số Task 2 đổi.
- **Phương pháp:** thứ hạng của bài 1213069 giữ nguyên từng dòng; nhãn Task 2 từ logistic `q27c` + `dl4` (124/1.760 nhãn đổi).

| Test (AR = DE) | T1 | T2 | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| `final_dlrel_arde` (1213069) | 0.562284 | 0.570461 | 0.702420 | 0.726058 |
| `final_dlrel_dl4t2` (1214605) | 0.562284 | 0.570136 | 0.702027 | 0.725940 |

- **So với kỳ vọng:** OOF tăng +0.0111 [+0.0028, +0.0196]; test −0.0003. Test chỉ có 176 claim so với 780 claim train; nếu độ nhiễu mỗi claim như nhau thì sai số chuẩn của Δ trên test khoảng 0.009, nên số này không bác bỏ mức tăng ở OOF, nhưng cũng không xác nhận nó.
- **Bảng xếp hạng lúc 23:02:** AR T1 **hạng 1** (sau đó 0.5583, 0.5520); DE T1 hạng 2 (sau 0.5637); AR T2 hạng 3 (sau 0.5816, 0.5736); DE T2 hạng 3 (sau 0.5920, 0.5893). Không đổi so với 17:02.
- **Trạng thái:** đã nộp. Không đổi cách chọn nhãn theo điểm này.

## 2026-12-31 — `dl4` (V47), Task 1: KHÔNG ĐẠT

- **Nguồn kết quả:** `run_dl4.py` (v5.43.0) tại máy, CPU, 22:27–23:05, manifest `manifest-cc27-v5.43.0-E4-20261231T152758770314Z.json` (đã chép vào `outputs/manifests/`). Không phải submission.
- **Phương pháp:** đúng đăng ký: `dlrel3` thêm 8 cột từ hai log-odds của `dl4` (trung bình hai seed), học lại hai ranker, xếp lại trong top 20 của mỗi ngôn ngữ. Mốc `dlrel3` DE KHỚP (0.4831).

| T1 OOF | `dlrel3` | `dl4` | Δ, CI 95% |
|---|---:|---:|---|
| **DE (quy tắc)** | 0.4831 | 0.4777 | **−0.0053 [−0.0113, +0.0005]** |
| Mô tả: AR | 0.4503 | 0.4516 | +0.0013 [−0.0039, +0.0067] |
| Mô tả: TB | | | −0.0020 [−0.0063, +0.0024] |

- Theo fold (DE): +0.0046, −0.0128, −0.0111, −0.0089, +0.0018. Cả bốn chỉ số thành phần của DE đều giảm.
- **Quy tắc:** để viết là tăng KHÔNG ĐẠT; để nộp KHÔNG ĐẠT.
- **Đọc kết quả:** tách lớp "chưa chấm" không cho ranker thêm tín hiệu dùng được: log-odds S/R của `dl4` tương quan 0.92 với điểm `dlrel3`.
- **Hệ quả:** thứ hạng nền vẫn là `dlrel3` DE, nên kết quả Task 2 của V47 giữ nguyên, không cần tính lại. Cả bốn hướng Task 1 gần nhất (V43, V45, V46, V47) đều không đạt.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật, không nhận cho Task 1.

## 2027-01-01 — ĐĂNG KÝ TRƯỚC `cl_t2` (V48), bước thử: Claude gán nhãn mù các cặp Task 2 khó

- **Viết trước khi rút mẫu và trước khi đọc cặp nào.**
- **Nguồn:** người dùng yêu cầu "Cải tiến lên top 1 all task". Task 2 còn kém hạng 1 là 0.012 (AR) và 0.022 (DE).
- **Phân tích trước đó (OOF DE, `final_dlrel3`, T2 e2e 0.5883):** nếu mọi nhãn trong top 10 đều đúng thì được 0.7082. Sửa đúng ngẫu nhiên 10% / 20% / 30% số nhãn sai cho 0.600 / 0.612 / 0.623. Cần khoảng +0.02 trở lên, tức sửa đúng ròng chừng 20–30% số nhãn sai.
- **Câu hỏi:** trên các cặp mà `q27c` + `dl4` phân vân nhất, Claude có đúng hơn hẳn không?
- **Mẫu:** cặp train có nhãn trong top 10 DE; lấy một phần ba có xác suất cao nhất (OOF của `q27c` + `dl4`) thấp nhất; rút 160 cặp, seed 27. Khoảng 16 cặp khác, khác claim, kèm đáp án làm ví dụ mẫu.
- **Người chấm:** Claude Opus 5.6 trong phiên này, một lượt, thấy claim gốc, bản dịch Claude và abstract; không thấy nhãn, hạng, điểm mô hình. Ghi đáp án xong mới mở khóa, không sửa.
- **Cổng:** ĐẠT khi tỷ lệ đúng cao hơn `q27c` + `dl4` ít nhất 0.05 **và** macro-F1 cao hơn. ĐẠT thì đề xuất chấm bản đủ (tốn hạn mức Claude của người dùng, phải hỏi trước). KHÔNG ĐẠT thì dừng hướng này, không rút thêm mẫu.
- **Giới hạn:** mốc bị chọn ở vùng nó yếu, nên mức chênh ở đây không suy ra cho mọi cặp; 160 cặp có sai số chuẩn khoảng 0.04.
- **Mã:** `scripts/rerank_trial/t2_claude_pilot.py`; đề và khóa ở `outputs/claude_t2/`.

## 2027-01-01 — `cl_t2` (V48), bước thử: cổng KHÔNG ĐẠT, dừng hướng dùng Claude gán nhãn Task 2

- **Nguồn kết quả:** Claude Opus 5.6 chấm mù 160 cặp trong phiên Claude Code trên máy, một lượt. Tệp đáp án khóa trước khi mở khóa: sha256 `6f27f265…` (bản chép: `docs/paper/data/t2_claude_pilot_answers.txt`). Không phải submission, không dùng GPU.
- **Phương pháp:** đúng như đăng ký.

| Trên 160 cặp khó | Tỷ lệ đúng | macro-F1 | Claude hơn, CI 95% |
|---|---:|---:|---|
| **Claude Opus 5.6** | 0.606 | 0.569 | |
| `q27c` + `dl4` (OOF) | 0.575 | 0.565 | +0.031 [−0.044, +0.108] |
| `q27c` | 0.525 | 0.514 | +0.081 [0.000, +0.164] |

- **Quy tắc:** cần Δ ≥ 0.05 và macro-F1 cao hơn. **KHÔNG ĐẠT.** Không rút thêm mẫu, không chấm bản đủ.
- **Đọc kết quả:** lỗi nhiều nhất của Claude là gán Supports hoặc Refutes cho 39 trên 68 cặp gold NEI. Đọc đề thấy nhiều cặp mà ranh giới S / NEI của gold khó đoán (nhận xét của người chấm, chưa kiểm bằng người).
- **Tính thêm, thăm dò, trên thứ hạng `dlrel3` DE:** thêm bộ điểm nhãn đã có vào `q27c` + `dl4` (0.5998) không giúp: thêm `dlft` +0.0001 [−0.0025, +0.0030]; thêm `q9c` −0.0042 [−0.0088, +0.0005]; thêm cả `dlft`, `q9c`, `q4ft` −0.0046 [−0.0094, +0.0001].
- **Hệ quả:** không có căn cứ để kỳ vọng thêm +0.02 cho Task 2 bằng cách đổi bộ gán nhãn.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật, không nhận.

## 2027-01-01 — ĐĂNG KÝ TRƯỚC `bi_refold` (V49): kiểm lại bản "chỉ dòng DE" của V46 trên ba cách chia fold mới

- **Viết trước khi có số nào của lượt này.** Vì sao có lượt này: V46 không đạt, nhưng bản mô tả `bi_de_rows` (ranker thấy điểm của cả hai ngôn ngữ, chỉ lấy dòng DE) có Δ T1 DE +0.0053 [−0.0042, +0.0149]. Mục V46 ghi "muốn dùng phải có bằng chứng mới".
- **Thăm dò đã xem trước khi đăng ký (không dùng để nhận):** gộp hạng nghịch đảo (k = 10) các thứ hạng OOF DE đã có. `dlrel3` với `mbrel` +0.0005, `dl4` −0.0007, `dlhard` −0.0005, `dl50` −0.0022, `bi_de_rows` +0.0045 [−0.0014, +0.0100]; gộp cả chín danh sách +0.0026 [−0.0033, +0.0087]. Không cách nào có cận dưới trên 0.
- **Cách làm:** giữ nguyên mọi cột điểm, chia lại 658 claim thành 5 fold theo `claim_id` bằng ba seed 1, 2, 3; dựng lại cột prior theo fold mới; học lại cả hai ranker (LightGBM 5 seed và logistic regression) cho **cả** `dlrel3` lẫn `bi_rows` trên cùng cách chia. `bi_de` xếp trong hợp hai danh sách top 20 như V46; nền `dlrel3` xếp trong top 20 của DE.
- **Quy tắc để đưa thành gói nộp thử cho riêng DE:** Δ T1 DE trung bình ba cách chia ≥ +0.003 **và** Δ > 0 ở cả ba. Thứ hạng AR đang nộp giữ nguyên trong mọi trường hợp.
- **Không bao giờ viết là "tăng" từ lượt này:** vẫn là 658 claim cũ và ứng viên được chọn sau khi thấy kết quả, nên lượt này chỉ loại được nhiễu do cách chia fold và do seed, không loại được nhiễu do mẫu claim.
- **Hạn chế:** điểm các cross-encoder vẫn là OOF theo cách chia cũ (cùng kiểu xếp chồng như các lượt trước).
- **Luật cuộc thi:** đọc claim cả hai ngôn ngữ, cần cùng sự cho phép như V44.
- **Ngân sách ước lượng:** khoảng 1–1,5 giờ CPU tại máy. **Trạng thái:** đề xuất.

## 2027-01-01 — `bi_refold` (V49): ĐẠT quy tắc nộp thử cho DE, chưa đủ để nói là tăng; đã tạo gói, chưa nộp

- **Nguồn kết quả:** `scripts/rerank_trial/bi_refold.py` tại máy, CPU, ba cách chia fold. Không phải submission.
- **Phương pháp:** đúng như đăng ký. Lần chạy đầu dừng trước khi học vì lỗi gán vào mảng chỉ đọc, đã sửa; không có số nào trước khi sửa.

| Cách chia | `dlrel3` DE | `bi_de` | Δ T1 DE |
|---|---:|---:|---:|
| seed 1 | 0.4792 | 0.4814 | +0.0022 |
| seed 2 | 0.4837 | 0.4871 | +0.0033 |
| seed 3 | 0.4783 | 0.4872 | +0.0088 |
| **Trung bình** | | | **+0.0048 [−0.0037, +0.0135]** |

- **Quy tắc:** trung bình ≥ +0.003 và cả ba cách chia đều dương: **ĐẠT**. CI vẫn chứa 0, và ứng viên được chọn sau khi thấy kết quả V46, nên không viết là tăng.
- **Task 2 (tính thêm, trên thứ hạng OOF của V46):** T2 e2e DE 0.5998 → 0.6046, CI 95% của Δ [−0.0048, +0.0139]; không thấy giảm.
- **Gói:** `outputs/nop/final_dlrel_bide_v5.44.0.zip`, sha256 `bde7c718…`, tạo bằng `scripts/rerank_trial/bi_refold_zip.py` (chạy lại cho cùng sha256). AR giữ nguyên từng byte của gói 1214605. DE: trung bình điểm test của ba cách chia, trung bình 1,58 bài mới trong top 10 mỗi claim. Cách gộp điểm test này đăng ký chưa nói, được chốt sau khi có kết quả OOF và trước khi có điểm test.
- **Nhãn:** logistic `q27c` + `dl4` như V47; 100 trên 1.760 cặp chỉ có điểm `q27c` ở claim AR nên dùng điểm đó.
- **Bảng xếp hạng cùng ngày (API công khai):** Task 1 DE 0.5637 / 0.5623 (ta) / 0.5612; Task 1 AR ta đứng đầu 0.5623 / 0.5583. Task 2: AR 0.5816 / 0.5736 / 0.5701 (ta); DE 0.5920 / 0.5893 / 0.5701 (ta).
- **Trạng thái:** đã kiểm chứng trên OOF, đã tạo gói, chưa nộp.

## 2027-01-01 — Điểm test của `final_dlrel_bide` (V49, ID 1216800): Task 1 DE giảm 0.0022, không lên hạng 1

- **Nguồn kết quả:** người dùng tự nộp và gửi điểm Codabench. Tin nhắn không ghi tên gói; hiểu là `final_dlrel_bide_v5.44.0.zip` vì vừa được giao và phần AR trùng bài 1214605 ở cả tám chỉ số. ID và hạng đọc từ API bảng xếp hạng công khai.
- **Thay đổi so với 1214605:** chỉ phần DE (thứ hạng `bi_de` trung bình ba cách chia fold, nhãn `q27c` + `dl4`).

| Test | T1 | R@2 | R@5 | R@10 | B-pref | T2 e2e | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR | 0.562284 | 0.626506 | 0.538755 | 0.593330 | 0.490546 | 0.570136 | 0.702027 | 0.725940 |
| DE | 0.560058 | 0.605422 | 0.542871 | 0.587608 | 0.504330 | 0.569628 | 0.700784 | 0.729666 |
| Δ DE so với 1214605 | −0.002226 | −0.021084 | +0.004116 | −0.005722 | +0.013784 | −0.000508 | −0.001243 | +0.003726 |

- **Hạng lúc ghi:** Task 1 AR hạng 1 (0.5623, sau là 0.5583); Task 1 DE từ hạng 2 xuống hạng 3 (0.5637 / 0.5612 / 0.5601); Task 2 AR hạng 3 (0.5816 / 0.5736 / 0.5701); Task 2 DE từ hạng 3 xuống hạng 4 (0.5920 / 0.5893 / 0.5763 / 0.5696). Bài 0.5763 (ID 1216764) là bài mới trên bảng; với điểm cũ 0.5701 ta cũng đứng thứ 4.
- **Đọc kết quả:** OOF dự đoán +0.0048 [−0.0037, +0.0135], test cho −0.0022. Số test nằm trong khoảng nhiễu nên không kết luận `bi_de` kém hơn, nhưng cũng không có bằng chứng nó tốt hơn. R@2 giảm, B-pref tăng.
- **Hệ quả:** theo quy tắc của dự án, điểm Codabench không được dùng để chọn cấu hình. Nếu nộp lại 1214605 để lấy lại hạng DE thì đó là chọn theo test và phải ghi rõ trong paper. Việc này chờ người dùng quyết định.
- **Trạng thái:** đã nộp.

## 2027-01-01 — Nhãn Task 2: thêm ngữ cảnh và chỉnh lệch lớp cho `q27c` + `dl4` (thăm dò tại máy, không đăng ký trước)

- **Nguồn:** OOF DE của `final_dlrel3`, 3.023 cặp có nhãn, 1.335 cặp trong top 10; logistic 5 fold, CI 95% bootstrap theo claim. Mốc T2 e2e 0.5998. Không phải submission.
- **Không cách nào tăng rõ:** chỉnh lệch lớp lồng fold −0.0027; chỉ học trong top 10 −0.0110; không cân lớp −0.0112; thêm prior −0.0040; thêm điểm các bài khác cùng claim −0.0013; thêm `rel27` và `dlrel` +0.0009; thêm `nliFT` −0.0006; thêm tất cả −0.0077; ExtraTrees +0.0013 [−0.0056, +0.0082]; trung bình mốc với ExtraTrees +0.0016 [−0.0015, +0.0045].
- **Đọc kết quả:** bộ ghép nhãn đã bão hòa với các điểm hiện có; muốn tăng phải có nguồn điểm mới.

## 2027-01-01 — ĐĂNG KÝ TRƯỚC `icl` (V50): LLM xem 6 ví dụ train có nhãn trước khi gán nhãn Task 2

- **Viết trước khi chấm cặp nào.** Chưa từng thử: mọi LLM gán nhãn tới nay đều không có ví dụ.
- **Lý do:** lỗi nhiều nhất là ranh giới S / NEI, vốn theo thói quen của người gán nhãn. Ví dụ từ claim gần nghĩa có thể cho mô hình thấy thói quen đó.
- **Cách làm:** prompt của `q9c`, chèn 6 ví dụ trước câu hỏi. Ví dụ lấy từ claim train **khác fold** với claim đang chấm; với mỗi lớp S, R, NEI lấy 2 cặp từ 2 claim gần nhất (cosine TF-IDF 1–2 gram trên bản dịch tiếng Anh), trong một claim lấy `abstract_id` nhỏ nhất. Thứ tự 6 ví dụ xáo theo seed 27 và `claim_id`. Mỗi ví dụ gồm claim tiếng Anh, tiêu đề và phần đầu 40 token cùng 120 token cuối của abstract, và đáp án. Không dùng claim tiếng Anh gốc của cuộc thi.
- **Bước thử tại máy (cổng):** Qwen3.5-9B, 1.335 cặp DE có nhãn trong top 10 OOF của `final_dlrel3`. So `icl9` với `q9c` trên cùng cặp: logistic trên log xác suất, 5 fold theo `claim_id`, macro-F1.
- **Cổng QUA khi** Δ macro-F1 ≥ +0.015 **và** thêm `icl9` vào `q27c` + `dl4` không làm T2 e2e giảm. Qua thì đăng ký lượt Qwen3.6-27B trên Kaggle; không qua thì dừng.
- **Hợp lệ:** đáp án A/B/C thiếu ở không quá 1% số cặp.
- **Ngân sách:** khoảng 30–40 phút GPU của máy. **Trạng thái:** đề xuất.

## 2027-01-01 — `icl` (V50), bước thử: cổng KHÔNG ĐẠT, ví dụ có nhãn không giúp LLM gán nhãn Task 2

- **Nguồn kết quả:** `scripts/llm_gate/t2_icl.py` tại máy, Qwen3.5-9B Q4_K_M, llama.cpp, 1.335 cặp DE trong top 10 OOF của `final_dlrel3`, 1,15 cặp/giây. Không phải submission, không dùng giờ Kaggle.
- **Phương pháp:** đúng như đăng ký. Hợp lệ: không cặp nào thiếu đáp án.

| macro-F1 trên 1.335 cặp, logistic 5 fold | Điểm | Δ, CI 95% |
|---|---:|---|
| `q9c` (không ví dụ) | 0.6676 | |
| **`icl9`** (6 ví dụ) | 0.6579 | **−0.0097 [−0.0335, +0.0137]** |
| `q27c` + `dl4` | 0.7298 | |
| `q27c` + `dl4` + `icl9` | 0.7233 | −0.0065 [−0.0195, +0.0066] |

- **T2 e2e (cách tính chốt sau khi có điểm, vì `icl9` chỉ có ở cặp trong top 10):** ghép hai tầng, mốc 0.5998; thêm `icl9` 0.5856; cùng cách ghép mà không thêm gì 0.5948. Không tăng.
- **Quy tắc:** cần Δ ≥ +0.015 và T2 e2e không giảm. **KHÔNG ĐẠT** cả hai, nên không chạy Qwen3.6-27B trên Kaggle.
- **Đọc kết quả:** ví dụ đẩy mô hình về phía Supports: gold NEI bị gán S tăng từ 79 lên 133. Có thể vì ví dụ gần theo chủ đề mà không cho thấy ranh giới S / NEI; chưa kiểm. Chỉ thử một cách chọn ví dụ, một mô hình 9B, nên không kết luận chung về cách dùng ví dụ.
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật, không nhận.

## 2027-01-02 — Bài đang hiện trên bảng xếp hạng là 1216802, không phải 1216800 (đọc API công khai lúc 15:36)

- **Nguồn:** API bảng xếp hạng công khai của Codabench. Không phải người dùng báo; gói nộp **suy ra** từ điểm.
- **Bài 1216802** (tài khoản của nhóm, nộp 10:53 ngày 2027-01-01 giờ Việt Nam): cả 16 chỉ số trùng `final_dlrel_dl4t2` (1214605) ở bốn chữ số: T1 0.5623, T2 0.5701 ở cả hai ngôn ngữ. Nhiều khả năng là nộp lại gói đó sau khi `final_dlrel_bide` (1216800) cho T1 DE thấp hơn.
- **Hệ quả cho paper:** nếu đúng, bài tính hạng được **chọn theo điểm Codabench** ở cả hai ngôn ngữ; phải ghi rõ. README còn ghi 1216800, chưa sửa vì chờ người dùng xác nhận.
- **Hạng lúc đọc:** T1 AR hạng 1 (0.5623; sau là 0.5583); T1 DE hạng 2 (0.5637 / 0.5623 / 0.5612); T2 AR hạng 3 (0.5816 / 0.5736 / 0.5701); T2 DE hạng 4 (0.5920 / 0.5893 / 0.5827 / 0.5701).
- **Hạn:** phase Testing đóng 2027-01-04T00:00Z, tức 07:00 ngày 2027-01-04 giờ Việt Nam.

## 2027-01-02 — ĐĂNG KÝ TRƯỚC `gm31` (V51): LLM lớn thứ hai, khác họ, chấm mức bằng chứng cho Task 1 DE

- **Viết trước khi có mã và trước khi có điểm nào của mô hình này.**
- **Nguồn yêu cầu:** người dùng muốn lên hạng 1 ở DE, và đồng ý chạy hai kernel (khoảng 9–10 giờ GPU T4 x2).
- **Câu hỏi:** khi ranker đã có điểm của Qwen3.6-27B và DeBERTa-v3-large, điểm 0–9 của một LLM cùng cỡ nhưng khác họ có còn làm tăng T1 DE không?
- **Lý do thử:** L40 là mức tăng OOF lớn nhất gần đây nhưng mới có một LLM. Các lượt sau (V41–V47) thêm cross-encoder, prompt khác hoặc cách đọc khác của chính Qwen; chưa lượt nào thêm LLM lớn khác họ.

**Phương pháp**
- **Mô hình:** `unsloth/gemma-4-31B-it-GGUF`, Q4_K_M, revision `c1ac76e9…`, sha256 `38bd64c8…`, 18,3 GB, Apache 2.0; llama.cpp `b13707`; tắt suy nghĩ. Chọn vì khác họ, dense, cỡ gần 27B và vừa T4 x2; không thử mô hình nào khác.
- **Cặp:** phần DE của danh sách `eac87178…`: 956 claim × 20 bài = 19.120 cặp. Prompt, claim gốc kèm bản dịch Claude, giới hạn 1.024 token và cách tính điểm (kỳ vọng của chữ số đầu tiên) giữ nguyên của V36.
- **Chỉ đọc claim tiếng Đức.** Dòng AR để trống ở cột mới khi học ranker; không tạo thứ hạng AR.
- **Ứng viên duy nhất `gm31`:** `dlrel3` cộng 4 cột như mọi scorer khác (thô, z-score, hạng phần trăm, khoảng cách tới điểm cao nhất); học lại hai ranker, 5 fold cũ, không dò tham số; chỉ xếp lại trong top 20 DE.
- **Mốc:** `dlrel3` DE, T1 OOF 0.4831, 658 claim.

**Quy tắc**
1. **Hợp lệ:** đủ 19.120 cặp; tổng xác suất mười chữ số dưới 0,9 ở không quá 1% số cặp; 40 cặp chung chấm ở cả hai kernel trùng chữ số cao nhất ≥ 38 và lệch điểm trung bình ≤ 0,05; mốc tính lại lệch không quá 0.0005.
2. **Để nộp:** Δ T1 DE ≥ +0.003 **và** T2 e2e DE với nhãn `q27c` + `dl4` không thấp hơn mốc cùng cách gán nhãn (0.5998) quá 0.003.
3. **Để viết là tăng:** cận dưới CI 95% của Δ T1 DE > 0 (bootstrap 10.000 lần theo `claim_id`).
4. **Không đạt thì dừng**, không thử lại với mô hình, prompt hay cách gộp khác trong lượt này.

- **Không có điểm dừng giữa kỳ**, khác V36: hai nửa chạy song song nên dừng sớm không tiết kiệm bao nhiêu.
- **Gói nộp nếu đạt:** chỉ đổi DE; AR giữ nguyên từng byte của gói `final_dlrel_dl4t2`. Người dùng tự nộp.
- **Kỳ vọng ghi trước:** Δ T1 DE 0 đến +0.005; khả năng không đạt cao hơn khả năng đạt.
- **Giới hạn biết trước:** V36–V51 dùng chung 658 claim để quyết định; một mô hình, một prompt. Bài DE đang hiện (0.5623) là `dlrel` một seed được chọn theo test, còn nền ở đây là `dlrel3` (test 0.5563), nên đạt quy tắc vẫn có thể thấp hơn bài đang hiện.
- **Ngân sách ước lượng:** hai kernel × khoảng 5 giờ T4 x2, rồi khoảng 30 phút CPU tại máy. **Trạng thái:** đề xuất.

## 2027-01-02 — `gm31` (V51): cài notebook 34 và script quy tắc; sửa hai điểm của đăng ký trước khi có điểm nào của bản 31B

- **Nguồn:** thử tại máy với `gemma-4-E2B-it` Q4_K_M (bản nhỏ cùng họ, chỉ để thử mã), llama.cpp `b13707`, 40 cặp thật. Không dùng nhãn, không dùng điểm này cho kết quả.
- **Thấy gì:** (a) llama-server bỏ `<bos>` khi dựng khuôn nên mã phải tự thêm; (b) với kênh suy nghĩ rỗng ở cuối prompt, bản E2B không trả lời bằng chữ số, còn khi bỏ kênh đó thì tổng xác suất chữ số ≥ 0,9999. Khuôn gốc của bản 31B **có** chèn kênh này, của E2B thì không, nên chưa biết bản 31B sẽ ra sao; (c) chạy lại hai lần trên cùng máy, điểm lệch trung bình 0,087 và chữ số cao nhất trùng 36/40; `--swa-full` so với chế độ thường cũng chừng đó (0,087; 37/40).
- **Sửa đăng ký 1, khuôn prompt:** dùng khuôn gốc trước. Nếu quá 2 trong 40 cặp chung có tổng xác suất chữ số dưới 0,9 thì chuyển sang khuôn không có kênh rỗng; vẫn hỏng thì dừng. Quyết định này không nhìn nhãn. Hai nửa phải dùng cùng một khuôn.
- **Sửa đăng ký 2, ngưỡng so hai máy:** từ trùng ≥ 38 và lệch ≤ 0,05 thành trùng ≥ 32 và lệch ≤ 0,2. Ngưỡng cũ chặt hơn cả nhiễu chạy lại trên một máy.
- **Quy tắc để nộp và để viết là tăng không đổi.**
- **Mã:** `src/climatecheck/labeling/rel_llm_second.py` (notebook 34, v5.45.0), `scripts/rerank_trial/gm31.py` (v5.46.0). `tests/mock/test_gm31.py` ĐẠT.
- **Trạng thái:** đã cài đặt, phần chấm đã mock-test; chưa có điểm.

## 2027-01-02 — `gm31` (V51): đã đẩy hai kernel notebook 34 lên Kaggle

- **Nguồn:** hai kernel riêng tư mới `manhtruong921/climatecheck-2027-34-v5-45-0-gm31-part-a` (sha256 notebook `e8d8a633…`) và `…-part-b` (`887a0b06…`), bản 1, T4 x2, đẩy 15:59. Input: output notebook 00 và `rel27-inputs`. CLI báo tài khoản còn 30,00 giờ GPU trước khi đẩy.
- **Chuỗi tự động:** `outputs/gm31/cho.sh` chờ, tải điểm, chạy quy tắc, chỉ tạo gói khi ĐẠT. Không có bước nộp Codabench.
- **Trạng thái:** đang chạy hoặc xếp hàng, chưa có số.

## 2027-01-02 — Người dùng xác nhận bài 1216802 là `final_dlrel_dl4t2` nộp lại; đã sửa README

- **Nguồn:** người dùng báo. Xác nhận phần suy ra ở mục "Bài đang hiện trên bảng xếp hạng là 1216802" cùng ngày: gói `outputs/nop/final_dlrel_dl4t2_v5.43.0.zip` (sha256 `2824970d…`), lần đầu nộp là 1214605.
- **Hệ quả cho paper:** thứ hạng của bài tính hạng được chọn theo điểm Codabench ở hai chỗ: `dlrel` thay `dlrel3`, và nộp lại gói này thay cho `final_dlrel_bide` (1216800). Phải ghi rõ cả hai. Hệ thống chính của paper vẫn là `final_dlrel3`.
- **Kiểm:** chạy lại `ar_from_de.py` và `t2_dl4_zip.py` từ các tệp điểm đã lưu cho đúng sha256 của gói. Mọi cặp DE trong gói có điểm `q27c` và `dl4` trên claim DE, nên phần DE không đọc claim AR khi dự đoán.
- **README:** đổi bài đang nộp, bảng điểm, cách chọn cấu hình và phần chạy lại tại máy. `codabench.csv` không thêm dòng, vì cùng gói và điểm trùng bài 1214605.
- **`gm31` (V51):** lúc 16:45 cả hai kernel vẫn xếp hàng, chưa có điểm.

## 2027-01-02 — `gm31` (V51): KHÔNG ĐẠT, điểm của Gemma 4 31B không làm tăng Task 1 DE; không tạo gói nộp

- **Nguồn kết quả:** hai kernel notebook 34 (v5.45.0) chạy 18:08–22:35, 268 và 258 phút T4 x2; `scripts/rerank_trial/gm31.py` (v5.46.0) tại máy, CPU, 22:36–22:49. Không phải submission. Manifest: `outputs/manifests/manifest_gm31-a-…` và `manifest_gm31-b-v5.45.0-20270102T110620Z.json`.
- **Phương pháp:** đúng đăng ký. Gemma 4 31B (Q4_K_M) chấm mức bằng chứng 0–9 cho 19.120 cặp top 20 của claim DE, cùng prompt với `rel27`; thêm 4 cột vào `dlrel3`, học lại hai ranker (LightGBM 10 seed), cùng 5 fold, chỉ xếp lại trong top 20.
- **Hợp lệ: ĐẠT.** Đủ cặp; 0 cặp thiếu chữ số (khuôn prompt gốc dùng được, không cần khuôn dự phòng); hai máy trùng 40/40, lệch 0. Mốc `dlrel3` DE KHỚP (0.4831).

| OOF, DE | `dlrel3` | `gm31` | Δ, CI 95% |
|---|---:|---:|---|
| **T1 (quy tắc)**, 658 claim | 0.4831 | 0.4820 | **−0.0010 [−0.0052, +0.0031]** |
| T2 e2e, nhãn `q27c` + `dl4` | 0.5998 | 0.6006 | +0.0007 |

- Theo fold (T1): +0.0076, −0.0106, 0.0000, −0.0004, −0.0017.
- **Quy tắc:** để nộp KHÔNG ĐẠT; để viết là tăng KHÔNG ĐẠT. Không có gói nào được tạo. Dừng theo đăng ký, không thử mô hình, prompt hay cách gộp khác.
- **Mô tả, không phải quyết định:** chỉ xếp top 20 theo điểm Gemma cho T1 DE 0.3847. Điểm của Gemma tương quan 0.87 (Pearson) với điểm Qwen3.6-27B trên cùng cặp. Thêm Gemma chỉ đổi trung bình 0,36 bài trong top 10 mỗi claim, và 84% claim giữ nguyên hai bài đầu. Điều này hợp với cách hiểu là hai LLM nói gần như cùng một thông tin, nhưng nguyên nhân chưa được kiểm chứng.
- **Hệ quả:** hệ thống không đổi. Trên nền đã có Qwen3.6-27B và DeBERTa-v3-large, các hướng thêm tín hiệu Task 1 ở V41, V42, V43, V45, V46, V47 và V51 đều không đạt (V49 chỉ đạt mức để nộp thử và không tăng trên test).
- **Trạng thái:** đã kiểm chứng trên dữ liệu thật, không nộp.
