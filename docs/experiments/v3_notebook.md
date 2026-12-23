# Notebook thí nghiệm v3: score store + LTR

- **Notebook:** [`notebooks/archive/climatecheck-2027-v3.ipynb`](../../notebooks/archive/climatecheck-2027-v3.ipynb) (v3.0.0).
- **Mã nguồn và mock-test:** [`notebooks/archive/v3_src/`](../../notebooks/archive/v3_src/README.md). Notebook được build từ thư mục này, nên muốn sửa thì sửa file nguồn rồi chạy `python notebooks/archive/v3_src/build.py`.
- **Thiết kế:** [`docs/pipeline/2027/v3_structural_proposal.md`](../pipeline/2027/v3_structural_proposal.md).
- **Trạng thái (11-12-2026):** đã cài đặt, đã mock-test. **Chưa chạy trên dữ liệu thật, chưa nộp.**
- **Trạng thái (12-12-2026):** phiên 1 đã chạy trên dữ liệu thật; 8 thí nghiệm đã nộp (xem `PROGRESS.md`, mục 12-12-2026). Phiên 2 chưa chạy.
- **Trạng thái (14-12-2026):** phiên 2 dừng vì hết 11 giờ: `CACHE_IMPORT` trỏ vào thư mục output gốc nên cache phiên 1 không được nhận và mọi scorer bị chấm lại. Đã sửa: `CACHE_IMPORT` nhận cả thư mục output gốc lẫn `.../cc27-cache` (xem `PROGRESS.md`, mục 14-12-2026).
- **Trạng thái (16-12-2026):** phiên 3 (view `nllb13`) chạy xong qua hai lần chạy nối cache; 12 thí nghiệm đã có OOF và ZIP, chưa nộp. `01_config` đã đổi thành `VIEWS = ["nllb13"]` và đủ 12 thí nghiệm (xem `PROGRESS.md`, mục 16-12-2026).
- Không đụng tới hai mốc đối chứng V2.0.0 (1093128) và V2.1.0-baseline (1094812).

## 1. Cách chạy

Chạy trên Kaggle với GPU T4×2 và Internet bật, bằng **Run All**. Mọi tham số chỉnh trong ô `01_config`.

| Phiên | Thay đổi trong `01_config` | Phần được tính |
|---|---|---|
| 1 | Giữ nguyên. Có thể gắn output `cc27-cache` của notebook ablation v2.2 vào `CACHE_IMPORT` để dùng lại bản dịch, BM25 và vector corpus | Pool cho mọi claim train + test; `bge0`, `minilm`, `qwen4`, `nli0`; 9 thí nghiệm |
| 2 | `CACHE_IMPORT` = output phiên 1 (thư mục gốc hoặc `.../cc27-cache`); thêm `"rrf_ft_qwen", "ltr_ft", "ltr_ft_nliFT"` vào `RUN_EXPERIMENTS` | Chỉ fine-tune OOF (`bgeft`, `nliFT`); các scorer khác lấy từ cache |
| 3 (tùy chọn) | Thêm `"nllb13"` hoặc `"llm_kw"` vào `VIEWS` | Pool thay đổi, nên mọi scorer chấm lại |

- Cache ghi theo shard 32 claim trong `/kaggle/working/cc27-cache`. Khi chạy quá `TIME_BUDGET_HOURS` (11 giờ), pipeline dừng sạch và **không báo lỗi**, để bản Save Version vẫn lưu được cache. Phiên sau gắn output đó vào `CACHE_IMPORT` rồi chạy tiếp.
- Muốn thêm thí nghiệm chỉ dùng cột đã có (đổi feature, label, ranker), chỉ cần thêm một mục vào `EXPERIMENTS`. Phần GPU sẽ được bỏ qua.

## 2. Các thí nghiệm có sẵn

| Tên | Ranker | Nội dung | Phiên |
|---|---|---|---|
| `rrf_v2` | RRF | Xấp xỉ ensemble v2.1.0 (BGE zero-shot, trọng số mặc định) | 1 |
| `rrf_v2_qwen` | RRF | Như trên, cộng Qwen-4B top 60 với trọng số 0.35 (xấp xỉ `qwen4`, 1097284). **Mốc so sánh** | 1 |
| `ltr_base` | LightGBM | retrieval + `bge0` + `minilm` | 1 |
| `ltr_qwen` | LightGBM | + `qwen` | 1 |
| `ltr_all` | LightGBM | + `meta` + `nli` | 1 |
| `ltr_all_SR` / `ltr_all_B` | LightGBM | Như `ltr_all`, đổi cách gán nhãn (S/R nhị phân / mọi cặp có annotation là relevant) | 1 |
| `ltr_no_ret` | LightGBM | `ltr_all` bỏ feature truy hồi | 1 |
| `logreg_all` | Logistic regression | Feature như `ltr_all` | 1 |
| `rrf_ft_qwen` | RRF | Thay BGE zero-shot bằng BGE fine-tune OOF | 2 |
| `ltr_ft` | LightGBM | `ltr_all` + `bgeft` | 2 |
| `ltr_ft_nliFT` | LightGBM | `ltr_ft` + `nliFT`; Task 2 dùng NLI fine-tune | 2 |

**Lưu ý:** `rrf_v2` và `rrf_v2_qwen` chỉ **xấp xỉ** v2. v2 fine-tune BGE, chọn trọng số trên dev và có bước rerank bằng NLI; các mốc RRF này thì không. Vì vậy không so điểm OOF của chúng với 0.3742 / 0.3911 trên Codabench.

## 3. Đầu ra

- `/kaggle/working/submissions/submission-cc27-v3.0.0-<thí nghiệm>-<thời điểm>.zip`: mỗi thí nghiệm một ZIP, schema giống v2.
- `/kaggle/working/submissions/manifest-<RUN_ID>.json`: cấu hình, model và revision, recall của pool và cascade, OOF Task 1 (scheme A và B), Task 2 end-to-end, paired bootstrap so với mốc, feature importance, điểm từng claim, thời gian từng stage.
- `/kaggle/working/v3_store/features.parquet`: bảng feature (không có văn bản claim) để phân tích offline.
- Cuối log có bảng tóm tắt. Dấu `*` nghĩa là khoảng tin cậy 90% của mức tăng so với `REFERENCE` nằm trên 0.

**Quy tắc chọn:** chọn theo OOF trên train. Không chọn theo Codabench. Điểm Task 2 trên train hơi lạc quan vì window weight và neutral bias được hiệu chỉnh trên chính các cặp đó.

## 4. Mock-test đã làm

Mock-test chạy trên CPU với dữ liệu tổng hợp (3,000 abstract; 60 claim train và 12 claim test mỗi ngôn ngữ) và model ngẫu nhiên tí hon có cùng kiến trúc lớp (BERT cho cross-encoder/NLI/dense, Qwen2 cho reranker/LLM). Mã dùng là chính các stage trong notebook, chạy qua đúng runner của notebook. Lệnh chạy lại ở [`notebooks/archive/v3_src/README.md`](../../notebooks/archive/v3_src/README.md).

| Kiểm tra | Kết quả |
|---|---|
| Chạy hết 12 stage với `VIEWS=["nllb600","llm_kw"]` và cả 12 thí nghiệm | Qua; xuất 12 ZIP, mỗi file 10 dòng mỗi claim |
| Chạy lại trên cùng cache | Không shard nào bị chấm lại; kết quả giống lần trước |
| Hết ngân sách thời gian | Dừng sạch, exit code 3, ô cuối không báo lỗi |
| Phiên 1, sau đó phiên 2 với `CACHE_IMPORT` | Phiên 2 chỉ tính `bgeft` / `nliFT` (và phần NLI bổ sung cho top 10) |
| State fine-tune được nạp khi chấm | Có: điểm `bgeft` / `nliFT` khác điểm zero-shot |
| Tỷ lệ thiếu của cột scorer giữa train và test | Bằng nhau. Có kiểm tra tự động trong `09_features` |

**Lỗi tìm thấy và đã sửa trong mock-test:** NLI chấm mọi cặp train có annotation (để hiệu chỉnh Task 2). Bản đầu đưa các điểm này vào feature, nên việc "có điểm NLI" làm lộ cặp nào có annotation; OOF T1 của `ltr_all` tăng giả từ 0.12 lên 0.20. Sau khi sửa, mọi feature của scorer chỉ lấy ở top-N của cascade, theo cùng một quy tắc cho train và test.

**Chưa kiểm chứng:**

- Toàn bộ đường GPU: fp16, hai fold huấn luyện song song trên hai T4, bộ nhớ của Qwen-4B và BGE khi fine-tune.
- Model dịch NLLB (trong mock, bước dịch được thay bằng cache). Mã dịch giống v2 đã chạy trên Kaggle.
- Chất lượng của prompt LLM (`llm_tr`, `llm_kw`) với Qwen2.5-3B-Instruct thật.
- Dừng vì hết ngân sách khi đang chấm dở một scorer. Đường này dùng cùng cơ chế với lần dừng đã test, nhưng chưa chạy thử.

## 5. Ước lượng chi phí (chưa đo)

Với 780 claim train và 176 claim test mỗi ngôn ngữ (1,912 claim), `POOL_K=280`:

| Scorer | Số cặp | Ghi chú |
|---|---|---|
| `bge0` (2 view) | ≈1.07 triệu | Gấp khoảng 3 lần lượng v2 chấm (test + dev) |
| `minilm` | ≈0.54 triệu | Nhanh |
| `qwen4` | ≈115 nghìn | v2 `qwen4` chấm khoảng 35 nghìn |
| `nli0` | ≈63 nghìn × 2 (abstract đầy đủ + cửa sổ) | fp32 |
| `bgeft` | 5 lần fine-tune; chấm ≈0.66 triệu cặp | Phiên 2 |

Thời gian thực trên T4 chưa biết. Sau phiên 1, lấy `stage_seconds` và `score_store` trong manifest để lập kế hoạch các phiên sau.

## 6. Câu hỏi mở ảnh hưởng tới v3

- NEI có được tính là relevant trong Task 1 không? Câu trả lời quyết định nên chọn `label="A"` hay `"B"`, và cấu hình `FT_POSITIVE` / `FT_NEI`. Notebook báo OOF theo cả hai định nghĩa.
- Kiểm tra license dữ liệu trước khi gửi claim test tới API ngoài. Notebook mặc định chỉ dùng model mở chạy ngay trên Kaggle.
