# Notebook thí nghiệm v4: prior từ annotation, ensemble, Task 2 stacking, mở rộng pool

- **Notebook:** [`notebooks/archive/climatecheck-2027-v4.ipynb`](../../notebooks/archive/climatecheck-2027-v4.ipynb) (v4.0.0), build từ [`notebooks/archive/v4_src/`](../../notebooks/archive/v4_src/README.md). Sửa file nguồn rồi chạy `python notebooks/archive/v4_src/build.py`.
- **Dựa trên:** v3.0.0 phiên 3 (view `nllb13`, RUN_ID `cc27-v3.0.0-20261215T114613098033Z`). Cấu hình tốt nhất của v3 là `ltr_ft_nliFT`: OOF T1 AR 0.3658 / DE 0.3952, Codabench T1 AR 0.4278 (xem `PROGRESS.md`).
- **Không ghi đè** notebook v3, V2.0.0 (1093128) hay V2.1.0-baseline (1094812).
- **Trạng thái (18-12-2026):**

| Thay đổi | Trạng thái |
|---|---|
| Feature `prior` (lồng theo fold), LightGBM 5 seed, ensemble `v4_ens` | Đã cài đặt · mock-test · đã kiểm chứng OOF offline · **đã chạy Kaggle phiên A · đã nộp**: `v4_ens` Codabench T1 AR 0.4383 (1128169) |
| Task 2 `t2="stack"` | Đã cài đặt · mock-test · đã kiểm chứng OOF offline · **đã nộp, đã kiểm chứng trên test**: Task2-Score AR 0.5040 / DE 0.5215 (1128169), hơn `nliFT` hiệu chỉnh +0.024 / +0.014 (1128168) |
| Mở rộng pool (`POOL_EXT_K`, `NN_POOL_CLAIMS`), `STAGE1`, `QWEN_EN_POOL` | Đã cài đặt · mock-test. Mới ước lượng được mức tăng recall; **chưa đo tác động lên T1** |
| v4.1: LLM gán nhãn Task 2 (`t2="stack_llm"`, thí nghiệm `v4_ens_llm`) | Đã cài đặt · mock-test · **đã chạy Kaggle, đạt quy tắc chọn trên OOF (19-12-2026)**: T2 e2e 0.5072 / 0.5366, Δ so với `v4_ens` +0.0097 / +0.0153. **Đã nộp** (1132402): Task 2 test 0.5188 / 0.5280. Xem mục 7 |
| v4.3: ablation bỏ prior, dự đoán OOF | **Đã chạy Kaggle (19-12-2026)**: bỏ prior làm T1 TB giảm 0.0100. `v4_ens_np` đã nộp (1132403): T1 test 0.4471 / 0.5030. Xem mục 9 |
| v4.2: LoRA cho Qwen3-Reranker-4B, xếp lại top 30 (`qwenft`, thí nghiệm `v4_ens_qft`) | v4.2.0 **lỗi trên Kaggle** khi hai GPU cùng nạp model (19-12-2026); đã sửa ở v4.2.1 và v4.4.1, mock-test qua. Chưa có kết quả GPU, chưa nộp. Xem mục 8 và 10.5 |
| v4.4: 120 ứng viên jina thay phần mở rộng pool của phiên B (`JINA_POOL`) | Đã cài đặt · mock-test · **đã chạy Kaggle, đạt quy tắc chọn trên OOF (19-12-2026)**: T1 `v4_ens` 0.3979 / 0.4307, TB +0.0136 so với phiên B. Chưa chạy cùng `v4_ens_llm`, chưa nộp. Xem mục 10 |

## 1. Vì sao v4 làm những thay đổi này

Từ cache v3 phiên 3 có hai giới hạn chính:

1. **Ranker chưa dùng tín hiệu nào từ annotation của claim khác.** Trên train, 31% cặp gold Supports/Refutes là abstract từng có annotation với một claim train ở fold khác, trong khi cả tập annotation chỉ có 2,382 abstract trên 394,269. Đây là prior rất mạnh mà v3 bỏ qua.
2. **Trần recall của pool:** pool 280 chỉ chứa 64.9% (AR) / 71.0% (DE) cặp gold. Trong số cặp gold nằm ngoài pool, khoảng 9% là abstract có annotation với claim train khác.

Ngoài ra, các biến thể LTR của v3 lệch nhau ±0.004 OOF chỉ vì đổi thứ tự cột (feature_fraction), nên trung bình nhiều seed và gộp hai loại ranker khác nhau giúp giảm nhiễu.

## 2. Phép đo offline trên dữ liệu thật

**Cách đo:** dùng `v3_store/features.parquet` và score store trong `cc27-cache` của v3 phiên 3, chạy trên CPU bằng các script trong [`notebooks/archive/v4_src/offline/`](../../notebooks/archive/v4_src/offline/). Fold, nhãn, tham số LightGBM và cách tính T1 giống `10_experiments`. **Harness tái lập đúng số trong manifest:** `ltr_all` 0.3611 / 0.3880 và `ltr_ft_nliFT` 0.3658 / 0.3952. `PriorIndex` trong notebook cho đúng các giá trị feature như harness (`check_prior.py`, sai khác tối đa 1e-7). Không dùng nhãn test hay điểm Codabench.

### 2.1 Task 1 (OOF, scheme A, 658 claim có S/R mỗi ngôn ngữ)

| Thí nghiệm | T1 AR | T1 DE | TB | Δ AR vs `ltr_ft_nliFT` [CI90] | Δ DE [CI90] |
|---|---:|---:|---:|---|---|
| `ltr_ft_nliFT` (v3) | 0.3658 | 0.3952 | 0.3805 | — | — |
| + 5 seed | 0.3677 | 0.3998 | 0.3837 | +0.002 [−0.003, +0.007] | +0.005 [0.000, +0.009] |
| + prior, 5 seed (`ltr_v4`) | 0.3709 | 0.4055 | 0.3882 | +0.005 [−0.002, +0.012] | +0.010 [+0.004, +0.017] |
| logistic regression + prior (`logreg_v4`) | 0.3751 | 0.4041 | 0.3896 | +0.009 [+0.001, +0.018] | +0.009 [−0.001, +0.019] |
| **`v4_ens` = `ltr_v4` + `logreg_v4`** | **0.3770** | **0.4111** | **0.3941** | **+0.011 [+0.005, +0.019]** | **+0.016 [+0.009, +0.023]** |
| `v4_ens` + LightGBM nhãn SR | 0.3775 | 0.4110 | 0.3943 | +0.012 [+0.005, +0.019] | +0.016 [+0.009, +0.023] |

Paired bootstrap theo claim, 2,000 mẫu. Biến thể cuối không hơn `v4_ens`, nên giữ `v4_ens` (đơn giản hơn).

**Kiểm tra rò nhãn:** feature prior tính lồng theo fold. Với model ngoài fold f, dòng của claim thuộc fold g chỉ thấy nhãn của các fold ngoài {f, g}; dòng fold f và dòng test thấy mọi fold khác f. Bản không lồng (chỉ loại fold của chính dòng) cho TB 0.3872, bằng bản lồng, nên không thấy dấu hiệu rò qua cách tính này.

**Tương đồng claim:** TF-IDF trên bản dịch `nllb13` và e5 (claim gốc + bản dịch) cho kết quả ngang nhau (TB 0.3922 so với 0.3913). Notebook dùng TF-IDF vì không cần GPU.

### 2.2 Task 2 (OOF, macro-F1 end-to-end trên mọi cặp gold; cặp gold ngoài top 10 tính là NEI)

| Thứ hạng | Gán nhãn | e2e AR | e2e DE | macro-F1 cặp có annotation AR / DE |
|---|---|---:|---:|---|
| `ltr_ft_nliFT` | `nliFT` hiệu chỉnh (v3) | 0.4577 | 0.4926 | 0.616 / 0.632 |
| `ltr_ft_nliFT` | `stack` | 0.4811 | 0.5049 | 0.614 / 0.622 |
| `v4_ens` | `nliFT` hiệu chỉnh | 0.4679 | 0.5098 | 0.616 / 0.632 |
| **`v4_ens`** | **`stack`** | **0.4881** | **0.5163** | 0.613 / 0.621 |

- Hiệu chỉnh `nliFT` của v3 chọn tham số trên chính các cặp train, nên số của nó hơi lạc quan. `stack` hoàn toàn OOF.
- `stack` không tăng macro-F1 trên cặp có annotation; mức tăng e2e đến từ việc gán S/R chính xác hơn cho các cặp gold đã vào top 10. Chưa có CI cho Task 2.
- LightGBM đa lớp và việc chỉnh bias NEI lồng theo fold không tốt hơn logistic regression, nên notebook dùng logistic regression.

### 2.3 Ước lượng cho phần GPU (chưa đo tác động lên T1)

| Thay đổi | Số liệu đo được trên train | Chi phí ước lượng (T4×2) |
|---|---|---|
| `POOL_EXT_K=400` | Recall pool AR 0.649 → 0.691, DE 0.710 → 0.741 (đường cong recall trong manifest v3) | ~120 cặp/claim mới: `bge0` 2 view ≈ 1.2 giờ, `minilm` ≈ 7 phút |
| `NN_POOL_CLAIMS=20` | Thêm ~71 abstract/claim, chứa +4.1% (AR) / +3.7% (DE) cặp gold đang nằm ngoài pool 280 (đo riêng, chưa trừ phần trùng với `POOL_EXT_K`) | ~70 cặp/claim |
| `STAGE1=True` | Recall top 60 (đo trên pool 280, chỉ feature rẻ): AR 0.614 → 0.632, DE 0.663 → 0.691 so với cascade zero-shot | Qwen chấm thêm ≈ 15 cặp/claim trên pool 280 (≈ 29k cặp, ≈ 1.1 giờ); nhiều hơn khi pool mở rộng |
| `QWEN_EN_POOL=30` | Chưa có số | ≈ 60k cặp, ≈ 2.2 giờ |

Thông lượng tham chiếu từ log phiên 3: `bge0` ≈ 108 cặp/s, `minilm` ≈ 590 cặp/s, Qwen-4B ≈ 7.4 cặp/s.

## 3. Cách chạy trên Kaggle (một tài khoản, chạy tuần tự)

| Phiên | Cấu hình trong `01_config` | Phần được tính | Thời gian ước lượng |
|---|---|---|---|
| **A** (đã chạy 17-12-2026, RUN_ID `cc27-v4.0.0-20261217T173610257236Z`) | `CACHE_IMPORT` = output v3 phiên 3. Mọi cờ GPU tắt (`POOL_EXT_K=0`, `NN_POOL_CLAIMS=0`, `STAGE1=False`, `QWEN_EN_POOL=0`) | Truy hồi chạy lại (~21 phút); mọi scorer lấy từ cache; NLI bổ sung cho top 10 mới; tầng CPU | ≈ 40–60 phút (thực tế thêm ≈ 19 phút chấm lại `nliFT_f3`, `nliFT_f4`, xem bên dưới) |
| **B** (mặc định hiện tại của `01_config`) | `CACHE_IMPORT` = output phiên A. Cờ đã bật sẵn: `POOL_EXT_K=400`, `NN_POOL_CLAIMS=20`, `STAGE1=True` | Chỉ cặp mới: `bge0`, `minilm`, Qwen, `bgeft`, NLI; state fine-tune lấy từ cache | ≈ 4.5–5 giờ |
| **C** (tùy chọn) | Như B, thêm `QWEN_EN_POOL=30` | Qwen trên bản dịch | ≈ +2.2 giờ |

Bật cờ GPU mà để trống `CACHE_IMPORT` thì `01_config` báo lỗi ngay, tránh chấm lại mọi scorer từ đầu.

**Tải kết quả:** khi chạy xong, mọi ZIP nộp bài, manifest và `pipeline.log` được gói trong `/kaggle/working/submissions-<RUN_ID>.zip`. Chỉ cần tải tệp này; các ZIP bên trong giữ nguyên từng byte và nộp lên Codabench từng ZIP như cũ.

**Kiểm tra log phiên A (đã đối chiếu 18-12-2026, `outputs/v4_0/`):**
- `Đã nạp cache … 682 tệp`. Bản output v3 được gắn làm Input **thiếu** shard `nliFT_f3`, `nliFT_f4` và toàn bộ `nli0_extra` / `nliFT_extra_*` so với cache v3 phiên 3 trên máy (`outputs/results (1)/cc27-cache`, 835 tệp). Vì vậy phiên A chấm lại `nliFT_f3` và `nliFT_f4` (state fine-tune vẫn lấy từ cache, không huấn luyện lại).
- Điểm `nliFT` chấm lại trên GPU khác lệch nhỏ so với v3. Do đó `ltr_ft_nliFT` OOF ra 0.3676 / 0.3919, không đúng 0.3658 / 0.3952 của v3, và điểm Codabench cũng lệch (AR +0.006, DE −0.008). `ltr_all` (không dùng `nliFT`) tái lập đúng 0.3611 / 0.3880.
- Bảng cuối: `v4_ens` 0.3783 / 0.4106, Δ so với `ltr_ft_nliFT` cùng phiên +0.0107 / +0.0186, CI90 trên 0 ở cả hai ngôn ngữ.

**Kiểm tra log phiên B:**
- `Đã nạp cache … N tệp` với N khoảng 840 trở lên (682 + 42 shard `nliFT_f3/f4` + 41 `nli0_extra` + 79 `nliFT_extra`).
- Không có dòng `nliFT_f3: chấm 21/21`, `bgeft fold …` hay `nliFT fold …` (chấm lại lớp đầu hoặc huấn luyện lại).
- Có dòng `Recall pool gốc → pool v4` và `Recall cascade học được`. Các dòng `chấm a/b shard` phải có a < b (chỉ phần delta).
- So sánh: phiên B dùng đúng điểm cache của phiên A, nên OOF của `v4_ens` phiên B so trực tiếp được với phiên A (0.3783 / 0.4106).

**Chọn cấu hình nộp:** theo OOF trong bảng cuối (cột Δref có dấu `*` so với `ltr_ft_nliFT`), không theo Codabench.

## 4. Thiết kế giữ cache

- `POOL_BASE` giữ đúng pool v3 (`fuse(k, 280)`, quota 35). Cascade zero-shot (`CASCADE`) cũng tính trên `POOL_BASE`. Nhờ vậy kế hoạch shard của `bge0`, `minilm`, `qwen4_orig`, `nli0`, `bgeft`, `nliFT` và negative fine-tune trùng với v3.
- Mỗi scorer chấm theo lớp (`run_layers` / `oof_layers`). Lớp đầu là kế hoạch v3, lớp sau chỉ gồm cặp chưa có điểm. Shard delta có digest riêng, nên phiên sau dùng lại được.
- Thứ hạng của `STAGE1` được lưu ở `cc27-cache/stage1/<fingerprint>.json`. Phiên chạy lại đọc đúng thứ hạng cũ, nên tập cặp delta không đổi.
- Feature của scorer chỉ lấy trên tập `ELIGIBLE`: top-N của cascade zero-shot, hợp với top-N của cascade học được. Quy tắc này giống nhau cho train (OOF) và test. Phép kiểm tra tỷ lệ thiếu train/test của v3 vẫn giữ.

## 5. Mock-test (CPU, dữ liệu tổng hợp, model tí hon)

Môi trường: venv riêng (torch 2.16 CPU, transformers 5.27). Lệnh ở [`notebooks/archive/v4_src/README.md`](../../notebooks/archive/v4_src/README.md).

| Kịch bản | Kết quả |
|---|---|
| Phiên A: cờ GPU tắt, 7 thí nghiệm | Qua; xuất 7 ZIP và manifest |
| Phiên B: `CACHE_IMPORT` = phiên A, bật `POOL_EXT_K`, `NN_POOL_CLAIMS`, `STAGE1`, `QWEN_EN_POOL` | Qua. Mỗi scorer chỉ chấm lớp delta (ví dụ `bge0_orig` 18/36 shard); không fine-tune lại; kiểm tra tỷ lệ thiếu train/test qua |
| Chạy lại phiên B trên chính cache của nó | Không shard nào bị chấm lại; OOF giống hệt |

**Chưa kiểm chứng:** đường GPU thật của phần delta và của `qwen4_en`; thời gian thật của phiên B; tác động của phiên B lên T1.

## 6. Không làm

- **Không dùng bản claim ở ngôn ngữ kia khi dự đoán** (ví dụ dùng claim DE để xếp hạng cho AR). AR và DE có `claim_id` trùng nhau và annotation train giống hệt nhau, nhưng leaderboard tách theo ngôn ngữ. Cách này gần với việc khôi phục claim gốc, nên coi là vi phạm tinh thần luật (xem `docs/handoff/2026-12-10/HANDOFF_CONTEXT.md`, mục 2).
- Không chọn tham số theo Codabench.

## 7. v4.1: LLM gán nhãn Task 2 (G3)

- **Notebook:** [`notebooks/archive/climatecheck-2027-v4-1.ipynb`](../../notebooks/archive/climatecheck-2027-v4-1.ipynb) (v4.1.0), build từ cùng `notebooks/archive/v4_src/`. `climatecheck-2027-v4.ipynb` giữ nguyên là mã v4.0.0 đúng như đã chạy phiên A/B.
- **Trạng thái (19-12-2026):** đã chạy Kaggle (RUN_ID `cc27-v4.1.0-20261219T030731400450Z`), đạt quy tắc chọn trên OOF, đã nộp (1132402, từ gói v4.3). Kết quả ở `PROGRESS.md`.

### 7.1 Lý do

Ở phiên B, Task 1 tăng (+0.015 AR / +0.013 DE) nhưng Task 2 gần như đứng yên (−0.0004 / +0.002). Trước đó, `stack` cho +0.024 / +0.014 trên test so với `nliFT` hiệu chỉnh, tức tầng gán nhãn có tác động lớn. Bộ gán nhãn hiện chỉ có DeBERTa-v3-base (zero-shot và fine-tune 2 layer). G3 thêm một tín hiệu độc lập: một LLM instruct đọc claim và abstract rồi chọn nhãn.

### 7.2 Cách làm

| Thành phần | Chi tiết |
|---|---|
| Model | `Qwen/Qwen3-4B-Instruct-2507` (role `llm_t2` trong `CATALOG`), fp16, mỗi T4 một bản. Không cần lượng tử hóa |
| Prompt | System + user: claim gốc (AR/DE), bản dịch view chính (`nllb13`) của chính claim đó, abstract (tiêu đề + nội dung), ba lựa chọn A (Supports) / B (Refutes) / C (NEI), yêu cầu trả lời một chữ cái. Chat template với `enable_thinking=False`. Nguyên văn nằm trong `11_task2.py` và manifest (`settings.llm_t2`) |
| Điểm | Một lượt forward, lấy trạng thái ẩn ở vị trí cuối nhân với 3 hàng `lm_head` của token `A`, `B`, `C`, rồi softmax thành `llm_S`, `llm_R`, `llm_N`. Không generate |
| Độ dài | `LLM_T2_LENGTH=1024`; chỉ abstract bị cắt. Đo bằng tokenizer thật: phần prompt ngoài abstract ≈ 200 token (p95 ≈ 260), abstract trung vị ≈ 300 token, ≈ 5.6% abstract bị cắt |
| Cặp được chấm | Lớp 1: mọi cặp train có annotation (≈ 3,000 mỗi ngôn ngữ; cố định, cache dùng lại được). Lớp 2: top 10 test của các thí nghiệm `stack_llm` (≈ 3,520 cặp). Zero-shot nên điểm của cặp train không phụ thuộc fold |
| Task 2 | `t2="stack_llm"`: như `stack` (logistic regression 3 lớp, OOF theo fold, `C=0.5`, `class_weight="balanced"`), thêm 5 cột từ LLM: P(S), P(R), P(N), log P(S) − log P(R), 1 − P(N) |
| Thí nghiệm | `v4_ens_llm` = thứ hạng của `v4_ens` + `stack_llm`. Cùng thứ hạng nên so Task 2 với `v4_ens` là so sánh sạch |
| Đo | Bootstrap theo claim (2,000 mẫu, CI 90%) cho chênh lệch macro-F1 e2e OOF của `v4_ens_llm` so với `v4_ens`, in ra log và ghi vào manifest (`t2_vs_base`). Chẩn đoán thêm: macro-F1 của LLM một mình (argmax, không hiệu chỉnh) trên cặp train có annotation (`validation.llm_t2_zero_shot`) |

Đáp án được tra bằng `convert_tokens_to_ids`. Với tokenizer thật, `A`/`B`/`C` là token 32/33/34, và đúng là token đầu tiên model sinh ra sau `<|im_start|>assistant\n` (đã kiểm tra).

### 7.3 Cách chạy trên Kaggle

- Notebook `climatecheck-2027-v4-1.ipynb`. Gắn output phiên B (notebook v4.0.0, RUN_ID `cc27-v4.0.0-20261217T191701151942Z`) làm Input, điền `CACHE_IMPORT`. Giữ nguyên các cờ phiên B (`POOL_EXT_K=400`, `NN_POOL_CLAIMS=20`, `STAGE1=True`, `QWEN_EN_POOL=0`). Bật Internet để tải model.
- **Ước lượng thời gian:** truy hồi ≈ 21 phút; scorer và fine-tune lấy từ cache; LLM ≈ 9.6k cặp. Thông lượng chưa đo; nếu tương đương Qwen-4B reranker ở phiên 3 (≈ 7 cặp/s trên 2×T4), phần LLM mất ≈ 25–30 phút. Tổng ước lượng ≈ 1–1.5 giờ.
- **Kiểm tra log:**
  - `Đã nạp cache … N tệp` (phiên B nạp 844 tệp từ cache v3, sau đó ghi thêm delta). Không có dòng `chấm a/b shard` của `bge0`, `minilm`, `qwen4`, `nli0`, `bgeft`, `nliFT`, trừ có thể `nli0_extra`/`nliFT_extra`.
  - OOF T1 và T2 của `v4_ens` phải trùng phiên B: T1 0.3837 / 0.4176, T2 e2e 0.4975 / 0.5213.
  - Có hai dòng `llm_t2: chấm …` (lớp train có annotation, lớp top 10 test), dòng `LLM Task 2 zero-shot …` và dòng `Task 2 e2e v4_ens_llm so với v4_ens: …`.
- **Quy tắc chọn:** dùng `v4_ens_llm` thay `v4_ens` chỉ khi Task 2 e2e OOF tăng và CI 90% nằm trên 0 ở ít nhất một ngôn ngữ, không giảm rõ ở ngôn ngữ kia. Không chọn theo Codabench.

### 7.4 Mock-test (CPU, dữ liệu tổng hợp, model tí hon)

| Kịch bản | Kết quả |
|---|---|
| `CACHE_IMPORT` = cache mock phiên B, 8 thí nghiệm (thêm `v4_ens_llm`) | Qua. Không scorer cũ nào bị chấm lại; chỉ `llm_t2` chấm 15/15 shard (lớp train) và 3/3 shard (lớp test). OOF T1/T2 của 7 thí nghiệm cũ trùng log mock phiên B. Xuất 8 ZIP; `v4_ens_llm` cùng thứ hạng với `v4_ens`, khác 13/120 nhãn |
| Chạy lại trên chính cache đó | Không shard nào bị chấm lại; nội dung CSV của mọi ZIP giống hệt từng byte |

Mock dùng tokenizer tí hon không có token `A`/`B`/`C`, nên đáp án được thay bằng `("yes", "no", "query")` qua `V4_OVERRIDES`. Số OOF của mock không có ý nghĩa.

**Chưa kiểm chứng:** chất lượng zero-shot của Qwen3-4B-Instruct trên dữ liệu thật, thông lượng và bộ nhớ trên T4, tác động lên Task 2.

### 7.5 Hướng sau G3 (đề xuất, chưa cài đặt)

- Nếu LLM giúp Task 2: thử Qwen3-8B (chia 2 GPU hoặc 4-bit), hoặc đảo thứ tự đáp án rồi lấy trung bình để giảm thiên lệch vị trí chữ cái.
- Dùng P(S) + P(R) của LLM làm feature Task 1 cho top-N (cần chấm theo quy tắc `ELIGIBLE` giống nhau cho train và test, khác với lớp "mọi cặp có annotation" ở đây).

## 8. v4.2: fine-tune Qwen3-Reranker cho top 30 (`qwenft`)

- **Notebook:** [`notebooks/archive/climatecheck-2027-v4-2.ipynb`](../../notebooks/archive/climatecheck-2027-v4-2.ipynb) (v4.2.1, sửa lỗi nạp model của v4.2.0). Với pool jina thì dùng v4.4.1, xem mục 10.5. Bản v4.0.0 và v4.1.0 giữ nguyên.
- **Trạng thái (19-12-2026):** đã cài đặt · mock-test. Chưa chạy trên GPU, chưa nộp.

### 8.1 Lý do

Nới pool lên 600 và thêm Qwen trên bản dịch đều không tăng T1 OOF của `v4_ens` (CI chứa 0, xem `PROGRESS.md` 19-12-2026). Ở phiên B, top 30 của cascade học được chứa 0.624 / 0.658 cặp gold (AR / DE), nhưng Recall@10 OOF của `v4_ens` chỉ 0.473 / 0.516. Khoảng trống nằm ở khâu xếp hạng trong top 30.

### 8.2 Cách làm

| Thành phần | Chi tiết |
|---|---|
| Model | `Qwen/Qwen3-Reranker-4B` (cùng checkpoint với `qwen4`), đóng băng ở fp16. LoRA fp32 trên q/k/v/o của 12 layer cuối, hạng 16, alpha 32. Mã LoRA tự viết, không cần `peft` |
| Dữ liệu | Claim train ngoài fold. Mỗi nhóm: 1 Supports/Refutes + tối đa 1 NEI + negative chưa annotation ở hạng 10–60 của cascade zero-shot (không dùng nhãn), đủ 4 tài liệu. Tối đa 2 nhóm mỗi claim, khoảng 1,800 nhóm mỗi fold. Claim gốc AR và DE học chung |
| Huấn luyện | Loss softmax trong nhóm (listwise) trên logit yes − no, 1 epoch, AdamW 1e-4, warmup 5% rồi giảm tuyến tính, 4 nhóm mỗi bước |
| Chấm | Top 30 của `STAGE1`, cùng quy tắc cho train và test. Train: model của fold chứa claim. Test: trung bình 5 model |
| Cổng dừng sớm | Học fold 0 và 1 trước, chấm claim ngoài fold. Nếu xếp lại top 30 bằng `qwenft` không hơn Qwen zero-shot (trung bình AR và DE), bỏ các thí nghiệm `qwenft` và chạy nốt các mốc. `QFT_GATE_MIN=None` để tắt |
| Thí nghiệm | `ltr_v4_qft`, `logreg_v4_qft`, `v4_ens_qft`: chỉ thêm nhóm feature `qwenft` (4 cột) so với bản không `_qft`. Log và manifest có Δ T1 ghép cặp với thí nghiệm nền (`vs_base`), gồm cả trung bình hai ngôn ngữ (`avg`) |

Cổng chỉ là điều kiện cần. `bgeft` từng hơn hẳn BGE zero-shot khi đứng riêng nhưng gần như không thêm gì trong LTR, nên quyết định cuối dựa vào `v4_ens_qft` so với `v4_ens`.

### 8.3 Cách chạy trên Kaggle

- `CACHE_IMPORT` = output phiên B hoặc phiên sau nó. Giữ cờ phiên B (đã là mặc định), bật Internet, GPU 2×T4.
- **Ước lượng ≈ 7.5 giờ:** truy hồi 0.4; huấn luyện ≈ 3.2 (≈ 1 giờ mỗi fold, 3 lượt trên 2 GPU); chấm ≈ 100k cặp ≈ 3.6 (theo 7.7 cặp/s đo ở phiên D); tầng CPU 0.2. Thời gian huấn luyện là suy ra từ tốc độ chấm, chưa đo. Cổng không đạt thì dừng ở ≈ 2.5 giờ.
- **Hết ngân sách:** notebook không mở fold mới nếu không kịp xong. Chạy lại với `CACHE_IMPORT` = output của chính phiên đó; fold đã học và shard đã chấm được giữ.
- **Kiểm tra log:**
  - Không có dòng `chấm a/b shard` của scorer cũ. OOF của `v4_ens` trùng phiên B (0.3837 / 0.4176).
  - `qwenft fold … bước 10/…` có thời gian còn lại; `bỏ N bước` gần 0; loss TB giảm dần từ mức đầu.
  - `Cổng qwenft …`, rồi `T1 OOF v4_ens_qft so với v4_ens: …`.
- **Quy tắc chọn:** dùng `v4_ens_qft` khi CI 90% của Δ `avg` nằm trên 0. Không chọn theo Codabench.

### 8.4 Kiểm tra đã làm (CPU)

| Kiểm tra | Kết quả |
|---|---|
| Mock đủ 5 fold trên cache mock phiên B | Qua; chỉ `qwenft` được học và chấm mới |
| Chạy lại trên chính cache đó | Không học lại, không chấm lại; CSV trùng từng byte |
| Cổng không đạt (ép ngưỡng) | Bỏ đúng 3 thí nghiệm `_qft`, các mốc vẫn xuất ZIP |
| Hết ngân sách giữa lúc fine-tune rồi chạy tiếp | Chỉ học fold còn thiếu; CSV trùng từng byte với lần chạy liền mạch |
| 5 thí nghiệm cũ so với mock v4.1 | CSV trùng từng byte khi cùng số luồng CPU. Đổi số luồng làm `logreg_v4` lệch vài hạng trên dữ liệu mock |
| LoRA trên Qwen3 tí hon, fp16 so với fp32 | B = 0 cho đúng điểm zero-shot; gradient lệch tối đa 0.23%; loss giảm; nạp lại state cho điểm trùng |
| Gradient checkpointing | Chỉ layer có LoRA được tính lại. Hàm có sẵn của `transformers` tính lại cả layer đóng băng nên không dùng |

**Chưa kiểm chứng:** bộ nhớ và tốc độ huấn luyện 4B trên T4, `GradScaler` trên GPU thật, và tác động lên T1.

## 9. v4.3: số liệu cho paper

- **Notebook:** [`notebooks/archive/climatecheck-2027-v4-3.ipynb`](../../notebooks/archive/climatecheck-2027-v4-3.ipynb) (v4.3.0). Các bản v4.0.0–v4.2.0 giữ nguyên.
- **Thuật toán, cờ GPU, prompt và signature scorer không đổi**, nên cache của phiên B–D dùng lại được.

| Thay đổi | Chi tiết |
|---|---|
| Ablation bỏ prior | `ltr_v4_np`, `logreg_v4_np`, `v4_ens_np`: bỏ đúng nhóm `prior`. Δ in ra là bản bỏ trừ bản đủ, nên **số âm nghĩa là prior có ích** |
| CI Task 2 | `t2_comparisons` trong manifest: `stack` so với `nliFT` cùng thứ hạng, và thí nghiệm có `base`. CI 90% và 95% |
| Dự đoán OOF | `oof_top10-<RUN_ID>.parquet` và `oof_gold-<RUN_ID>.parquet` trong gói tải về. Không có văn bản claim |
| `RUN_EXPERIMENTS` | Mặc định gồm `v4_ens_llm` và ba bản `_np`, không gồm `qwenft`. Muốn chạy chung với v4.2 thì nối thêm ba thí nghiệm `_qft` |

**Cách chạy:** `CACHE_IMPORT` = output phiên B hoặc phiên sau nó, giữ nguyên các cờ. Ước lượng ≈ 1.5 giờ, chưa đo. `v4_ens` phải ra OOF phiên B (T1 0.3837 / 0.4176); lệch nhiều hơn vài phần vạn thì kiểm tra lại cờ và cache.

**Mock-test (19-12-2026, CPU, dữ liệu giả):** chạy hết không lỗi, nạp lại cache và không chấm lại shard nào của các scorer cũ. Sáu thí nghiệm chung với v4.2 cho CSV trùng từng byte; `logreg_v4` và `v4_ens` lệch vài hạng so với mock v4.1 (mục 8 đã ghi `logreg_v4` nhạy với số luồng CPU). Gói tải về có đủ manifest và hai file parquet. Điểm trên dữ liệu mock không có ý nghĩa. **Đã chạy Kaggle 19-12-2026 (RUN_ID `cc27-v4.3.0-20261219T030338952774Z`, 1.14 giờ), đã nộp 1132402 và 1132403.**

**Ablation tương ứng trên pool A** đã chạy local với dữ liệu thật: [`docs/paper/analysis_poolA.md`](../paper/analysis_poolA.md).

**Sau khi tải gói về** và giải nén vào `<thư mục>`:

```bash
python scripts/paper/analyze_errors.py <thư mục> docs/paper/analysis_poolB.md "v4.3, pool B, RUN_ID ..."
```

## 10. v4.4: pool có ứng viên jina (`JINA_POOL`)

- **Notebook:** [`notebooks/archive/climatecheck-2027-v4-4.ipynb`](../../notebooks/archive/climatecheck-2027-v4-4.ipynb) (v4.4.0). Các bản v4.0.0–v4.3.0 giữ nguyên.
- **Thay đổi duy nhất so với phiên B là pool:** `POOL_EXT_K=400`, `NN_POOL_CLAIMS=20` → `POOL_EXT_K=0`, `NN_POOL_CLAIMS=0`, `JINA_POOL=120`. Scorer, feature, ranker, seed, fold giữ nguyên.
- **Lý do:** phép thử offline ở `PROGRESS.md`, mục jina ngày 19-12-2026.

### 10.1 Cách làm

| Thành phần | Chi tiết |
|---|---|
| Nguồn jina | Vector tính local bằng `scripts/dense_trial/encode_full.py` và `search.py`. `export_kaggle.py` đóng gói top 1000 của claim gốc và bản dịch `nllb13` cho 1,912 claim thành `outputs/dense_trial/kaggle/cc27-jina5s-branches.npz` (23 MB). Tệp có mã claim, `abstract_id`, cosine và mã băm truy vấn, không có văn bản claim |
| Kiểm tra khớp | Notebook dừng nếu tập claim, claim gốc hoặc bản dịch khác lúc tính vector |
| Chọn ứng viên | Logistic regression trên 4 nhánh cũ + 2 nhánh jina (độ sâu 600), nhãn là abstract S/R. Claim train do model không học fold đó chọn; claim test theo tổng điểm 5 model. Lấy 120 ứng viên cao nhất ngoài pool gốc |
| Thứ tự trong phần thêm | Hạng jina tốt nhất của hai nhánh. Không dùng thứ hạng của logistic regression, để feature `pool_rank` không mang thông tin nhãn |
| Cosine jina | Không làm feature xếp hạng, vì đo offline không giúp |
| Dùng lại điểm | Digest shard phụ thuộc cả lô cặp, nên pool mới không tự khớp shard cũ. `REUSE_POOLS` và các tệp `stage1/` trong cache giúp dựng lại kế hoạch của phiên B–D rồi lấy điểm của cặp trùng. Chỉ giữ cặp mà phiên này cần |

### 10.2 Cách chạy trên Kaggle

1. Tạo Kaggle Dataset **riêng tư** chứa `cc27-jina5s-branches.npz`, gắn vào notebook. Notebook tự tìm theo tên tệp.
2. Gắn output v4.3 (RUN_ID `cc27-v4.3.0-20261219T030338952774Z`), điền `CACHE_IMPORT`. Output này có đủ shard của A–D và điểm LLM của cặp train. Output phiên D cũng dùng được nếu không chạy LLM.
   Thêm `"v4_ens_llm"` vào cuối `RUN_EXPERIMENTS` (thêm khoảng 10–15 phút), vì đây là cấu hình chính từ 19-12-2026.
3. GPU 2×T4, bật Internet, giữ nguyên các cờ khác.

**Ước lượng 4–4.5 giờ**, suy ra từ thông lượng phiên B, chưa đo. Hết ngân sách thì chạy lại với output của chính phiên đó.

**Kiểm tra log:**
- `Recall pool gốc → pool v4` ≈ 0.648 / 0.710 → 0.795 / 0.840, thêm trung bình `jina: 120.0`.
- `bge0_orig: dùng lại …` khoảng 42% số cặp mới. Bằng 0 nghĩa là `CACHE_IMPORT` sai phiên.
- Không có dòng huấn luyện `bgeft fold …` hay `nliFT fold …`.

**So với phiên B:** `v4_ens` của phiên này dùng pool khác nên không trùng OOF phiên B. Tính CI ghép cặp từ hai manifest:

```bash
python scripts/paper/compare_runs.py <manifest v4.4> outputs/manifests/manifest-cc27-v4.0.0-20261217T191701151942Z.json
```

**Quy tắc chọn:** dùng pool jina làm cấu hình chính khi CI 90% của Δ T1 `TB` nằm trên 0. Không chọn theo Codabench.

**Kết hợp với `qwenft` (v4.2):** thêm output phiên v4.2 vào `CACHE_IMPORT` và ba thí nghiệm `_qft` vào `RUN_EXPERIMENTS`. LoRA không phụ thuộc pool nên không phải học lại; chỉ chấm các cặp top 30 mới.

### 10.3 Kiểm tra đã làm (CPU)

| Kiểm tra | Kết quả |
|---|---|
| Mock: tắt jina, cờ phiên B, so với mã v4.3 cùng số luồng | CSV của cả 10 thí nghiệm trùng từng byte |
| Mock: pool jina trên cache phiên B | Qua; không học lại fold nào |
| Mock: có dùng lại điểm cũ so với chấm mới toàn bộ | Cùng tập cặp, cùng vị trí thiếu; điểm chỉ lệch ở mức làm tròn. Trên mock, mức lệch này đủ đổi vài hạng của các ranker học |
| Mock: chạy lại trên chính cache đó | Không chấm lại shard nào; CSV trùng từng byte |
| Mock: jina + `qwenft` trên cache v4.2 | Qua; không học lại LoRA, dùng lại được một phần điểm |
| Thiếu tệp jina, thiếu cache, bản dịch khác | Dừng với thông báo rõ |
| Dữ liệu thật, 1,560 claim train, chạy đúng mã chọn pool của notebook | Recall 0.6481 / 0.7101 → **0.7952 / 0.8399**. 50.5/120 ứng viên mỗi claim đã có điểm từ phiên C, 25.6 từ phiên B |

Recall thấp hơn số 0.800 / 0.845 của phép thử offline vì nhánh cũ ở đây chỉ sâu 600 (giữ `BRANCH_K` để dùng lại cache).

### 10.4 Kết quả trên Kaggle (19-12-2026)

RUN_ID `cc27-v4.4.0-20261219T051838683230Z`, 2.80 giờ. Recall pool 0.7937 / 0.8387. `v4_ens` so với phiên B: T1 TB +0.0136, CI 90% [+0.0070, +0.0202], **đạt quy tắc chọn**. Chi tiết ở `PROGRESS.md` và [`docs/paper/analysis_poolJ.md`](../paper/analysis_poolJ.md).

**Còn thiếu:** `v4_ens_llm` và `qwenft` trên pool jina, chạy bằng v4.4.1 ở mục 10.5.

### 10.5 v4.4.1: pool jina + LLM + `qwenft`

- **Notebook:** [`notebooks/archive/climatecheck-2027-v4-4-1.ipynb`](../../notebooks/archive/climatecheck-2027-v4-4-1.ipynb). Khác v4.4.0 ở bản sửa lỗi nạp model và danh sách `RUN_EXPERIMENTS`.
- **Cách chạy:** `CACHE_IMPORT` = output v4.4.0, gắn Dataset jina, GPU 2×T4, bật Internet, giữ nguyên các cờ khác.
- **Ước lượng khoảng 8 giờ, chưa đo;** khoảng 3 giờ nếu cổng `qwenft` không đạt. Hết ngân sách 11 giờ thì chạy lại với output của chính phiên đó.
- **Kiểm tra log:** `v4_ens` phải ra OOF 0.3979 / 0.4307 như v4.4.0; `qwenft fold …: bỏ N bước` gần 0. Không có dòng `Cannot copy out of meta tensor`.
- **Quy tắc chọn:** nộp `v4_ens_qft_llm` nếu CI 90% của Δ T1 `avg` giữa `v4_ens_qft` và `v4_ens` nằm trên 0; nếu không thì nộp `v4_ens_llm`. Cổng không đạt thì các thí nghiệm `_qft` bị bỏ, `v4_ens_llm` vẫn được xuất.
- **Chưa kiểm chứng:** bộ nhớ và tốc độ học LoRA 4B trên T4.
