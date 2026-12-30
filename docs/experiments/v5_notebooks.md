# Hướng dẫn chạy V5

Chín notebook 00–08 trong [`notebooks/`](../../notebooks/README.md) tạo thành pipeline ở [`PIPELINE.md`](../../PIPELINE.md). Tài liệu này nói thứ tự chạy, Input của từng bước và cách đọc kết quả.

## Cách chạy nhanh các phiên còn lại (từ 2026-12-25)

Ô đầu của `notebooks/08_rerank_verify_submit.ipynb` có một dòng `PHIEN = "A"`. Chỉ đổi chữ cái này; `CONFIG` ở ô dưới tự bật đúng khóa.

| `PHIEN` | Thí nghiệm | Khóa được bật | Thời gian (ước lượng) |
|---|---|---|---|
| `"A"` | `mt2_de`, `mlft`, `t2_q9` | `RUN_MLFT`, `RUN_T2_Q9` | 3–4 giờ |
| `"B"` | `mt2_combo` | `COMBO_BASE="mt2"` | tới 7,5 giờ |
| `"C"` | `t2_strong` | `RUN_T2_STRONG` | 3,5–4,5 giờ |
| `"D"` | `final` (thứ hạng `mlft`, nhãn `t2_q9`) và `mlft_full`; dùng khi phiên B không đạt | `RUN_FINAL = "mlft"`, `RUN_MLFT_FULL` | chưa đo |
| `"E"` | `final` (`mlft` + combo, nhãn `t2_q9`) và `mlft_full`; dùng khi phiên B đạt | `RUN_FINAL = "mlft_combo"`, `RUN_MLFT_FULL` | chưa đo |
| `"F"` | như D, thêm `final_full` (thứ hạng `mlft_full`, nhãn của `final`); gắn output 08 của phiên D | `RUN_FINAL = "mlft"`, `RUN_MLFT_FULL`, `RUN_FINAL_FULL` | 2,5–3 giờ (phiên D: 2,5 giờ) |

- **Input, gắn một lần cho cả ba phiên:** output 00, 01, 02, 03, 04, 05, 06 và output 08 của lượt v5.6.0. Các phiên độc lập, nên không phải gắn output của phiên này cho phiên kia.
- **Đầu log** in OK / THIẾU / TRÙNG cho từng Input. Thiếu thì notebook dừng ngay, trước khi cài thư viện.
- **Cuối notebook** in dòng `MỐC mt2: KHỚP` hoặc `LỆCH`, rồi các dòng `QUY TẮC`. `LỆCH` thì không dùng kết quả của lượt đó.
- `PHIEN = ""` để tự chỉnh `CONFIG` như các mục bên dưới.

## 1. Chuẩn bị một lần

| Cần có trên Kaggle | Dùng ở | Lấy từ đâu |
|---|---|---|
| Hai Dataset cuộc thi: corpus và claim | 00 | như V4 |
| Output notebook V4.4.0 (RUN_ID `cc27-v4.4.0-20261219T051838683230Z`) | 00 (bản dịch), 08 (điểm đã chấm) | có sẵn |
| Dataset **riêng tư** chứa vector corpus | 02 | thư mục `outputs/v5_local/vectors_dataset/` trên máy (1,3 GB: jina và e5) |

Dataset vector không bắt buộc. Không có nó thì notebook 02 mã hóa lại từ đầu, lâu hơn vài giờ. Tạo lại thư mục này bằng:

```bash
python scripts/package_vectors.py <output notebook 00> <thư mục ra> jina=<thư mục .npy> e5=<thư mục .npy>
```

## 2. Thứ tự chạy

Chạy lần lượt trên **một** tài khoản Kaggle. Các notebook 01, 03, 04 độc lập với nhau nên xếp thế nào cũng được.

| Lượt | Notebook | Gắn Input | Accelerator | Thời gian (ước lượng, chưa đo trên Kaggle) |
|---|---|---|---|---|
| 1 | `00_shared_preprocessing` | dữ liệu, output V4.4 | None | 5 phút |
| 2 | `01_sparse_retrieval` | 00 | T4 x2 | 0,5–1 giờ |
| 3 | `02_dense_retrieval` | 00, Dataset vector | T4 x2 | 1,5–3 giờ (chỉ còn Qwen3 phải mã hóa) |
| 4 | `03_graph_retrieval` | 00, 01 | None | 10–20 phút |
| 5 | `06_candidate_fusion` | 00, 01, 02, 03 | None | 10–30 phút |
| 6 | `08_rerank_verify_submit`, `POOL_EXPERIMENT="V44"` | 00, 06, output V4.4 | T4 x2 | 6–9 giờ khi có `qwenft` |
| 7 | `04_colbert_retrieval` | 00 | T4 x2 | 0,5–1,5 giờ |
| 8 | `05_generative_retrieval` | 00, 02 | T4 x2 | 1–2 giờ |
| 9 | `06` chạy lại | 00–05 | None | 10–30 phút |
| 10 | `07_adaptive_agent` | 00–06 | T4 x2 | 1–3 giờ |
| 11 | `08` với pool khác | 00, 01–05, 06 (thêm 07 với pool `E5`), output `08` gần nhất | T4 x2 | tùy số cặp mới |

- Lượt 6 nên chạy sớm. Nó thay cho lượt V4.4.1 đang chờ: cùng pool jina, cùng mã rerank, có `v4_ens_llm` và `qwenft`, và là mốc để so mọi pool sau.
- Các lượt `08` sau nên bỏ bốn thí nghiệm có `qft` khỏi `RUN_EXPERIMENTS`: trên pool `V44` chúng chưa đạt quy tắc chọn và chiếm phần lớn 7,7 giờ của bước `finetune`.
- Từ v5.1.0, `POOL_EXPERIMENT` mặc định là `"E4"`; tên pool nằm trong tên ZIP.
- Tên ZIP nộp bài từ v5.2.0: `exp_<pool>_<thí nghiệm>.zip`, ví dụ `exp_E4_no_colbert.zip`. `EXPORT_EXPERIMENTS` chọn thí nghiệm nào được xuất ZIP (`"all"` = xuất hết). Tên không có thời điểm chạy, nên hai lần chạy cùng pool cho ZIP trùng tên: giữ chúng trong thư mục `submissions-<RUN_ID>` và tra SHA-256 trong manifest khi cần. Gói tải về và manifest vẫn dùng `RUN_ID` đầy đủ.
- Thí nghiệm `no_colbert`, `no_gen`, `no_sparse`, `no_dense`, `no_graph` (v5.2.0) là `v4_ens_br_llm` bỏ feature của một họ nhánh, pool giữ nguyên. Từ v5.3.0 chúng không còn trong CONFIG mặc định: thêm tên (kèm `ltr_no_*`, `logreg_no_*`) vào `RUN_EXPERIMENTS` khi cần. Chúng cần pool có đủ họ nhánh (`E4`, `E5`, `E5_control`); với pool khác thì bỏ tên tương ứng khỏi `RUN_EXPERIMENTS` và `EXPORT_EXPERIMENTS`. Quy tắc đọc kết quả ở `PROGRESS.md`, mục v5.2.0.
- Các thí nghiệm `_br` (v5.1.0) cần tệp `branches/*.parquet` của notebook 01–05, đúng phiên bản mà notebook 06 đã đọc. Thiếu tệp thì notebook dừng ngay ở bước `checks`. Muốn chạy không cần các output này thì bỏ các tên có `_br` khỏi `RUN_EXPERIMENTS`.
- Mỗi lần chạy `08` cho một pool. Lần sau gắn output lần trước: điểm lưu theo từng cặp claim–abstract, nên chỉ cặp mới phải chấm.
- Notebook dừng với dòng "DỪNG VÌ HẾT NGÂN SÁCH THỜI GIAN" thì không phải lỗi. Gắn output vừa lưu làm Input của chính notebook đó rồi chạy lại.
- Chỉ gắn **một** phiên bản output của mỗi notebook. Hai tệp cùng tên nhánh sẽ bị báo lỗi thay vì chọn ngầm.

**Lượt v5.3.1: bản dịch AR thứ hai trên `E4`** (`mt2` là phép so chính, `mt2_late` là phép so phụ)

1. Tải `notebooks/08_rerank_verify_submit.ipynb` lên Kaggle, chọn GPU T4 x2, bật Internet.
2. Gắn đúng các Input của lượt v5.2.0 `E4`: output 00, 01, 02, 03, 04, 05, 06, và output **08 của lượt v5.2.0** (để có `cc27-cache`). Không chạy lại 00–07. Không cần gắn file bản dịch, vì nó nằm sẵn trong notebook.
3. Giữ nguyên `CONFIG`, chọn **Save & Run All**. Ước lượng 1.75–2.25 giờ, chưa đo trên Kaggle.
4. Kiểm tra log trước khi đọc kết quả:
   - `v4_ens_br_llm` phải ra T1 OOF khoảng 0.4076 / 0.4362, như lượt trước. Lệch rõ là gắn sai Input.
   - Dòng "Recall AR (train) của nhánh theo bản dịch", cột `mt2`: `bm25` khoảng 0.379 / 0.490 / 0.732 ở mức 50 / 100 / 600, `dense` khoảng 0.356 ở mức 50 (đo trên máy ngày 2026-12-23).
5. Đọc dòng **CẤU HÌNH THEO QUY TẮC**. Quy tắc đã ghi trong `PROGRESS.md` trước khi chạy; mọi phép so đều với `br_s10`:

   | Dòng này ghi | Khi nào | Nộp |
   |---|---|---|
   | `mt2` | Δ T1 AR của `mt2` có CI 90% trên 0 **và** T1 DE không giảm quá 0.003 | `exp_E4_mt2.zip` sau cùng |
   | `mt2_late` | `mt2` không đạt, và Δ T1 AR của `mt2_late` có **CI 95%** trên 0 **và** T1 DE không giảm quá 0.003 | `exp_E4_mt2_late.zip` sau cùng |
   | `v4_ens_br_llm` | cả hai không đạt | giữ bài đang có, nộp lại `exp_E4_v4_ens_br_llm.zip` của lượt v5.2.0 sau cùng |

   Bảng xếp hạng chỉ giữ bài nộp cuối, nên các bài nộp thử khác phải nộp trước. Nếu `mt2` đạt thì nhận `mt2`, dù `mt2_late` cao hơn. Không đổi ngưỡng, không ghép AR và DE từ hai hệ, không chọn theo điểm Codabench.

**Lượt gộp v5.4.0: `qwenft` + rerank hai lượt trên `E4`** (chỉ chạy **sau khi** có kết quả lượt `mt2`)

Notebook 08 v5.4.0 với `COMBO_BASE=""` cho kết quả như v5.3.1, nên dùng được cho lượt `mt2` ở trên.

1. Đọc dòng **CẤU HÌNH THEO QUY TẮC** của lượt `mt2`, rồi điền `COMBO_BASE`:

   | Dòng đó ghi | `COMBO_BASE` |
   |---|---|
   | `mt2` | `"mt2"` |
   | `mt2_late` | `"mt2_late"` |
   | `v4_ens_br_llm` | `"br_s10"` |

   Các khóa khác giữ nguyên. Điền sai nền thì log in CẢNH BÁO và lượt đó không được dùng để chọn cấu hình.
2. Gắn Input như lượt `mt2`, dùng output 08 của lượt `mt2`, và thêm:
   - **Dataset vector** đã dùng cho notebook 02 (có `vectors/jina`). Output notebook 02 không chứa vector nếu nó lấy từ Dataset này.
   - **Output 08 của lượt `V44` v5.0.0** (`cc27-v5.0.0-V44-20261220T073632306908Z`), để lấy lại 5 state LoRA.
3. Thời gian ước lượng, chưa đo: tối đa khoảng 7,5 giờ khi dùng lại được LoRA. Log có dòng `qwenft fold … nhóm` nghĩa là LoRA đang học lại, tổng có thể tới 11 giờ, sát giới hạn 12 giờ của Kaggle.
4. Đọc dòng **QUY TẮC LƯỢT GỘP**. ĐẠT thì nộp `exp_E4_<nền>_combo.zip` sau cùng; KHÔNG ĐẠT thì giữ cấu hình của lượt `mt2`. Quy tắc đầy đủ ở `PROGRESS.md`, mục đăng ký trước `combo` ngày 2026-12-23.

**Lượt v5.5.0: `mt2_full` trên `E4`** (chạy riêng, không bật cùng `COMBO_BASE`: hai phần cộng lại vượt ngân sách 11 giờ)

1. Tải bản mới của `notebooks/08_rerank_verify_submit.ipynb` lên Kaggle, GPU T4 x2, bật Internet.
2. Gắn Input như lượt `mt2`: output 00–06 và output 08 của lượt `mt2` (hoặc của lượt chạy sau nó). Không cần Dataset vector.
3. Trong `CONFIG` đặt `RUN_MT2_FULL=True`, giữ `COMBO_BASE=""`. Các khóa khác giữ nguyên.
4. Thời gian ước lượng khoảng 6 giờ, chưa đo. Hết ngân sách thì gắn output vừa lưu rồi chạy lại, phần đã chấm được dùng lại.
5. Kiểm tra log trước khi đọc kết quả:
   - `mt2` phải ra T1 OOF khoảng 0.4179 / 0.4334 như lượt trước. Lệch rõ là gắn sai Input.
   - Không có dòng "CẢNH BÁO: cache thiếu trọng số tinh chỉnh". Nếu có thì vẫn chạy được, nhưng các fold thiếu phải học lại nên lâu hơn.
6. Đọc dòng **QUY TẮC MT2_FULL**. ĐẠT khi Δ T1 AR so với `mt2` có CI 95% trên 0 và T1 DE không giảm quá 0.003. ĐẠT thì đưa `mt2_full` vào lượt gộp cuối; KHÔNG ĐẠT thì giữ `mt2`. Dòng "T1 AR khi scorer đứng riêng" chỉ để chẩn đoán.

**Lượt v5.6.0: `mt2_de` trên `E4`** (pool A đã đạt cổng ngày 2026-12-24)

1. Tải bản mới của `notebooks/08_rerank_verify_submit.ipynb` lên Kaggle, GPU T4 x2, bật Internet. Bản dịch DE thứ hai đi kèm notebook.
2. Gắn Input như lượt `mt2`: output 00–06 và output 08 của lượt `mt2` (hoặc của lượt chạy sau nó).
3. Trong `CONFIG` đặt `RUN_MT2_DE=True`, giữ `COMBO_BASE=""` và `RUN_MT2_FULL=False`.
4. Thời gian ước lượng khoảng 2 giờ, chưa đo (lượt `mt2` mất 1.9 giờ).
5. Kiểm tra log: `mt2` phải ra T1 OOF khoảng 0.4179 / 0.4334 như lượt trước. Lệch rõ là gắn sai Input.
6. Đọc dòng **QUY TẮC MT2_DE**. ĐẠT khi Δ T1 DE so với `mt2` có CI 95% trên 0 và T1 AR không giảm quá 0.003. ĐẠT thì đưa `mt2_de` vào lượt gộp cuối; KHÔNG ĐẠT thì giữ `mt2`.

`RUN_MT2_FULL` và `RUN_MT2_DE` bật cùng lúc được. Khi đó tổng khoảng 6 giờ (ước lượng), và mỗi thí nghiệm vẫn so riêng với `mt2`.

**Lượt v5.7.0: `t2_strong` trên `E4`** (nhãn Task 2 dùng Qwen3-14B 4-bit, thứ hạng giữ nguyên của `mt2`)

1. Tải bản mới của `notebooks/08_rerank_verify_submit.ipynb` lên Kaggle, GPU **T4 x2**, bật Internet.
2. Gắn Input như lượt `mt2`: output 00–06 và output 08 của lượt `mt2` (hoặc của lượt chạy sau nó).
3. Trong `CONFIG` đặt `RUN_T2_STRONG=True`, giữ `COMBO_BASE=""` và `RUN_MT2_FULL=False`. Bật cùng `RUN_MT2_DE` được; không bật cùng `COMBO_BASE`, vì chưa thử và dễ vượt ngân sách.
4. Thời gian ước lượng 3.5–4.5 giờ, chưa đo. Hết ngân sách thì gắn output vừa lưu rồi chạy lại, phần đã chấm được dùng lại.
5. Trong vài phút đầu, log phải có dòng `bitsandbytes … OK`. Nếu báo thiếu đĩa thì gắn Qwen3-14B từ Kaggle Models và điền `LOCAL_MODELS` như thông báo lỗi.
6. Kiểm tra `mt2` ra T2 OOF khoảng 0.5300 / 0.5416 và T1 khoảng 0.4179 / 0.4334 như các lượt trước.
7. Đọc dòng **QUY TẮC T2_STRONG**. ĐẠT khi Δ T2 e2e trung bình hai ngôn ngữ so với `mt2` có CI 95% trên 0. Cột Score của Codabench là T1 AR nên bài này sẽ có cùng điểm với `mt2`; muốn thấy khác biệt phải xem điểm Task 2 chi tiết.

**Lượt v5.8.0: `mlft` trên `E4`** (MiniLM tinh chỉnh trên bản dịch thứ hai; pool A đã đạt với hai seed ngày 2026-12-25)

1. Tải bản mới của `notebooks/08_rerank_verify_submit.ipynb` lên Kaggle, GPU **T4 x2**, bật Internet.
2. Gắn Input như lượt `mt2`: output 00–06 và output 08 của lượt `mt2` (hoặc của lượt chạy sau nó).
3. Trong `CONFIG` đặt `RUN_MLFT=True`, giữ `COMBO_BASE=""` và `RUN_MT2_FULL=False`. Khóa này tự chạy kèm `mt2_de`, nên không cần bật `RUN_MT2_DE` và có luôn dòng **QUY TẮC MT2_DE**.
4. Thời gian ước lượng 3–4 giờ, chưa đo. Hết ngân sách thì gắn output vừa lưu rồi chạy lại, phần đã học và đã chấm được dùng lại.
5. Kiểm tra log: `mt2` phải ra T1 OOF khoảng 0.4179 / 0.4334 như lượt trước. Lệch rõ là gắn sai Input.
6. Đọc dòng **QUY TẮC MLFT**. ĐẠT khi Δ T1 trung bình hai ngôn ngữ có CI 95% trên 0 và không ngôn ngữ nào giảm quá 0.003, so với cả `mt2_de` lẫn `mt2`. ĐẠT thì đưa `mlft` vào lượt gộp cuối; KHÔNG ĐẠT thì theo dòng **QUY TẮC MT2_DE**.

`RUN_MLFT` bật cùng `RUN_T2_STRONG` được (đã mock-test), nhưng tổng thời gian ước lượng 5–7 giờ.

**Lượt v5.9.0: `t2_q9` trên `E4`** (nhãn Task 2 từ điểm chấm sẵn của Qwen3.5-9B, thứ hạng giữ nguyên của `mt2`)

1. Tải bản mới của `notebooks/08_rerank_verify_submit.ipynb` lên Kaggle, GPU T4 x2, bật Internet. Điểm đi kèm notebook, không cần gắn thêm Input.
2. Gắn Input như lượt `mt2`. Trong `CONFIG` đặt `RUN_T2_Q9=True`. Khóa này gần như không tốn thêm thời gian, nên bật cùng `RUN_MLFT` hoặc `RUN_T2_STRONG` đều được.
3. Kiểm tra `mt2` ra T2 OOF khoảng 0.5300 / 0.5416 và T1 khoảng 0.4179 / 0.4334 như các lượt trước.
4. Đọc dòng **QUY TẮC T2_Q9**. ĐẠT khi Δ T2 e2e trung bình hai ngôn ngữ so với `mt2` có CI 95% trên 0. Nếu `t2_strong` cũng ĐẠT thì lấy bản có T2 OOF trung bình cao hơn.
5. Nếu log báo "điểm Task 2 chấm sẵn thiếu … cặp test" thì `t2_q9` bị bỏ, các thí nghiệm khác vẫn chạy bình thường. Giải nén gói kết quả vào `outputs/`, chạy lại `bash scripts/llm_gate/t2_local.sh` rồi `py -3.14 scripts/llm_gate/t2_local.py pack` trên máy có GPU để chấm thêm.

**Lượt v5.11.1: `mlft_rel` và `mlft_br` trên `E4`** (mỗi thí nghiệm một notebook riêng, nền và mốc đều là `mlft`)

1. Tải `notebooks/09_exp_llm_rel.ipynb` hoặc `notebooks/10_exp_mt2_br.ipynb` lên Kaggle, GPU **T4 x2**, bật Internet. Hai notebook độc lập, chạy song song trên hai tài khoản được.
2. Gắn Input cho cả hai: output 00, 01, 02, 03, 04, 05, 06 và **một** output 08 của phiên D hoặc phiên A (có trọng số `mlft` trong `cc27-cache`; thiếu thì notebook báo lỗi ở đầu phiên). Không cần sửa `CONFIG`.
3. Notebook 09: cổng 400 cặp chạy trước, khoảng 15–25 phút. Không đạt thì notebook tự dừng, không có ZIP; đó là kết quả hợp lệ, xem `submissions/rel_gate-*.json`. Đạt thì cả lượt khoảng 9–12 giờ; hết ngân sách thì gắn output vừa lưu rồi chạy lại.
4. Notebook 10: đo được 2,3 giờ (đã chạy 2026-12-27, không đạt). Báo lỗi ở bước tái lập nhánh cũ thì là sai Input hoặc sai phiên bản, không dùng kết quả.
5. Cả hai: dòng `MỐC mt2` và `MỐC mlft` đều phải là `KHỚP`, rồi mới đọc **QUY TẮC MLFT_REL** hoặc **QUY TẮC MLFT_BR**.

**Lượt v5.13.0: `mlft_seed` trên `E4`** (lặp lại `mlft` với seed tinh chỉnh 127 và 227)

1. Dùng `notebooks/11_exp_mlft_seed.ipynb`, GPU T4 x2, bật Internet; Input như notebook 09 và 10. Đo được 4,5 giờ (đã chạy 2026-12-27, lặp lại được).
2. `MỐC mt2` và `MỐC mlft` phải là `KHỚP`, rồi đọc **QUY TẮC MLFT_SEED**. Báo đủ cả ba seed; không chọn seed, không nộp hai bản mới.

**Lượt v5.14.0: `ml_only` trên `E4`** (lặp lại ablation 4 cột MiniLM của bản dịch thứ hai)

1. Dùng `notebooks/12_exp_ml_only.ipynb`, GPU T4 x2, bật Internet; Input như notebook 09, 10 và 11. Khoảng 2,5–3 giờ.
2. Đọc dòng `QUY TẮC ML_ONLY`; `MỐC mt2` và `MỐC mlft` phải `KHỚP`. Không nộp Codabench, không đổi cấu hình chính.

**Lượt v5.15.0 và v5.16.0: `ab_*` và `full_seed` trên `E4`**

1. Dùng `notebooks/13_exp_ablate.ipynb` (4–4,5 giờ) và `notebooks/14_exp_full_seed.ipynb` (5–5,5 giờ), GPU T4 x2, bật Internet; Input như notebook 12, cache phải là output 08 của **phiên D** (có điểm `mt2_full`). Hai notebook độc lập.
2. `MỐC mt2` và `MỐC mlft` phải `KHỚP`, rồi đọc sáu dòng `QUY TẮC ABLATE` hoặc dòng `QUY TẮC FULL_SEED`. Không nộp Codabench, không đổi cấu hình chính.

**Lượt v5.17.0 và v5.18.0: `src_*` và `fac_*` trên `E4`** (chỉ CPU)

1. Dùng `notebooks/15_exp_source_ablation.ipynb` (2,5–4 giờ) và `notebooks/16_exp_factorial.ipynb` (3–4 giờ), không bật GPU. Input chỉ cần output notebook 00 và output 08 của **phiên D** (`v5_store/features.parquet` và manifest). Hai notebook độc lập.
2. `MỐC mlft_full` phải `KHỚP lượt gốc`, rồi đọc bốn dòng `QUY TẮC SOURCE` hoặc `QUY TẮC FAC`; các dòng `MÔ TẢ` không phải kiểm định. Không nộp Codabench, không đổi cấu hình chính.

**Lượt v5.24.0 và v5.25.0: `rel27` (Qwen3.6-27B chấm lại top 20 cho Task 1)**

1. `notebooks/22_exp_rel27_rank.ipynb`, lượt một, không bật GPU, khoảng 20 phút. Input: output notebook 00 và output 08 của **phiên D**. `MỐC mlft_full` phải `KHỚP lượt gốc`. Output cần giữ: `submissions/rel27_pairs.json`.
2. `notebooks/23_exp_rel27_score.ipynb`, GPU T4 x2, bật Internet. Input: output notebook 00, notebook 17 và lượt một của notebook 22.
   - `HỢP LỆ (máy)` phải `ĐẠT`; không đạt thì notebook tự dừng.
   - Sau 40% claim train, đọc dòng `HỢP LỆ (điểm dừng giữa kỳ)`. Ghi `DỪNG` thì hết thí nghiệm, giữ `final_t2`.
   - Muốn chạy song song thì tạo hai kernel, một đặt `PART="A"`, một đặt `PART="B"`; mỗi nửa khoảng 10 giờ. Điểm dừng giữa kỳ chỉ có ở nửa A.
   - Hết giờ thì chạy lại đúng nửa đó, gắn thêm output của phiên trước.
3. Notebook 22, lượt hai, nên chạy ở một kernel mới. Input: như lượt một, thêm output lượt một và output cuối của notebook 23. Khoảng 40 phút CPU. Kết luận ở các dòng `QUY TẮC`.
4. `notebooks/24_exp_final_rel27.ipynb`, chỉ khi bước 3 ghi ĐẠT. GPU T4 x2, khoảng 2,7 giờ. Input như notebook 21, thêm output nửa B của notebook 23 và lượt hai của notebook 22. Đọc dòng `QUY TẮC FINAL_REL27`; việc nộp cần người dùng duyệt.

Trừ chỗ ghi "đo được", mọi thời gian ở mục này là ước lượng, chưa đo.

## 3. Đọc kết quả

**Notebook 06, bảng nhánh:** `gold_outside_base` là số cặp đúng nằm ngoài pool gốc 280 mà nhánh tìm được; `gold_only_here` là số cặp chỉ nhánh đó có. Nhánh có `gold_only_here` gần 0 thì khó giúp được gì.

**Notebook 06, bảng thí nghiệm:** recall của từng pool và Δ so với `V44` ở cùng kích thước 400. Dòng `V44` phải ra khoảng 0,795 / 0,840 (AR / DE); lệch nhiều là có Input sai.

**Notebook 07:** nhìn dòng `E5 - E5_control`, không nhìn `E5 - E4`. Xem thêm `share_searched`: gần 0 hoặc gần 1 nghĩa là `THRESHOLD` không phân biệt được claim nào. Khi đó đổi ngưỡng theo tỷ lệ này (không theo nhãn) rồi chạy lại; điểm LLM đã chấm được dùng lại.

**Notebook 08:** T1 và T2 OOF của từng thí nghiệm. So hai lần chạy:

```bash
python scripts/paper/compare_runs.py <manifest mới> <manifest mốc> v4_ens_llm
```

**Quy tắc chọn pool (đặt trước khi có kết quả):**

1. Cùng thí nghiệm rerank, so với pool `V44` đã chạy bằng notebook 08.
2. Nhận pool mới khi Δ T1 OOF trung bình hai ngôn ngữ có CI 90% nằm trên 0, như quy tắc đã dùng cho pool jina.
3. Không dùng điểm Codabench để chọn. Không chạy `08` cho mọi pool rồi lấy pool cao nhất: mỗi lần so thêm làm mức tăng OOF lạc quan hơn. Chỉ chạy cho pool có recall tăng rõ ở notebook 06.

## 4. Nên kỳ vọng gì

Ghi trước khi có T1 của V5, để không diễn giải theo kết quả. Các số recall đo trên máy ngày 2026-12-20 (chi tiết ở mục 7):

| Phần | Căn cứ đã có trong dự án | Kỳ vọng |
|---|---|---|
| HyDE trên dense | [Nghiên cứu 16-12](../research/2026-12-16/01_first_stage_retrieval.md) khuyên không dùng HyDE cho encoder mạnh | Có thể không giúp. Vì vậy có thêm `hyde_bm25`, đưa đoạn sinh ra vào BM25 |
| BM25-PRF (RM3) | Toàn corpus: thêm vào pool V4.4 làm recall tăng +0,008 [+0,003, +0,013] (CI 90%) | Tăng ít |
| Graph | Toàn corpus: thêm vào sau RM3 làm recall đổi −0,001 [−0,004, +0,002] (CI 90%); 24% claim không có thực thể nào | Thấp |
| ColBERT, SPLADE | Trên tập con 12.217 abstract, recall@50 cao hơn jina (bảng ở mục 7) | Đáng thử nhất, chưa đo trên toàn corpus |
| Recall pool tăng | v4.4: recall +0,069 nhưng R@10 chỉ +0,017 (L15 trong [`evidence.md`](../paper/evidence.md)) | Một phần nhỏ thành T1. Nút thắt hiện tại là xếp hạng |

## 5. Mô hình mới

| Dùng ở | Checkpoint | Giấy phép |
|---|---|---|
| SPLADE (01) | `prithivida/Splade_PP_en_v2` | Apache-2.0 (`naver/splade-v3` phải xin quyền và cấm thương mại nên không dùng) |
| Qwen3-Embedding (02) | `Qwen/Qwen3-Embedding-0.6B` | Apache-2.0 |
| jina (02, 05, 07) | `jinaai/jina-embeddings-v5-text-small` | CC-BY-NC 4.0 |
| ColBERT (04) | `colbert-ir/colbertv2.0` | MIT |
| LLM (05, 07, 08) | `Qwen/Qwen3-4B-Instruct-2507` | Apache-2.0 |

Revision của từng checkpoint được cố định trong `src/climatecheck/common/models.py`. Trích dẫn đã thêm vào `docs/paper/references.bib`.

## 6. Khác V4.4.1 ở đâu

- Notebook 08 giữ nguyên scorer, ranker và bộ gán nhãn của V4.4.1. Từ v5.1.0 có thêm nhóm feature `branches`, chỉ dùng trong các thí nghiệm `_br`: hạng, điểm và khoảng cách tới điểm đầu bảng của mỗi nhánh ngoài BM25 và e5, cùng 4 cột tổng hợp. Hai điểm khác: pool đọc từ notebook 06/07, và điểm phần mở rộng được lưu thêm theo từng cặp (`cc27-cache/pairs/`).
- Pool gốc 280 vẫn được tính lại trong 08 để khớp cache cũ. Nếu lệch notebook 06 quá 2% thì notebook dừng.
- Vị trí của ứng viên mở rộng trong pool được sắp bằng thứ tự không dùng nhãn, vì vị trí này là một feature của ranker.

## 7. Trạng thái kiểm chứng

Cập nhật 2026-12-22. **Notebook 08 đã chạy trên Kaggle với pool `V44`** (6 nhánh của V4.4) **và pool `E4`** (16 nhánh), đều đã nộp; kết quả ở [`PROGRESS.md`](../../PROGRESS.md). `E4` không tăng T1 OOF so với `V44`. `E5` cũng đã chạy: T1 OOF không hơn `E4`. **Chưa có điểm T1 cho `E0`, `E2`, `E3`.** Ngày 2026-12-22 có thêm OOF v5.1.0 của `V44`, `E1`, `E5`, `E5_control`: `E4` vẫn là pool được chọn, agent (`E5`) kém `E5_control`. Các thí nghiệm `_br` (v5.1.0) đã chạy trên pool `E4`: `v4_ens_br` tăng T1 OOF TB +0.0098 [+0.0042, +0.0155] (CI 90%), đạt quy tắc nhận; đã nộp bản `v4_ens_br_llm` (1139905), test T1 AR 0.4574 / DE 0.5193. Các thí nghiệm `no_*` (v5.2.0) đã chạy trên Kaggle và đã nộp (1145375–1145383): không họ nhánh nào đáng bỏ, cấu hình chính giữ nguyên. Bảng dưới ghi các phép thử trên máy.

| Phần | Đã kiểm tra | Chưa kiểm tra |
|---|---|---|
| Cả chuỗi 00 → 08 | Chạy các ô của đúng tệp `.ipynb` trên dữ liệu giả, CPU. Thử thêm: thiếu nhánh, hết ngân sách thời gian, sai tên cấu hình | Kaggle, 2 GPU, dừng giữa chừng khi đang dùng 2 GPU |
| 00, 01 (trừ SPLADE), 02 (trừ Qwen3), 03, 06 | Dữ liệu thật, toàn corpus, trên máy | |
| SPLADE, Qwen3-Embedding, 04, 05, 07 | Checkpoint thật, tập con 12.217 abstract và 132 claim, GPU 8 GB | Toàn corpus. LLM trong phép thử là Qwen3-0.6B, **không phải** bản 4B dùng trên Kaggle |
| 08, thí nghiệm `mt2` (v5.3.0) | Dữ liệu giả, CPU: 7 thí nghiệm cũ cho T1 từng claim và T2 trùng mã v5.2.0; 109 cột feature cũ trùng từng bit; cột mới ở dòng DE lặp đúng giá trị cũ; chạy tiếp từ cache; dừng khi tệp dịch bị sửa hoặc không khớp claim | Kaggle, dữ liệu thật |
| 08, thí nghiệm `mt2_late` (v5.3.1) | Dữ liệu giả, CPU: 12 thí nghiệm của v5.3.0 cho T1 từng claim, T2, Δ và CSV `br_s10`, `mt2` trùng; `*_mt2sub` bỏ đúng 19 cột và thêm đúng 19 cột; quy tắc chọn đúng ở 5 tình huống dựng sẵn | Kaggle, dữ liệu thật |
| 08, lượt gộp `combo` (v5.4.0) | Dữ liệu giả, CPU: `COMBO_BASE=""` trùng v5.3.1 ở cả 15 thí nghiệm và CSV; chạy thông cả ba nền; đổi nhãn fold 0 không làm đổi thứ gì dùng để đánh giá fold 0; feature khớp cách tính trực tiếp; quy tắc đúng ở 7 tình huống | Kaggle, dữ liệu thật |
| 08 | Dữ liệu giả. Với cùng cache và pool V4.4: bảng feature trùng từng bit, CSV của `ltr_*` và `rrf` trùng; `logreg_v4` và các ensemble lệch 6–13 trên 240 dòng do sai số số học của logistic regression | Pool khác `V44` |

**Recall của pool trên toàn corpus** (train, kích thước 400):

| Pool | AR | DE | Δ TB so với dòng trên [CI 90%] |
|---|---|---|---|
| `V44` | 0,7956 | 0,8402 | khớp V4.4 (0,7952 / 0,8399) |
| + RM3 | 0,8050 | 0,8468 | +0,0080 [+0,0033, +0,0128] |
| + graph | 0,8041 | 0,8456 | −0,0011 [−0,0042, +0,0019] |

**Recall@50 trên tập con** (dễ hơn nhiều so với toàn corpus, chỉ để so các nhánh với nhau):

| Nhánh | AR | DE |
|---|---|---|
| ColBERT | 0,931 | 0,935 |
| SPLADE | 0,911 | 0,932 |
| jina, truy vấn dịch | 0,903 | 0,877 |
| Qwen3-Embedding, truy vấn dịch | 0,880 | 0,857 |
| HyDE trên dense (LLM 0,6B) | 0,864 | 0,894 |
| HyDE trên BM25 (LLM 0,6B) | 0,790 | 0,916 |
| BM25 | 0,748 | 0,796 |

Với LLM 0,6B và `THRESHOLD=0.5`, agent coi mọi claim là đủ bằng chứng nên không tìm thêm. Đường tìm thêm chỉ được kiểm tra bằng cách ép ngưỡng lên 0,97. Với bản 4B thì chưa biết ngưỡng 0,5 có hợp lý không.

Chạy lại bộ kiểm tra trên dữ liệu giả: [`tests/mock/`](../../tests/mock/).
