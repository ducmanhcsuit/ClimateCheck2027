# Claim verification cho Task 2: kiến trúc, xuyên ngữ, fine-tune và tối ưu macro-F1 end-to-end trên 2×T4

- **Ngày:** 2026-12-16.
- **Phạm vi:** Task 2 của ClimateCheck 2027: gán Supports / Refutes / NEI cho cặp (claim AR/DE, abstract EN) trong top-10 của Task 1. Metric là macro-F1 end-to-end.
- **Tài liệu đã đọc trước khi viết:** `docs/research/2026-12-11/README.md`; mục 6 và các đề xuất Đ8–Đ10 của `docs/research/2026-12-11/03_reranking_and_verification.md`; phần cuối `PROGRESS.md`; `notebooks/archive/v3_src/07_scorers.py`, `08_finetune_oof.py`, `11_task2.py`, `01_config.py`; manifest phiên 4 `outputs/manifests/manifest-cc27-v3.0.0-20261215T114613098033Z.json`.
- **Không lặp lại:** báo cáo này không nhắc lại các số đã có ở mục 6 của file 03 (MultiVerS 72.5, mDeBERTa XNLI, ClimateSense, Ant Bridge, Qwen3-8B 0.794, …), trừ khi cần để so sánh. Báo cáo tập trung vào bốn phần mới:
  1. Phân tích OOF trên dữ liệu thật của phiên 4.
  2. Các model fact-checking 2025–2026 (LLM-AggreFact).
  3. Bằng chứng định lượng về translate-test.
  4. Công thức fine-tune và chi phí trên T4.
- **Trạng thái:** mọi mục trong "Đề xuất áp dụng" đều là **đề xuất**. Riêng phần phân tích OOF ở mục 2 là tính toán thật trên CPU, từ `features.parquet` của phiên 4 và nhãn train chính thức. Phần này chỉ dùng script tạm trong scratchpad; mình không sửa file nào trong repo.

**Ký hiệu mức kiểm chứng**

| Ký hiệu | Ý nghĩa |
|---|---|
| **[Đ]** | Đọc trực tiếp nguồn gốc: trang arXiv/ACL HTML hoặc PDF, model card HF, trang leaderboard |
| **[G]** | Gián tiếp: chỉ qua tóm tắt kết quả tìm kiếm hoặc nguồn bên thứ ba; chưa đọc bảng gốc |
| **[R]** | Tính trong repo hoặc từ artifact của repo |
| **[Ư]** | Ước lượng của mình, chưa đo |

---

## 0. Tóm tắt các phát hiện chính

1. **[R] Phiên 4 đã có kết quả `nliFT`, nhưng `PROGRESS.md` chưa ghi.**
   - Manifest `…20261215T114613…` cho `ltr_ft_nliFT` OOF Task 2 e2e AR **0.4577** / DE **0.4926**.
   - `ltr_ft` (cùng họ ranker, nhãn bằng `nli0`) chỉ được 0.4045 / 0.4371.
   - Như vậy chỉ fine-tune 2 layer cuối DeBERTa-v3-base đã tăng khoảng **+0.05** ở cả hai ngôn ngữ. Đây là cải tiến Task 2 lớn nhất từ trước tới nay.
2. **[R] Hiệu chỉnh trong `11_task2.py` chưa nhắm đúng metric.**
   - Hiện tại: chọn `(window, neutral_bias)` trên **mọi** cặp judged, như thể retrieval hoàn hảo, và tối đa `macro + weighted`.
   - Metric thật: cặp gold ngoài top-10 bị tính là NEI. Khi tối ưu đúng metric e2e (nested CV theo fold), bias tối ưu **đẩy mạnh về S/R**: khoảng +1.25…+1.5 log cho Supports và +1.75…+2.0 cho Refutes, so với NEI.
   - Mức tăng ước lượng (OOF nested, proxy ranker): `nliFT` **+0.015 AR / +0.010 DE**; `nli0` **+0.037 / +0.041**.
   - Vùng tối ưu khá phẳng, nên ít rủi ro overfit.
   - Điều này khớp với lý thuyết: ngưỡng tối ưu cho F1 bằng một nửa F1 tối ưu (Lipton et al. 2014).
3. **[R] Trần của Task 2 với retrieval hiện tại.**
   - Nếu nhãn của mọi cặp đã truy hồi đều đúng, e2e chỉ đạt **≈0.61 AR / 0.62 DE**. Hiện tại là 0.46–0.49.
   - Trong khoảng cách đó, khoảng 0.10 nằm ở việc phân biệt đúng S/R trên các cặp evidentiary, và khoảng 0.04 ở việc nhận ra NEI.
   - Lỗi chính hiện nay:
     - 48% cặp NEI đã truy hồi bị đoán là Supports.
     - 17% cặp Refutes bị đoán là Supports, 23% bị đoán là NEI.
4. **[R] Stacking thêm tín hiệu relevance gần như không giúp e2e.**
   - Đã thử stacking thêm Qwen/BGE/MiniLM/hạng vào bộ phân loại. F1 của NEI trên cặp judged tăng (0.36 → 0.47–0.50), nhưng e2e sau hiệu chỉnh gần như không đổi (±0.002).
   - Tỉ lệ NEI trong top-10 có tăng theo hạng (18% ở hạng 1–2, 32% ở hạng 6–10), nhưng metric e2e không thưởng cho việc đoán NEI.
   - Kết luận: "tài liệu hạng thấp nên nghiêng về NEI" **không đáng làm**.
5. **[Đ] Encoder NLI fine-tune vẫn là lựa chọn tốt nhất về giá/hiệu năng trong miền này.**
   - Trên ClimateCheck 2025, DeBERTa-v3-large (khởi tạo từ checkpoint MoritzLaurer mnli-fever-anli-ling-wanli) fine-tune đạt weighted-F1 **0.683**. Cùng model zero-shot chỉ đạt **0.104**.
   - Cùng kiến trúc nhưng khởi tạo từ `nli-deberta-v3-large` (SNLI+MNLI) chỉ đạt 0.602. Vậy checkpoint khởi tạo giá trị khoảng 8 điểm.
   - Qwen3-14B không reasoning đạt 0.597, có reasoning 0.716 nhưng tốn 12.2 s/claim trên H100.
6. **[Đ] Các model đứng đầu LLM-AggreFact không thay được NLI 3 lớp.** MiniCheck, FactCG, Bespoke-MiniCheck-7B và HHEM đều là **phân loại nhị phân** (grounded hay không), nên không tách được Refutes khỏi NEI. Bespoke-MiniCheck-7B (77.4 BAcc, cao nhất trong nhóm open-weight ≤8B) dùng license **CC BY-NC 4.0**. FactCG-DeBERTa-L (MIT, 0.4B) đạt 75.6–77.2. Các model này chỉ hợp làm feature phụ.
7. **[Đ] Translate-test với encoder tiếng Anh mạnh thắng model đa ngữ trên NLI.**
   - XNLI (Artetxe et al. 2023): DeBERTaV3 translate-test đạt **86.7** (bản cải tiến; vanilla 81.0). XLM-R zero-shot chỉ đạt 80.1, XLM-R translate-train 84.3.
   - Trong repo, `mt_nllb13b` tăng Task 2 AR trên test +0.022 [R], cho thấy chất lượng dịch là nút cổ chai của AR.
   - Kết luận: giữ view EN làm chính, model đa ngữ trên claim gốc chỉ làm thành viên phụ.
8. **[Đ] Với khoảng 1k mẫu, LLM QLoRA chỉ hơn encoder chút ít; dữ liệu nhiều hơn quan trọng hơn kích thước model.**
   - HealthVer: Mistral-7B QLoRA đạt 65.2 macro-F1, BioLinkBERT 62.4. BioLinkBERT train trên 10.6k mẫu đạt 81.9.
   - SciFact có artifact cấu trúc (NEI không có evidence) làm phồng điểm in-domain. Chuyển miền SciFact→HealthVer chỉ còn 31–44 F1.
9. **[Đ/G] Không đổi sang ModernBERT-large hay mmBERT.**
   - Khi kiểm soát dữ liệu, DeBERTaV3 vẫn hơn ModernBERT về hiệu năng và hiệu quả mẫu [G].
   - ModernBERT-large GLUE 90.4, DeBERTaV3-large 91.4 [Đ]. Lợi thế tốc độ ×2 dựa vào FA2/unpadding, mà T4 không hỗ trợ.
   - mmBERT chỉ có bản small/base; XNLI ar 74.5 / de 79.6 [Đ].
10. **[R] Có chỗ tối ưu chi phí rõ.**
    - NLI trong repo đang chạy **FP32** (`04_views.py`: `role == "nli"` → float32).
    - `nliFT` chấm cả cascade top-30 cộng 2 lượt (full + window) cho mọi fold: khoảng 97k cặp × 2 lượt, trong khoảng 48 phút trên 2×T4.
    - Task 2 thực chất chỉ cần chấm cặp judged của train (OOF) và top-10/15 của test.
    - Với cách giảm này, DeBERTa-v3-large full fine-tune 5 fold có thể nằm trong khoảng **1.2–2 giờ GPU** [Ư].

**Top-3 đề xuất** (chi tiết ở mục 9):

| # | Đề xuất | Kỳ vọng ΔT2 e2e | GPU | Độ chắc chắn |
|---|---|---|---|---|
| ĐX1 | Hiệu chỉnh bias S/R theo đúng metric e2e, theo ngôn ngữ, nested CV; tách lựa chọn verifier Task 2 khỏi ranker | +0.010–0.020 (nliFT) | 0 | **Cao** trên OOF (đã đo bằng proxy); trung bình khi chuyển sang test |
| ĐX2 | DeBERTa-v3-large-mnli-fever-anli-ling-wanli fine-tune toàn bộ, 5 fold OOF, view EN `nllb13`, chỉ chấm judged + top-15 test | +0.015–0.04 [Ư] | 1.2–2 giờ | Trung bình (có bằng chứng ngoài: EFC 2025; chưa đo trong repo) |
| ĐX3 | Thêm mDeBERTa-v3-base-2mil7 fine-tune trên claim gốc và/hoặc logit zero-shot của Qwen3-8B/4B, stacking OOF rồi hiệu chỉnh e2e | +0–0.02 [Ư], AR lợi nhiều hơn | 0.5–1.5 giờ | Thấp–trung bình |

---

## 1. Hiện trạng trong repo (đã đối chiếu)

| Thành phần | Cài đặt hiện tại | Nguồn |
|---|---|---|
| `nli0` | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` zero-shot. Premise = abstract (full + window theo câu), hypothesis = claim **EN** (`english[k]`, view `nllb13`). Chấm cascade top-30 + mọi cặp judged | `07_scorers.py` |
| `nliFT` | Cùng model; fine-tune **2 layer cuối**, 2 epoch, lr 1e-5, batch 4, **không warmup/scheduler**, CE có trọng số `sqrt` (clip 0.5–2). 5 fold GroupKFold theo `claim_id`. Test lấy trung bình **xác suất** của 5 fold | `08_finetune_oof.py`, `01_config.py` |
| Hiệu chỉnh T2 | Grid `window ∈ {0, .25, .5}` × `neutral_bias ∈ {-.5, 0, .5}`. Chọn bằng `macro_f1 + weighted_f1` trên **mọi cặp judged của train** (không phải e2e), một bộ chung cho AR/DE | `11_task2.py` |
| Kết quả phiên 4 | `nli0`: window .5, bias −.5 (biên grid). `nliFT`: window .25, bias 0. Judged macro-F1 của `nliFT` = 0.624 | manifest phiên 4 [R] |
| OOF e2e T2 | `ltr_ft` (`nli0`) 0.4045 / 0.4371; `ltr_ft_nliFT` **0.4577 / 0.4926** (AR/DE). Khoảng tin cậy so với `rrf_v2_qwen` nằm hẳn trên 0 (log) | manifest + `v3_logs/pipeline.log` [R] |
| Dtype | NLI được nạp FP32 cả khi suy luận | `04_views.py` dòng 15 [R] |
| Thời gian | Huấn luyện `nliFT` khoảng 4.6 phút/fold (phiên 3). Chấm `nliFT` 96,879 cặp × 2 lượt trong ≤ 2,876 s trên 2×T4 (phiên 4) | `PROGRESS.md`, manifest [R] |

**Chưa ghi vào `PROGRESS.md`:** phiên 4 (`cc27-v3.0.0-20261215T114613098033Z`) đã chạy xong và xuất 12 ZIP, trong đó có `ltr_ft`, `ltr_ft_nliFT`, `rrf_ft_qwen`. Người phụ trách nhật ký nên thêm mục cho phiên này. Mình không sửa `PROGRESS.md` theo yêu cầu.

---

## 2. Phân tích OOF Task 2 trên dữ liệu thật (mới, chỉ dùng CPU) [R]

### 2.1 Phương pháp

- **Dữ liệu:**
  - `outputs/results (1)/v3_store/features.parquet` của phiên 4: 535,360 cặp pool, có `nli0_*` và `nliFT_*` (OOF), cùng điểm Qwen/BGE/MiniLM.
  - Nhãn 3 lớp lấy từ `data/raw/claims/{ar,de}/train.parquet`: 3,023 cặp mỗi ngôn ngữ.
- **Proxy ranker:** OOF của LTR không được lưu, nên mình dựng một proxy gần `logreg_all` + ft + nliFT: logistic regression pointwise trên toàn bộ feature, cross-fit theo `fold`, lấy top-10 mỗi claim. Tỉ lệ cặp S/R lọt vào top-10 của proxy là 0.436 (AR) / 0.466 (DE).
- **Metric e2e:** giống `11_task2.py` và trang Evaluation. Tính trên **mọi** cặp gold; cặp gold ngoài top-10 được tính là dự đoán NEI.
- **Độ trung thực của proxy:** với hiệu chỉnh hiện tại, proxy cho `nliFT` 0.4597 / 0.4868, so với manifest 0.4577 / 0.4926. Chênh lệch nhỏ, nên các *mức chênh* giữa biến thể đủ tin cậy.
- **Hạn chế:**
  - Trong `features.parquet`, NLI của cặp judged nằm ngoài cascade top-30 bị che (chống leakage cho LTR). Có 6.9% cặp judged trong top-10 bị che; mình ép các cặp này thành NEI cho **mọi** biến thể. Pipeline thật có chấm bổ sung các cặp này, nên số tuyệt đối thật nhỉnh hơn.
  - Số dưới đây là của proxy, không phải của LTR nộp bài.
- **Hiệu chỉnh nested:** tại mỗi fold f, chọn `(bS, bR)` trên grid [−3, 3] bước 0.25 (bias NEI = 0), tối đa e2e macro-F1 trên 4 fold còn lại, rồi áp lên fold f.

### 2.2 Kết quả e2e macro-F1 (OOF, proxy ranker)

| Bộ phân loại / hiệu chỉnh | AR | F1 S/R/N (AR) | DE | F1 S/R/N (DE) |
|---|---:|---|---:|---|
| `nli0`, hiệu chỉnh hiện tại (w .5, bN −.5) | 0.4054 | .354/.276/.586 | 0.4267 | .370/.319/.591 |
| `nli0` + bias e2e nested (chung) | 0.4424 | .442/.302/.583 | 0.4681 | .470/.343/.591 |
| `nliFT`, hiệu chỉnh hiện tại (w .25, bN 0) | 0.4597 | .466/.321/.593 | 0.4868 | .497/.359/.605 |
| `nliFT` + bias e2e nested (chung AR+DE) | 0.4699 | .496/.329/.586 | 0.4958 | .518/.375/.594 |
| **`nliFT` + bias e2e nested (theo ngôn ngữ)** | **0.4745** | .501/.337/.585 | **0.4965** | .524/.376/.589 |
| Stack LR (nliFT) + bias nested | 0.4707 | | 0.4915 | |
| Stack LR (nliFT + nli0) + bias nested | 0.4731 | | 0.4898 | |
| Stack LR (nliFT + nli0 + Qwen/BGE/MiniLM z + điểm proxy) + bias nested | 0.4732 | | 0.4924 | |
| Mọi cặp truy hồi → Supports | 0.3588 | | 0.3616 | |
| **Trần:** nhãn gold cho mọi cặp đã truy hồi | **0.6063** | .602/.533/.684 | **0.6232** | .611/.568/.690 |
| Trần một phần: S/R gold đúng, cặp NEI theo `nliFT` | 0.5634 | | 0.5825 | |

**Bias tối ưu in-sample cho `nliFT`:** AR (bS 1.25, bR 2.0), DE (1.5, 1.75). Vùng tối ưu phẳng:

| bS \ bR | 0 | 1.0 | 1.5 | 2.0 | 2.5 |
|---|---:|---:|---:|---:|---:|
| 0 | .4597 / .4868 | .4677 / .4890 | .4725 / .4893 | .4688 / .4895 | .4616 / .4858 |
| 1.0 | .4741 / .4883 | .4764 / .4973 | .4814 / .4942 | **.4823** / .4958 | .4810 / .4924 |
| 1.5 | .4746 / .4915 | .4774 / .4966 | .4786 / **.4995** | .4802 / .4957 | .4805 / .4950 |

Mỗi ô ghi AR / DE, là e2e in-sample.

**Ma trận nhầm lẫn của `nliFT` trên các cặp judged trong top-10** (gộp AR+DE, chuẩn hóa theo hàng gold):

| Gold \ Dự đoán | Hiệu chỉnh hiện tại: N | R | S | Bias (1.25, 2.0): N | R | S |
|---|---:|---:|---:|---:|---:|---:|
| NEI | .391 | .127 | .482 | .139 | .260 | .602 |
| Refutes | .233 | .601 | .166 | .044 | .741 | .216 |
| Supports | .161 | .032 | .807 | .037 | .071 | .892 |

**Phân bố nhãn:**
- Trong các cặp judged đã truy hồi: S 58%, R 17%, NEI 25%.
- Trong toàn bộ cặp judged: S 46%, R 15%, NEI 39%.
- NEI tăng theo hạng trong top-10: AR 18% / 26% / 32% ở các nhóm hạng 1–2 / 3–5 / 6–10; DE 18% / 25% / 33%. Refutes gần như không đổi theo hạng (15–19%).

### 2.3 Diễn giải

- **Vì sao bias đẩy về S/R:**
  - Cặp NEI gold không được truy hồi tự động thành "đúng NEI". Do đó F1 của NEI khá cao (khoảng 0.59) và ít nhạy với quyết định trên các cặp đã truy hồi.
  - Ngược lại, recall của S và R bị chặn bởi R@10 (khoảng 0.44–0.47), nên mỗi cặp S/R truy hồi được mà gán sai thành NEI là mất trắng.
  - Theo Lipton et al. (2014), với xác suất đã hiệu chuẩn, ngưỡng tối ưu cho F1 là F1*/2. Với F1 của S khoảng 0.5, ngưỡng hợp lý là khoảng 0.25, thấp hơn nhiều so với argmax.
- **Grid hiện tại quá hẹp và sai mục tiêu.** `nli0` chọn bias −0.5, đúng ở biên grid. Tối ưu e2e thật nằm ở bias S/R khoảng +3 (biên grid mới).
- **Dư địa lớn nhất là phân biệt S/R** (+0.10 lên trần một phần), chứ không phải phát hiện NEI. Vì vậy:
  - Nâng chất lượng verifier (ĐX2) đáng giá hơn mọi trick hậu xử lý.
  - Hạng hoặc relevance không giúp phân biệt S với R.
- **Retrieval vẫn là trần của Task 2.** Ngay cả với nhãn hoàn hảo, e2e chỉ khoảng 0.61. Mọi mức tăng R@10 ở Task 1 cũng nâng trần Task 2.

---

## 3. Câu hỏi 1: Kiến trúc verification mạnh nhất vừa T4

### 3.1 Encoder NLI tiếng Anh (dùng với claim đã dịch sang EN)

| Model | Tham số | License | Nhãn | Số liệu | Ghi chú T4 |
|---|---|---|---|---|---|
| [MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) | 435M | MIT [Đ] | 3 | MNLI-m .912, ANLI .702, LingNLI .87, WANLI .77. Train 885k cặp, 4 epoch, lr 5e-6, batch 32, warmup .06, fp16. Tác giả ghi train lâu hơn thì overfit [Đ] | Vừa 1 T4 khi full fine-tune (fp16 AMP, batch 4–8 + tích lũy gradient) [Ư] |
| [sileod/deberta-v3-large-tasksource-nli](https://huggingface.co/sileod/deberta-v3-large-tasksource-nli) | 435M | Apache-2.0 [G] | 3 | Đa nhiệm 600 task tasksource; chưa đọc bảng số | Như trên. Tập dữ liệu train rộng, có thể chứa Climate-FEVER hoặc SciFact (không phải ClimateCheck; model ra đời trước 2025) |
| [tasksource/ModernBERT-large-nli](https://huggingface.co/tasksource/ModernBERT-large-nli) | 395M | Apache-2.0 [Đ] | 3 | MNLI .89, ANLI r1/r2/r3 .72/.54/.55, WANLI .77 [Đ] | Không có FA2 trên T4 nên mất phần lớn lợi thế tốc độ |
| [tasksource/deberta-base-long-nli](https://huggingface.co/tasksource/deberta-base-long-nli) | 184M | Apache-2.0 [Đ] | NLI | Context 1280; doc-nli .90, ANLI a1 .633 [Đ] | Hữu ích nếu muốn bỏ window: khoảng 10–15% abstract dài hơn 512 token [R] |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (đang dùng) | 184M | MIT | 3 | Trên ClimateCheck: OOF judged macro-F1 0.624 sau khi fine-tune 2 layer [R] | Đang chạy FP32 |

**So sánh kiến trúc:**
- ModernBERT-large có GLUE 90.4, DeBERTaV3-large 91.4. ModernBERT nhanh gấp khoảng 2 lần (52.3k so với 24.6k token/s trên RTX 4090), nhưng nhờ unpadding + FlashAttention [Đ, Warner et al. 2024].
- Antoun et al. (2025) cho thấy khi pretrain cùng dữ liệu, DeBERTaV3 thắng ModernBERT về điểm benchmark và hiệu quả mẫu [G].
- Ettin (2025): ở cùng kích thước, encoder hơn decoder trên MNLI, ví dụ 400M: 91.3 so với 88.2 [G, chưa rõ thiết lập].

→ **Encoder tiếng Anh tốt nhất vừa T4 vẫn là DeBERTa-v3-large**, khởi tạo từ checkpoint MoritzLaurer (đã thấy FEVER-NLI/ANLI/WANLI).

### 3.2 Bằng chứng trong miền: ClimateCheck 2025 Subtask II (Upravitelev et al., SDP 2025) [Đ, đọc PDF]

| Hệ thống (H100) | s/claim | Weighted-F1 |
|---|---:|---:|
| DeBERTa-v3-large-mnli-fever-anli-ling-wanli **fine-tune** ClimateCheck | 0.032 | **0.683** |
| Cùng model, zero-shot | 0.032 | 0.104 |
| nli-deberta-v3-large (SNLI+MNLI) fine-tune | 0.032 | 0.602 |
| nli-deberta-v3-large, zero-shot | 0.032 | 0.289 |
| Phi-4 14B zero-shot | 0.729 | 0.660 |
| Qwen3-14B có reasoning | 12.229 | 0.716 |
| Qwen3-14B không reasoning | 0.363 | 0.597 |
| Qwen3-1.7B (reasoning) | 9.176 | 0.646 |

**Công thức của họ:**
- Claim [SEP] abstract.
- Dừng khi metric dev không tăng (8 epoch).
- Chọn model theo `Acc_min = min(acc_S, acc_R, acc_NEI)`.
- Chạy nhiều seed và lấy model có Acc_min cao nhất.

**Lưu ý:** checkpoint họ công bố (`xplainlp/…-climatecheck`) đã train trên claim tiếng Anh ClimateCheck, thuộc vùng xám theo quy tắc 2027 (xem mục 8). Chỉ được dùng *công thức*, không dùng *checkpoint*.

**ClimateCheck 2026 Task 1.2** (overview, [Đ]):
- Baseline DeBERTa fine-tune trên MNLI/ANLI/LingNLI/WANLI/FEVER-NLI + ClimateCheck, chọn theo min-accuracy từng nhãn: weighted-F1 0.679.
- ClimateSense (gpt-oss-120b zero-shot): 0.740.
- DFKI-IML (GPT-4o-mini / Phi-3-Medium / Mistral-Nemo zero-shot): 0.620. Đội này đoán 39% Refutes thành Supports.
- Lỗi phổ biến nhất: NEI bị đoán thành Supports (baseline 29%, ClimateSense 27%, DFKI 48%). Repo của mình cũng mắc đúng lỗi này (mục 2.2).

### 3.3 Model fact-checking chuyên biệt 2024–2026 (LLM-AggreFact)

Leaderboard [llm-aggrefact.github.io](https://llm-aggrefact.github.io/) [Đ, trang không ghi ngày cập nhật; hiển thị 23/51 model]:

| Model | Kích thước | Avg BAcc | ClaimVerify | FactCheck | License | Nhãn |
|---|---|---:|---:|---:|---|---|
| GauntletScore / nimble-v4-max / Decido-1 Grounding / Clef | —/27B | 79.0–79.5 | 75.9–80.0 | 76.4–80.9 | Phần lớn đóng hoặc 27B | — |
| Granite Guardian 3.3 | 8B | 76.5 | 75.9 | 76.1 | chưa kiểm | nhị phân |
| **Bespoke-MiniCheck-7B** | 7B (InternLM2.5-7B) | **77.4** | 75.3 | 77.7 | **CC BY-NC 4.0** [Đ] | nhị phân |
| GPT-4o-2024-05-13 | — | 75.9 | 69.0 | 77.5 | đóng | — |
| **FactCG-DeBERTa-L** | 0.4B | 75.6 (77.2 khi tune ngưỡng, theo paper) | 78.5 | 72.1 | MIT [Đ] | nhị phân |
| MiniCheck-Flan-T5-L | 0.8B | 75.0 | 74.6 | 74.7 | MIT [Đ] | nhị phân |
| HHEM-2.1-Open (flan-t5-base) | ~0.25B | AggreFact-SOTA 76.55 (bảng khác) | — | — | Apache-2.0 [Đ] | nhị phân, chỉ tiếng Anh |

**Hàm ý:**
- Các model này học câu hỏi "document có *hỗ trợ đầy đủ* câu này không", nên không có lớp Refutes.
- Với Task 2, lỗi quan trọng nhất là S↔R và NEI→S. Một xác suất "supported" có thể giúp giảm NEI→S, nhưng không giúp nhận ra Refutes.
- Dữ liệu train là các claim tổng hợp sinh ra từ document (C2D/D2C, CG2C), không phải claim mạng xã hội về khoa học.
- **Không dùng làm verifier chính.** FactCG-DeBERTa-L (MIT, 0.4B, rẻ) có thể làm một feature stacking ở mức P3.
- Bespoke-7B vướng license NC và tốn GPU, không đáng.

### 3.4 LLM nhỏ làm classifier

| Bằng chứng | Kết quả |
|---|---|
| EFC 2025 (bảng ở 3.2) | Zero-shot không reasoning (Qwen3-14B 0.597) **thua** DeBERTa-large fine-tune (0.683). Muốn hơn phải bật reasoning (0.716), tốn khoảng 380 lần thời gian. Trên T4 không khả thi cho khoảng 10k cặp |
| Kumar 2026 ([2606.12854](https://arxiv.org/html/2606.12854v1)) [Đ] | QLoRA (r16, α32, lr 2e-4, 3 epoch, len 1024, NF4, paged AdamW 8-bit; tác giả ghi "fp16 fallback on T4"), 1,008 mẫu. HealthVer macro-F1: Mistral-7B **65.2**, Phi-3-mini 65.1, Qwen2.5-3B 53.6, BioLinkBERT 62.4, GPT-4o zero-shot 53.2, GPT-5 42.4. BioLinkBERT với 10,590 mẫu đạt **81.9**. SciFact: NEI F1 = 100% do artifact (NEI không có evidence); chuyển miền SciFact→HealthVer 31.5–44.4 |
| [2611.03093](https://arxiv.org/abs/2611.03093) [Đ, chỉ abstract] | Qwen3-8B 0.794 macro-F1, so với DeBERTa-v3-base-mnli-fever-anli **zero-shot** 0.316. Đây là so với NLI *không fine-tune*, nên không chứng minh LLM hơn NLI fine-tune. Rule "đồng ý mới gán S/R" làm giảm điểm |
| Kaggle LMSYS 2024 (hạng 1) | Gemma-2-9B, GPTQ 8-bit, data parallel trên 2×T4 [G, slide bên thứ ba]. Chứng tỏ suy luận LLM 9B làm classifier trên 2×T4 là khả thi |

**Kết luận:**
- Với 3,023 cặp (6k nếu tính hai bản dịch), QLoRA 7–8B có thể ngang hoặc hơn encoder một chút, nhưng cần 5 fold OOF.
- Trên T4 ước lượng **> 5 giờ** [Ư] (mục 7), vượt ngân sách.
- **LLM zero-shot lấy logit nhãn** thì rẻ (không cần fold, chỉ khoảng 10k cặp) và là nguồn đa dạng cho stacking. Đây là cách duy nhất nên dùng LLM trong 19 ngày còn lại.

**License và ngôn ngữ của LLM:**
- Qwen3: Apache-2.0 [Đ]; 119 ngôn ngữ, có **Levantine Arabic** và German [Đ, blog Qwen3].
- Gemma 3 (Gemma Terms of Use) và Llama 3.x (Llama Community License): license riêng, chưa đọc lại trong phiên này.

### 3.5 MultiVerS / long-context joint rationale + label

Bảng 2 của MultiVerS (đọc PDF, [Đ]):
- Fully-supervised, abstract-level F1: HealthVer **77.6**, COVIDFact **77.3**, SciFact 72.5.
- Zero-shot: 30.7 / 47.2 / 46.7.
- Few-shot (45 mẫu): 54.7 / 69.7 / 63.3.

Ablation:
- Pretrain trên FEVER + dữ liệu khoa học weak-label giúp mạnh ở zero/few-shot. Ở fully-supervised, bỏ pretrain chỉ kém khoảng 9%; dùng FEVER-only "chỉ hơi kém" FEVER+SCI.
- Longformer chỉ giúp SciFact (27% mẫu vượt 512 token).
- Gộp ba tập đích để train **không** cải thiện.

**Với ClimateCheck:**
- Median abstract khoảng 1,540 ký tự (≈330 token), p90 khoảng 2,670 ký tự (≈570 token) [R]. Cửa sổ window hiện có đã xử lý phần dài.
- Ta không có rationale annotation.
- Longformer-large không có lợi thế so với DeBERTa-v3-large.

→ **Không triển khai MultiVerS.**

### 3.6 Tổng hợp benchmark (chỉ các số mới so với file 03)

| Benchmark | Thiết lập | Kết quả | Nguồn |
|---|---|---|---|
| HealthVer | MultiVerS full / few / zero | 77.6 / 54.7 / 30.7 (abstract F1) | [Đ] MultiVerS PDF |
| COVID-Fact | MultiVerS full / few / zero | 77.3 / 69.7 / 47.2 | [Đ] |
| HealthVer (resplit) | QLoRA Mistral-7B, 1k mẫu / BioLinkBERT 10.6k mẫu | 65.2 / 81.9 macro-F1 | [Đ] 2606.12854 |
| SciFact | Fine-tune 1k mẫu (Mistral / BioLinkBERT) | 88.4 / 87.5, có artifact | [Đ] 2606.12854 |
| ClimateCheck 2025 SII | DeBERTa-v3-large fine-tune / zero-shot | 0.683 / 0.104 weighted-F1 | [Đ] Upravitelev |
| ClimateCheck 2026 T1.2 | baseline DeBERTa fine-tune / gpt-oss-120b | 0.679 / 0.740 weighted-F1 | [Đ] overview |
| LLM-AggreFact | FactCG-DBT / MiniCheck-FT5 / Bespoke-7B | 75.6 / 75.0 / 77.4 BAcc | [Đ] leaderboard |
| Climate-FEVER | Không tìm được leaderboard 3 lớp cập nhật 2025–2026 | — | [G] |

---

## 4. Câu hỏi 2: Claim gốc + model đa ngữ hay bản dịch EN + model EN mạnh?

| Bằng chứng | Số liệu |
|---|---|
| Artetxe et al. 2023, XNLI, MT = NLLB-3.3B [Đ] | XLM-R zero-shot **80.1**; XLM-R translate-train 84.3; XLM-R translate-test vanilla 79.3 / cải tiến 84.6; RoBERTa translate-test vanilla 79.9 / cải tiến 85.9 / **chỉ round-trip MT dữ liệu train: 85.2**; **DeBERTaV3 translate-test vanilla 81.0 / cải tiến 86.7**. Tác giả lưu ý cách tốt nhất "highly task dependent" trên 6 task |
| mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 [Đ] | XNLI ar .794 / de .824 / en .871: AR thấp hơn EN 7.7 điểm, DE thấp hơn 4.7 điểm. Chỉ khoảng 10% dữ liệu train là cặp xuyên ngữ (hypothesis một ngôn ngữ, premise ngôn ngữ khác), đúng dạng của ta (claim AR/DE, abstract EN) |
| mmBERT (2025) [Đ] | XNLI base: ar 74.5, de 79.6, en 85.9. EuroBERT-210m: ar 66.8, de 72.5. Thiết lập khác model card mDeBERTa nên không so trực tiếp |
| Vykopal et al., Findings EMNLP 2025 [G] | Với claim matching đa ngữ bằng LLM, dịch sang EN giúp ngôn ngữ ít tài nguyên và chữ không Latin, nhất là với LLM ≤10B |
| Trong repo, v2.2 ablation [R] | NLLB-600M → 1.3B: Task 2 AR test +0.0216 (judged macro-F1 +0.0275), DE +0.0089. Bản dịch AR tốt hơn giúp trực tiếp |

**Kết luận:**
1. **View EN + DeBERTa-v3-large là xương sống.** Khoảng cách model (MNLI .912 so với .871 ở EN; ANLI .702) lớn hơn tổn thất do dịch, nhất là với DE.
2. **"Mismatch mitigation" của Artetxe đã có sẵn:** ta fine-tune trên claim *đã dịch bằng chính NLLB*, nên phân phối train và test khớp nhau. Phần tăng tương ứng trong paper là 79.9 → 85.2 với RoBERTa.
3. **AR là nơi model đa ngữ có thể bổ sung.** Levantine qua NLLB vẫn yếu. Một thành viên mDeBERTa (claim gốc + abstract EN), fine-tune OOF rồi stacking, là phép thử rẻ. Chọn theo OOF **riêng từng ngôn ngữ**; có thể giữ ensemble chỉ cho AR.
4. Bản dịch claim từ AR và DE của cùng `claim_id` là hai paraphrase của cùng một claim. Dùng làm augmentation là miễn phí, và GroupKFold theo `claim_id` đã ngăn rò rỉ.

---

## 5. Câu hỏi 3: Công thức fine-tune với khoảng 6k cặp

### 5.1 Những gì có bằng chứng

| Thành phần | Khuyến nghị | Căn cứ |
|---|---|---|
| Checkpoint khởi tạo | `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (đã multi-stage NLI tổng quát) | EFC: khởi tạo này 0.683 so với 0.602 của SNLI+MNLI [Đ] |
| Fine-tune toàn bộ hay một phần | **Toàn bộ.** Hiện chỉ 2 layer cuối | EFC, baseline 2026 và ClimateSense đều fine-tune toàn bộ; v2 `nli_large` adapt nhẹ chỉ tăng judged macro-F1 +0.009/+0.011 trên test [R] |
| Siêu tham số | lr 5e-6–1e-5, warmup 6%, linear decay, batch hiệu dụng 16–32, 2–4 epoch, fp16 AMP, weight decay .01, label smoothing 0.1 | Model card MoritzLaurer [Đ]; ClimateSense (label smoothing, file 03) |
| Chọn epoch | **Không early-stop trên fold OOF.** Chọn số epoch một lần bằng inner split của fold 0, rồi cố định cho mọi fold | Tránh lạc quan hóa OOF; EFC early-stop trên dev riêng |
| Mất cân bằng lớp | Giữ CE có trọng số `sqrt` (đang có) **và** hiệu chỉnh bias e2e sau huấn luyện (ĐX1). Không cần focal loss | Với macro-F1 e2e, bias hậu nghiệm quyết định (mục 2); ngưỡng F1*/2 (Lipton 2014) [Đ] |
| Augment bằng dịch | Mỗi epoch dùng **một** view dịch cho mỗi `claim_id`, xen kẽ (epoch lẻ lấy bản dịch từ AR, epoch chẵn từ DE): giảm một nửa chi phí, vẫn giữ đa dạng | [Ư]; hiện `nliFT` train cả hai khóa (ar, de) trong cùng một epoch |
| Multi-stage dữ liệu công khai | SciFact (CC BY-NC 2.0), HealthVer (CC BY-NC 2.0), Climate-FEVER (license không rõ) → stage trung gian, **chạy một lần, không theo fold** | MultiVerS: pretrain giúp mạnh ở low-resource, ít ở fully-supervised [Đ]; chuyển miền khoa học kém (31–44 F1) [Đ] → kỳ vọng thấp, P2 |
| Ensemble theo fold | Test: trung bình **log-prob/logit** của 5 fold, không trung bình xác suất; hoặc kiểm tra lại tỉ lệ nhãn dự đoán | Trung bình xác suất làm phân phối "mềm" hơn OOF đơn model, khiến bias tune trên OOF bị lệch [Ư] |

### 5.2 Định dạng input

- Hiện tại premise = abstract, hypothesis = claim (chuẩn NLI). Giữ nguyên, vì checkpoint đã học theo thứ tự này.
- `max_length` 512, cắt `only_first` (cắt abstract).
- Cặp dài (khoảng 10–15%) dùng thêm lượt window. Có thể chỉ chạy window khi `len > 512` token để tiết kiệm.

---

## 6. Câu hỏi 4: Tối ưu macro-F1 end-to-end

1. **Mục tiêu hiệu chỉnh phải là e2e** (đo ở mục 2):
   - Tính trên cặp judged của claim train.
   - Cặp nằm trong top-10 OOF của *ranker sẽ nộp* lấy nhãn model; còn lại tính là NEI.
   - Tối đa **macro-F1** (bỏ `weighted`).
   - Tham số là `(bS, bR)` với bias NEI = 0, grid [−1, 3.5] bước 0.25.
   - Chọn **tâm vùng phẳng** (ví dụ trung bình các điểm trong 0.002 quanh tối ưu), không lấy argmax.
2. **Theo ngôn ngữ:** gain nhỏ (+0.005 AR, +0.001 DE so với bộ chung). Có thể dùng bias riêng, nhưng nên co về bộ chung (ví dụ trung bình hai bộ) để giảm phương sai.
3. **Quan hệ hạng ↔ nhãn:** có thật (NEI 18% → 32% từ hạng 1–2 đến 6–10), nhưng metric e2e không thưởng cho việc đoán NEI. Stacking có hạng/relevance tăng judged-F1 của NEI mà e2e gần như không đổi. **Không ưu tiên.**
4. **Stacking NLI + LLM:**
   - Dùng multinomial LR trên log-prob của các thành viên.
   - Train trên cặp judged, cross-fit theo `FOLD`.
   - Sau đó hiệu chỉnh e2e như (1).
   - Theo mục 2, stacking hai NLI cùng họ (`nli0` + `nliFT`) không thêm gì. Chỉ có ích nếu thành viên mới đủ khác: large, đa ngữ, LLM.
5. **Lệch prior giữa train và test:**
   - Test gold 2026/2027: S 749 / R 266 / NEI 889, tức NEI 47%. Train chỉ có NEI 39% [Đ, overview 2026].
   - Nhiều NEI hơn thì phần NEI tự động đúng lớn hơn. Bias tối ưu trên test có thể hơi thấp hơn trên train.
   - Vì vậy chọn tâm vùng phẳng (bS ≈ 1.0–1.25, bR ≈ 1.5–2.0) thay vì góc.
   - Kiểm tra: tỉ lệ nhãn dự đoán trên top-10 test phải gần tỉ lệ trên top-10 OOF (khoảng S .67 / R .20 / N .13 với bias đã tune).
6. **Tách verifier Task 2 khỏi ranker Task 1:**
   - Hiện `t2` gắn với từng thí nghiệm. Nên chọn ranker theo T1 OOF, rồi chọn verifier và hiệu chỉnh trên top-10 của chính ranker đó.
   - Bất kỳ ranker nào cũng có thể dùng `nliFT` (chi phí chỉ là chấm bù các cặp `_extra`).

---

## 7. Câu hỏi 5: Hiệu năng và lượng tử hóa trên T4

**Khối lượng thật sự cần cho Task 2:**
- Train: 6,046 cặp judged (mỗi cặp chấm một lần bởi model của fold chứa nó).
- Test: 352 claim × top-10. Nên lấy top-15 để chịu được thay đổi thứ hạng: 5,280 cặp × 5 fold = 26,400.
- Tổng **khoảng 32k lượt forward** (nhân 2 nếu chạy cả window).
- Hiện `nliFT` chấm khoảng 97k cặp × 2 lượt vì dùng `NLI_PAIRS` (cascade top-30 + judged) cho cả feature LTR.

| Lựa chọn | Tốc độ ước lượng / T4 | Train OOF 5 fold | Chấm Task 2 | Tổng 2×T4 | Ghi chú |
|---|---|---|---|---|---|
| DeBERTa-v3-base, fine-tune 2 layer (hiện tại) | Train khoảng 35 mẫu/s; chấm ≥34 lượt/s (FP32) [R] | 5 × 4.6 phút | khoảng 48 phút (97k × 2) | khoảng 1.2 giờ | Có thể giảm còn khoảng 25 phút nếu chấm fp16 và chỉ các cặp cần |
| **DeBERTa-v3-large, fine-tune toàn bộ** | Train khoảng 3–5 mẫu/s; chấm fp16 khoảng 20–30 lượt/s [Ư] (forward ≈3.5 lần base, backward toàn mạng) | 48k mẫu (2 epoch, 1 view/epoch) ≈ 0.7–1.1 giờ | 32k ≈ 0.2–0.3 giờ | **≈1.0–1.5 giờ**; 1.5–2.5 giờ nếu train cả hai view mỗi epoch | VRAM: khoảng 7 GB cho trọng số/grad/Adam FP32 + activation; batch 4 + tích lũy gradient |
| ModernBERT-large NLI | Nhanh hơn khoảng 2 lần với FA2; trên T4 chỉ có SDPA, có thể còn khoảng 1.2–1.5 lần [Ư] | — | — | — | NLI kém DeBERTa-large |
| mDeBERTa-v3-base (claim gốc), fine-tune toàn bộ | khoảng 12–18 mẫu/s [Ư] | khoảng 0.3–0.5 giờ | khoảng 0.1 giờ | khoảng 0.5 giờ | Vocab 250k: embedding lớn nhưng không tốn FLOP |
| Qwen3-4B zero-shot, FP16 (≈8 GB, vừa 1 T4) | khoảng 4–8 cặp/s (prefill khoảng 500 token, 1 forward, đọc logit 3 nhãn) [Ư] | không cần | khoảng 9.6k cặp (6k judged + 3.5k test) ≈ 0.2–0.4 giờ | **≈0.3 giờ** | Qwen3-Reranker-4B đã chạy FP16 trên T4 trong repo [R] |
| Qwen3-8B zero-shot, NF4 (bnb) hoặc AWQ | khoảng 2–4 cặp/s [Ư] | không cần | khoảng 0.7–1.3 giờ | **≈0.7–1.3 giờ** | T4 không có bf16/FP8. AWQ/GPTQ hỗ trợ sm75; vLLM trên T4 cần thử trước |
| QLoRA Qwen3-8B / Mistral-7B, 5 fold | khoảng 0.5–1 mẫu/s [Ư] | 5 × 4.8k × 2–3 epoch ≈ **7–25 giờ** | khoảng 1 giờ | **Không khả thi** | — |
| Bespoke-MiniCheck-7B | Trên A6000 + vLLM: > 500 doc/phút [Đ]; T4 chậm hơn nhiều | — | — | — | Nhị phân, license NC |

**Điểm neo:**
- [R] Fine-tune `nliFT` mất 4.6 phút cho mỗi fold: khoảng 4.8k cặp × 2 epoch, batch 4, nên khoảng 35 mẫu/s.
- [R] Phiên 4 chấm 193,758 lượt (base, FP32) trong ≤ 2,876 s trên 2×T4.
- [Đ] EFC: DeBERTa-v3-large 0.032 s/claim trên H100.
- [Đ] ModernBERT paper: DeBERTaV3-large 24.6k token/s trên RTX 4090.

**Khuyến nghị dtype:**
- Chuyển NLI sang **FP16 autocast** khi suy luận; FP32 hiện tại chậm khoảng 2–3 lần trên tensor core T4 [Ư].
- Kiểm tra trên khoảng 200 cặp rằng |Δprob| < 1e-2 và argmax trùng ≥ 99.5%.
- DeBERTa-v3 train fp16 bình thường (MoritzLaurer train fp16 [Đ]). Vẫn giữ `GradScaler` và kiểm tra `isfinite` như mã hiện có.

**Lượng tử hóa:**
- Không lượng tử hóa encoder.
- Với LLM, ưu tiên Qwen3-4B FP16 trước Qwen3-8B NF4, vì lượng tử hóa hại tiếng Ả Rập nhiều nhất (Marchisio et al. 2024, file 03).

---

## 8. Rủi ro quy tắc và license

| Hạng mục | Trạng thái | Khuyến nghị |
|---|---|---|
| `xplainlp/DeBERTa-v3-large-…-climatecheck`, `rausch/deberta-climatecheck-*`, mọi checkpoint đã train trên claim tiếng Anh ClimateCheck | Vùng xám so với quy tắc "cấm dùng claim tiếng Anh gốc" | **Không dùng.** Chỉ học công thức |
| `MoritzLaurer/*` (MIT), `tasksource/*` (Apache-2.0), mDeBERTa-2mil7 (MIT), FactCG (MIT), MiniCheck-FT5 (MIT), HHEM-2.1-Open (Apache-2.0), Qwen3 (Apache-2.0) | Không chứa dữ liệu ClimateCheck: model ra đời trước 2025 hoặc train trên NLI/tổng hợp. Riêng `tasksource/ModernBERT-large-nli` có danh sách dữ liệu dài, chưa kiểm hết | Dùng được; ghi revision SHA trong manifest |
| Bespoke-MiniCheck-7B | CC BY-NC 4.0 [Đ] | Dùng cho nghiên cứu phi thương mại là được, nhưng không cần thiết |
| SciFact, HealthVer | CC BY-NC 2.0 [G] | Dùng để train được trong bối cảnh shared task; ghi nguồn |
| Climate-FEVER | Card gốc ghi license "unknown"; một mirror ghi CC BY-SA 4.0 [G] | Rủi ro thấp; nếu dùng thì ghi rõ |
| Dữ liệu train ClimateCheck 2027 | Hợp lệ. Claim EN do *ta tự dịch ngược* bằng NLLB không phải "claim tiếng Anh gốc" | — |
| Chọn tham số | Mọi lựa chọn (bias, epoch, thành viên ensemble) chọn trên OOF train, không dựa vào Codabench | Theo `CLAUDE.md` |

---

## 9. Đề xuất áp dụng (xếp theo ưu tiên)

Quy ước đo cho mọi đề xuất:
- **T2-e2e OOF** theo từng ngôn ngữ, trên top-10 OOF của ranker đã chốt theo T1 OOF.
- Kèm F1 từng lớp (e2e và judged-in-top10).
- Paired bootstrap theo claim (2,000 mẫu, CI90) so với mốc `ltr_ft_nliFT`.
- Mọi thí nghiệm chạy trên notebook ablation/v3 riêng, không đụng notebook mốc.

### ĐX1 — Hiệu chỉnh Task 2 theo đúng metric e2e; tách verifier khỏi ranker — **P0**

- **Trạng thái:** đề xuất. Mức tăng đã được *đo bằng proxy trên OOF* (mục 2), chưa cài đặt.
- **Thay đổi:**
  - (a) `CALIBRATION` tối ưu **e2e macro-F1**:
    - Cặp gold ngoài top-10 OOF tính là NEI.
    - Tham số `(bS, bR)` theo grid [−1, 3.5] bước 0.25; `window ∈ {0, .25, .5}`.
    - Chọn tâm vùng phẳng.
    - Tùy chọn bias theo ngôn ngữ (co về bộ chung).
    - Báo cáo **nested OOF** (tune trên 4 fold, đo trên fold còn lại).
  - (b) Bỏ tiêu chí `macro + weighted`.
  - (c) Ghi F1 từng lớp, tỉ lệ nhãn dự đoán OOF/test, vùng phẳng vào manifest.
  - (d) Test: trung bình log-prob của các fold, không trung bình xác suất.
  - (e) Cho phép `T2_VERIFIER` độc lập với `RUN_EXPERIMENTS`, để ranker tốt nhất theo T1 dùng verifier tốt nhất theo T2.
- **Kỳ vọng:**
  - `nliFT`: **+0.010–0.020** e2e (đo: +0.015 AR / +0.010 DE, nested, proxy).
  - `nli0`: +0.04.
- **GPU:** 0. Chỉ cần chấm bù `nliFT_extra` cho top-10 của ranker khác (vài trăm cặp).
- **Độ khó:** thấp.
- **File:** `notebooks/archive/v3_src/11_task2.py` (chính); `01_config.py` (biến `T2_VERIFIER`, grid); `12_export.py` (ghi thêm trường vào manifest).
- **Rủi ro:**
  - Lệch prior test (NEI 47% so với 39%).
  - Ensemble 5 fold có độ tự tin khác OOF.
  - Overfit nhẹ (giảm nhờ nested CV và vùng phẳng).
  - Không có rủi ro quy tắc.
- **Kiểm chứng OOF:**
  - So nested-e2e của hiệu chỉnh mới với hiệu chỉnh cũ, theo từng ngôn ngữ, kèm bootstrap.
  - Vẽ bề mặt e2e(bS, bR).
  - Kiểm tra tỉ lệ nhãn trên test so với OOF.

### ĐX2 — Verifier `nliL`: DeBERTa-v3-large-mnli-fever-anli-ling-wanli fine-tune toàn bộ, 5 fold OOF — **P1 (đầu tư GPU chính)**

- **Trạng thái:** đề xuất; chưa cài đặt.
- **Thay đổi:**
  - Thêm role `nli_large` (model `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, ghi revision SHA).
  - `train_nli` có chế độ full fine-tune:
    - Mọi tham số trainable, AdamW lr 8e-6 (thử {5e-6, 1e-5} một lần trên inner split của fold 0), warmup 6%, linear decay.
    - Batch 4 × tích lũy 4 (hiệu dụng 16), 3 epoch, label smoothing 0.1, CE có trọng số `sqrt` như hiện có.
    - Mỗi epoch một view dịch cho mỗi `claim_id` (xen kẽ bản dịch từ AR và từ DE).
  - **Tập chấm riêng cho Task 2:** cặp judged của train (OOF) + top-15 test của ranker đã chọn; không chấm cascade top-30 của mọi claim.
  - Suy luận fp16; window chỉ cho cặp > 512 token.
  - Thêm `t2 = "nliL"` vào `11_task2.py` và hiệu chỉnh theo ĐX1.
- **Kỳ vọng:** **+0.015–0.04** e2e so với `nliFT` sau ĐX1 [Ư]. Căn cứ:
  - (i) Trên ClimateCheck 2025, DeBERTa-v3-large fine-tune toàn bộ đạt weighted-F1 0.683 trên cặp truy hồi.
  - (ii) Trong repo, judged-F1 +0.066 (nli0 → nliFT) chuyển thành e2e +0.03–0.05, tức hệ số khoảng 0.5–0.8.
  - (iii) Dư địa phân biệt S/R +0.10 (mục 2).
- **GPU:** khoảng 1.0–1.5 giờ trên 2×T4 [Ư]: 2 fold chạy song song mỗi đợt; train ≈ 0.7–1.1 giờ, chấm ≈ 0.2–0.3 giờ. Nếu train cả hai view mỗi epoch: 1.5–2.5 giờ. **Phải đo 200 bước trước khi chạy hết.**
- **Độ khó:** trung bình.
- **File:**
  - `01_config.py`: `model_ids["nli_large"]`, `NLI_FT_*` cho large, `T2_POOL = 15`.
  - `04_views.py`: dtype fp16 cho suy luận NLI.
  - `08_finetune_oof.py`: full fine-tune, scheduler, tích lũy gradient, xen kẽ view, tập cặp riêng.
  - `11_task2.py`: `t2 = "nliL"`.
  - `12_export.py`: manifest.
- **Rủi ro:**
  - FP16 overflow (giữ `GradScaler` + `isfinite`).
  - Overfit với 780 claim (chọn epoch bằng inner split, không theo OOF).
  - OOM ở len 512 (giảm batch, bật gradient checkpointing).
  - Vượt thời gian session: cache theo fold đã có; chạy phiên riêng với `CACHE_IMPORT`.
  - Không có rủi ro quy tắc: checkpoint không chứa ClimateCheck, license MIT.
- **Kiểm chứng OOF:**
  - So `nliL` với `nliFT` trên cùng top-10, cùng quy trình ĐX1.
  - Báo cáo judged-in-top10 F1 từng lớp (kỳ vọng R F1 và precision của S tăng).
  - Bootstrap theo claim cho từng ngôn ngữ.
  - Kiểm tra riêng AR, nơi bản dịch có thể kéo lợi ích xuống.

### ĐX3 — Thành viên đa dạng + stacking OOF — **P2**

- **Trạng thái:** đề xuất.
- **Thay đổi (chọn một hoặc cả hai, sau khi có ĐX2):**
  - (a) **mDeBERTa-v3-base-xnli-multilingual-nli-2mil7** (MIT) fine-tune toàn bộ OOF trên **claim gốc AR/DE** + abstract EN.
  - (b) **Qwen3-4B (FP16) hoặc Qwen3-8B (NF4/AWQ) zero-shot**, chế độ không thinking:
    - Prompt "strict NLI" kiểu ClimateSense, claim EN + abstract.
    - Đọc logit 3 token nhãn; không sinh văn bản.
    - Chạy một lần cho khoảng 9.6k cặp, không cần fold.
  - Stacking: multinomial LR trên log-prob của `nliL`, `nliFT` và thành viên mới (+ cờ ngôn ngữ), cross-fit theo `FOLD`, rồi hiệu chỉnh e2e (ĐX1).
- **Kỳ vọng:** +0–0.02 e2e [Ư]; nhiều khả năng tập trung ở AR với (a). Bằng chứng gián tiếp: translate-test thắng ở XNLI, nhưng NLLB yếu với Levantine [R, v2.2]. LLM zero-shot không reasoning thua DeBERTa fine-tune ở EFC, nên lợi ích chỉ đến từ đa dạng.
- **GPU:** (a) khoảng 0.5 giờ; (b) khoảng 0.3 giờ (4B) đến 1.3 giờ (8B NF4) [Ư].
- **Độ khó:** trung bình (a) / trung bình–cao (b, vì prompt, tokenizer và fp16).
- **File:** `01_config.py`, `04_views.py` (role mới), `07_scorers.py` (scorer LLM nhãn, tương tự `qwen_batch`), `08_finetune_oof.py` (a), `11_task2.py` (stacking).
- **Rủi ro:**
  - Stacking overfit (ít feature, LR có regularization).
  - Qwen3 fp16 overflow trên T4.
  - Thiên lệch về Supports. Rủi ro này ít hại hơn dưới metric e2e (mục 2), nhưng vẫn cần bias.
  - Lượng tử hóa hại AR.
- **Kiểm chứng OOF:** đo lợi ích biên khi thêm từng thành viên, theo ngôn ngữ. Chỉ giữ thành viên nào có CI90 > 0 ở ít nhất một ngôn ngữ và không âm ở ngôn ngữ kia.

### ĐX4 — Stage trung gian trên dữ liệu công khai (SciFact + HealthVer + Climate-FEVER) — **P2/P3**

- **Trạng thái:** đề xuất.
- **Thay đổi:**
  - Fine-tune `nli_large` một lần trên khoảng 20k cặp claim–evidence 3 lớp. Với SciFact dùng cặp (claim, abstract được cite), NEI = abstract được cite nhưng không có rationale, để tránh artifact "NEI không có evidence".
  - Lưu checkpoint làm Kaggle Dataset, rồi dùng làm khởi tạo cho ĐX2.
- **Kỳ vọng:** +0–0.02 [Ư]. MultiVerS cho thấy pretrain giúp chủ yếu khi dữ liệu đích ít; checkpoint MoritzLaurer đã thấy FEVER-NLI; chuyển miền giữa các tập khoa học kém.
- **GPU:** khoảng 1–1.5 giờ một lần [Ư].
- **Độ khó:** trung bình (chuẩn hóa nhãn: Climate-FEVER có `DISPUTED`; HealthVer dùng Supports/Refutes/Neutral).
- **File:** script riêng (notebook phụ) + `01_config.py` (đường dẫn checkpoint khởi tạo).
- **Rủi ro:** license NC hoặc không rõ (8); lệch miền (Wikipedia/COVID); thêm một phiên Kaggle.
- **Kiểm chứng OOF:** ĐX2 có và không có stage trung gian, cùng seed, cùng fold.

### ĐX5 — Feature fact-checker nhị phân (FactCG-DeBERTa-L) — **P3**

- **Thay đổi:** tính P(grounded) của FactCG (MIT; chunk 550 token, lấy max) trên khoảng 9.6k cặp, rồi đưa vào stacking ĐX3.
- **Kỳ vọng:** khoảng 0–0.01 [Ư]. Có thể giảm NEI→S, không giúp phân biệt R.
- **GPU:** khoảng 0.2 giờ.
- **Rủi ro:** thấp.
- **Chỉ làm** nếu ĐX3 cho thấy stacking có ích.

### Không nên làm (trong 19 ngày)

- **QLoRA LLM 5 fold** (Qwen3-8B, Mistral-7B): 7–25 giờ GPU [Ư], lợi ích so với encoder ở khoảng 1k mẫu chỉ +3 F1 (HealthVer).
- **LLM bật thinking:** 12 s/claim trên H100.
- **MultiVerS / Longformer:** abstract ngắn, không có rationale.
- **ModernBERT-large hay mmBERT thay DeBERTa:** NLI kém hơn, không có FA2 trên T4.
- **Bespoke-MiniCheck-7B làm verifier:** nhị phân, license NC, 7B.
- **Mọi checkpoint đã train trên ClimateCheck tiếng Anh.**
- **Ép tỉ lệ NEI ≥ 30%** kiểu Ant Bridge: metric 2025 là weighted-F1 trên cặp truy hồi. Với macro-F1 e2e 2027, OOF cho thấy nên *giảm* NEI trên các cặp truy hồi.
- **Đẩy cặp hạng thấp về NEI theo rule.**

### Bảng tóm tắt

| # | Đề xuất | Ưu tiên | ΔT2 e2e kỳ vọng | GPU 2×T4 | Độ khó | File chính | Mức chắc chắn |
|---|---|---|---|---|---|---|---|
| ĐX1 | Hiệu chỉnh e2e (bS, bR), nested; tách verifier/ranker; trung bình log-prob | P0 | +0.010–0.020 | 0 | Thấp | `11_task2.py`, `01_config.py`, `12_export.py` | Cao (OOF proxy) |
| ĐX2 | DeBERTa-v3-large full fine-tune OOF, chấm judged + top-15 | P1 | +0.015–0.04 | 1.0–1.5 giờ (≤2.5) | Trung bình | `08_finetune_oof.py`, `04_views.py`, `01_config.py`, `11_task2.py` | Trung bình |
| ĐX3 | mDeBERTa claim gốc và/hoặc Qwen3 logit + stacking | P2 | +0–0.02 | 0.3–1.3 giờ | Trung bình | `07_scorers.py`, `08_finetune_oof.py`, `11_task2.py` | Thấp–trung bình |
| ĐX4 | Stage công khai trước fold fine-tune | P2/P3 | +0–0.02 | 1–1.5 giờ (một lần) | Trung bình | notebook phụ, `01_config.py` | Thấp |
| ĐX5 | FactCG làm feature | P3 | 0–0.01 | 0.2 giờ | Thấp | `07_scorers.py`, `11_task2.py` | Thấp |

**Thứ tự triển khai gợi ý:**
1. ĐX1, chạy ngay trên cache phiên 4, chỉ tốn CPU.
2. ĐX2 trong một phiên Kaggle có `CACHE_IMPORT` trỏ vào output phiên 4, để `07_scorers` không chạy lại.
3. ĐX3a nếu AR vẫn tụt sau DE.
4. Chốt cấu hình trước hạn 2027-01-04 theo OOF.

---

## 10. Câu hỏi mở

- Codabench tính Task 2 trên tập gold của 176 claim test với đúng quy tắc "gold ngoài top-10 → NEI" (theo file 01, agent đọc trang Evaluation qua API). Nếu quy tắc khác, ví dụ cặp dự đoán ngoài gold cũng bị tính, thì bias tối ưu sẽ khác. Nên đọc lại trực tiếp trang Evaluation.
- Codabench T2 cao hơn OOF khoảng 0.03–0.04 ở v2. Nếu lệch này do phân phối gold test (NEI 47%), cần kiểm tra độ nhạy của bias tối ưu khi mô phỏng lại tỉ lệ NEI trên OOF (CPU).
- Tốc độ thật của DeBERTa-v3-large full fine-tune và Qwen3 trên T4: phải đo 200 bước hoặc 200 cặp trước khi lập lịch.

---

## 11. Tài liệu tham khảo

**ClimateCheck và miền khí hậu**
1. Upravitelev, M. et al. (2025). *Comparing LLMs and BERT-based Classifiers for Resource-Sensitive Claim Verification in Social Media.* SDP 2025, 281–287. https://aclanthology.org/2025.sdp-1.26/ (đọc PDF, [Đ])
2. Ban tổ chức ClimateCheck (2026). *ClimateCheck 2026: Scientific Fact-Checking and Disinformation Narrative Classification of Climate-related Claims.* https://arxiv.org/abs/2603.26449 (HTML, [Đ])
3. Diggelmann, T. et al. (2020). *CLIMATE-FEVER.* https://arxiv.org/abs/2012.00614 ; dataset card (license "unknown"): https://huggingface.co/datasets/climate_fever [G]

**Claim verification khoa học**
4. Wadden, D. et al. (2022). *MultiVerS.* Findings NAACL 2022. https://arxiv.org/abs/2112.01640 (đọc PDF, Bảng 2 và ablation, [Đ])
5. Kumar, G. (2026). *Small LLMs for Biomedical Claim Verification: Cost-Effective Fine-Tuning, Structural Dataset Shortcuts, and Cross-Domain Generalization.* https://arxiv.org/abs/2606.12854 (HTML, [Đ])
6. Narayanan P, L. et al. (2026). *An Experimental Study of Hybrid Retrieval, NLI and Open-source LLMs for Scientific Claim Verification.* https://arxiv.org/abs/2611.03093 (abstract, [Đ])
7. SciFact dataset card (CC BY-NC 2.0): https://huggingface.co/datasets/allenai/scifact ; HealthVer entailment card (cc-by-nc-2.0): https://huggingface.co/datasets/dwadden/healthver_entailment [G]

**Fact-checker / LLM-AggreFact**
8. LLM-AggreFact leaderboard. https://llm-aggrefact.github.io/ [Đ]
9. Tang, L., Laban, P., Durrett, G. (2024). *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents.* EMNLP 2024. https://arxiv.org/abs/2404.10774 [G] ; model card https://huggingface.co/lytang/MiniCheck-Flan-T5-Large [Đ]
10. Bespoke-MiniCheck-7B model card. https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B [Đ]
11. *FactCG: Enhancing Fact Checkers with Graph-Based Multi-Hop Data.* NAACL 2025 (nhóm Microsoft; danh sách tác giả chưa đọc lại). https://aclanthology.org/2025.naacl-long.258 ; HTML https://arxiv.org/html/2501.17144v1 [Đ] ; card https://huggingface.co/yaxili96/FactCG-DeBERTa-v3-Large [Đ]
12. Vectara HHEM-2.1-Open model card. https://huggingface.co/vectara/hallucination_evaluation_model [Đ]

**Encoder và NLI**
13. MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli. https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli [Đ]
14. MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7. https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 [Đ]
15. tasksource/ModernBERT-large-nli. https://huggingface.co/tasksource/ModernBERT-large-nli [Đ] ; tasksource/deberta-base-long-nli https://huggingface.co/tasksource/deberta-base-long-nli [Đ] ; sileod/deberta-v3-large-tasksource-nli https://huggingface.co/sileod/deberta-v3-large-tasksource-nli [G]
16. Warner, B. et al. (2024). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (ModernBERT).* https://arxiv.org/abs/2412.13663 [Đ]
17. Antoun, W., Sagot, B., Seddah, D. (2025). *ModernBERT or DeBERTaV3? Examining Architecture and Data Influence on Transformer Encoder Models Performance.* IJCNLP-AACL 2025. https://arxiv.org/abs/2504.08716 [G]
18. Marone, M. et al. (2025). *mmBERT: A Modern Multilingual Encoder with Annealed Language Learning.* https://arxiv.org/abs/2509.06888 (HTML, Bảng 7, [Đ]) ; card https://huggingface.co/jhu-clsp/mmBERT-base [Đ]
19. Boizard, N. et al. (2025). *EuroBERT: Scaling Multilingual Encoders for European Languages.* https://arxiv.org/abs/2503.05500 [G]
20. Weller, O. et al. (2025). *Seq vs Seq: An Open Suite of Paired Encoders and Decoders (Ettin).* https://arxiv.org/abs/2507.11412 [G]

**Xuyên ngữ**
21. Artetxe, M., Goswami, V., Bhosale, S., Fan, A., Zettlemoyer, L. (2023). *Revisiting Machine Translation for Cross-lingual Classification.* EMNLP 2023. https://arxiv.org/html/2305.14240v1 [Đ]
22. Vykopal, I. et al. (2025). *Large Language Models for Multilingual Previously Fact-Checked Claim Detection.* Findings EMNLP 2025. https://arxiv.org/abs/2503.02737 [G]

**LLM**
23. Qwen3-8B model card (Apache-2.0). https://huggingface.co/Qwen/Qwen3-8B [Đ] ; Qwen3 blog (119 ngôn ngữ, có Levantine Arabic): https://qwenlm.github.io/blog/qwen3/ [Đ]
24. Kaggle LMSYS Chatbot Arena: tổng hợp lời giải (hạng 1: Gemma-2-9B, GPTQ 8-bit, 2×T4) — slide bên thứ ba https://speakerdeck.com/kohecchi/kaggle-kernel-de-gemma-2-x-vllm-wodong-kasu [G]

**Hiệu chỉnh ngưỡng**
25. Lipton, Z. C., Elkan, C., Narayanaswamy, B. (2014). *Thresholding Classifiers to Maximize F1 Score.* https://arxiv.org/abs/1402.1892 [Đ, abstract]
26. Menon, A. K. et al. (2021). *Long-tail learning via logit adjustment.* ICLR 2021. https://arxiv.org/abs/2007.07314 (cơ sở cho bias hậu nghiệm theo lớp; chưa đọc lại trong phiên này)

**Artifact trong repo**
27. `outputs/manifests/manifest-cc27-v3.0.0-20261215T114613098033Z.json`, `outputs/results (1)/v3_logs/pipeline.log`, `outputs/results (1)/v3_store/features.parquet`, `data/raw/claims/{ar,de}/train.parquet` [R]
