# Reranker và chiến lược rerank có thể thêm tín hiệu cho ensemble hiện tại (2025 đến 12/2026)

- **Ngày:** 2026-12-23. Tất cả là đề xuất, chưa chạy gì trên GPU. Không tải weight.
- **Nhãn:** mỗi ý có URL là [source], đã mở nguồn gốc; [repo] là số trong dự án; [inference] là suy luận của người viết. Thời gian và bộ nhớ ghi "ước lượng" đều kèm cách tính.
- **Đọc trước:** `2026-12-11/03`, `2026-12-16/02`, `2026-12-22/03`. File này chỉ ghi phần xác nhận, sửa hoặc bổ sung.
- **Lưu ý về thước đo:** các bài CheckThat! 2026 dùng MRR@5, mỗi claim có một tài liệu đúng, corpus 10,000 bài. Dự án dùng T1 (R@2/5/10 và B-pref), nhiều gold, corpus 394k. Chỉ nên chuyển **dấu và thứ tự** của hiệu ứng, không chuyển độ lớn.

## Xếp hạng: lựa chọn nào đáng GPU nhất trước 2027-01-04?

### Takeaway

`qwenft` **đã có kết quả GPU** (2026-12-21), trái với `v4_notebook.md` mục 8 và 10.5 còn ghi "chưa chạy". Việc đáng làm nhất là đưa nó vào cấu hình chính `v4_ens_br` trên `E4`, vì tổ hợp này chưa từng đo và có thể không phải học lại. Lựa chọn thứ hai là một cross-encoder đa ngữ khoảng 1B **khác họ Qwen và BGE** (Nemotron). Mọi mức tăng kỳ vọng đều nhỏ, dưới khoảng 0.006 T1.

### Cited Findings

**Kết quả `qwenft` đã có [repo]** — `PROGRESS.md` mục 2026-12-21 (pool `V44`), `docs/paper/evidence.md` L16, manifest và log của gói `outputs/submissions-cc27-v5.0.0-V44-20261220T073632306908Z/`:

| So sánh (T1 OOF, CI 90%) | Δ AR | Δ DE | Δ TB |
|---|---|---|---|
| Đứng riêng, xếp lại top 30: `qwenft` − Qwen zero-shot | +0.0395 | +0.0394 | +0.0395 [+0.0287, +0.0503] |
| `ltr_v4_qft` − `ltr_v4` | +0.0043 [−0.0026, +0.0110] | +0.0086 [+0.0016, +0.0153] | **+0.0065 [+0.0013, +0.0117]** |
| `logreg_v4_qft` − `logreg_v4` | +0.0058 [+0.0012, +0.0100] | +0.0015 [−0.0030, +0.0061] | **+0.0036 [+0.0002, +0.0072]** |
| `v4_ens_qft` − `v4_ens` | +0.0071 [+0.0018, +0.0130] | +0.0016 [−0.0043, +0.0076] | +0.0044 [−0.0003, +0.0088], không đạt quy tắc |

- Test T1 AR tăng cùng chiều ở cả ba cặp: +0.0042 (`v4_ens`), +0.0020 (`ltr_v4`), +0.0063 (`logreg_v4`) [repo].
- Đứng riêng, `qwenft` vẫn thua cascade học được: 0.336 / 0.360 so với 0.347 / 0.382 (AR / DE) [repo].
- Chi phí thật: học 67–69 phút mỗi fold trên một T4 (1,804–1,854 nhóm × 4 tài liệu), không bỏ bước nào, bộ nhớ cấp phát đỉnh 9.26 GB. Cả bước `finetune` mất 27,782 s (7.7 giờ) [repo, manifest].
- Qwen trên claim dịch (`QWEN_EN_POOL=30`, bản NLLB): Δ TB −0.0007 [−0.004, +0.002] [repo]. Lựa chọn Đ4 của note 2026-12-16 (kỳ vọng +0.003–0.010) **đã bị bác bỏ** với bản dịch này.
- `v4_ens_br` (`E4`) − `v4_ens_qft` (`V44`): Δ TB +0.0054 [−0.0012, +0.0119]. Chưa ai đo `_br` **cùng với** `qwenft` [repo].

### Inferences

**Bảng xếp hạng [inference].** Cột T1 là phán đoán, không phải số đo. Phép tính giờ ở ngay dưới bảng.

| # | Lựa chọn | T1 TB kỳ vọng | Giờ 2×T4 (ước lượng) | Rủi ro chính |
|---|---|---|---|---|
| 1 | `qwenft` + `_br` trên `E4`, dùng lại 5 state LoRA | +0.002 đến +0.006 | ≤ 4.3; ≤ 7.7 nếu phải học lại | `_br` có thể đã lấy phần tín hiệu này |
| 2 | `nvidia/llama-nemotron-rerank-1b-v2` zero-shot, claim gốc, top 30 | 0 đến +0.004 | 0.6–1.1 | Chưa có số trên văn bản khoa học kèm tiếng Ả Rập; `trust_remote_code` với transformers 5 |
| 3 | Qwen3-Reranker-4B trên **bản dịch AR mới**, top 30, chỉ AR | AR 0 đến +0.005 | khoảng 1.1 | Bản NLLB cho kết quả gần 0; BGE và NLI chấm lại trên bản mới cũng hầu như không thêm |
| 4 | Rerank hai lượt (cosine jina tới top đầu) trên `E4` | +0.001 đến +0.004 | 0 cho rerank (CPU, vector đã có) | CI sát 0, phụ thuộc seed và cách phá hòa |
| 5 | Yuanbao-Reranker-v1.5-2B hoặc 4B zero-shot, claim gốc, top 30 | 0 đến +0.003 | khoảng 1.3 (2B) hoặc 2.1 (4B) | Cùng họ và được distill từ Qwen3-Reranker, nên ít tín hiệu mới |
| 6 | Học lại LoRA với công thức khác (8 tài liệu mỗi nhóm, lọc false negative) | 0 đến +0.003 | 8–12 | Đắt, và lợi ích reranker đơn chỉ chuyển khoảng 1/9 vào ensemble |
| 7 | Qwen3-Reranker-8B, top 20 | 0 đến +0.004 | khoảng 6 | Phải chia qua 2 GPU |
| 8 | Listwise hoặc setwise bằng LLM ≤ 8B | −0.002 đến +0.002 | nhiều giờ | Bằng chứng ở cỡ này là âm hoặc bằng 0 |

**Cách tính giờ:**
- Số truy vấn: 780 × 2 train + 176 × 2 test = 1,912. Top 30 là 57,360 cặp.
- Qwen-4B zero-shot đo được 7.4–7.7 cặp/s trên 2×T4 [repo, `v4_notebook.md`]. Vậy top 30 mất 57,360 / 7.5 ≈ 2.1 giờ.
- `qwenft`: chấm 99,600 cặp (46,800 train + 10,560 test × 5 model). Suy từ log: 27,782 s trừ 3 lượt học khoảng 4,080 s còn khoảng 15,500 s, tức khoảng 6.4 cặp/s và 4.3 giờ.
- Nemotron 1B: tham số ngoài embedding khoảng 0.97B so với 3.63B của Qwen-4B, tức nhẹ hơn khoảng 3.7 lần. Tính 15–28 cặp/s nên mất 0.6–1.1 giờ. Chưa đo trên T4.
- Yuanbao 2B: chia thời gian Qwen-4B cho mức tăng tốc kernel 1.54–1.67 lần mà tác giả đo.
- Qwen-8B: khoảng 16 GB ở fp16 nên không vừa một T4. FLOPs gấp khoảng 2 và mất data-parallel (gấp 2), còn khoảng 1.8 cặp/s; 38,240 cặp mất khoảng 5.9 giờ.

**Vì sao #1 có thể không phải học lại:** chữ ký của state LoRA tính từ `CASCADE`, mà `CASCADE` dựng trên `POOL_BASE` (280 ứng viên gốc), không phụ thuộc phần mở rộng `V44` hay `E4` (`src/climatecheck/rerank/stages/scorers.py:204`, `finetune.py:344`). Cần đưa output lượt `V44` vào `CACHE_IMPORT` và kiểm tra log không có dòng `qwenft fold … nhóm`. Chưa kiểm tra 5 state còn trong output Kaggle hay không. Cặp trùng giữa hai top 30 được dùng lại nên thời gian thật sẽ dưới 4.3 giờ.

**Hệ số chuyển từ "tốt khi đứng riêng" sang "tốt trong ensemble" khoảng 0.10–0.16:**
- `qwenft`: +0.0395 thành +0.0044 (0.11).
- `bgeft`: +0.029 / +0.033 trong RRF thành +0.0045 / +0.0034 trong LTR (0.16 / 0.10).
- Hệ quả: muốn thêm +0.005 bằng một reranker cùng loại thì nó phải hơn thành viên hiện có khoảng 0.03–0.05 T1. Tín hiệu **khác loại** không bị giới hạn này: feature 12 nhánh cho +0.0098 mà không cần scorer mới.

**Năng lực phát hiện:** CI của `v4_ens_qft` ứng với sai số chuẩn khoảng 0.0028 trên 658 claim. Muốn có 80% khả năng thấy CI 90% nằm trên 0 thì hiệu ứng thật phải khoảng 0.007. Từng lựa chọn riêng lẻ hầu như không đạt mức đó. Nên đăng ký trước **một** phép thử gộp (ví dụ `_br` + `qwenft` + Nemotron so với `_br`) thay vì thử lần lượt rồi chọn cái cao nhất.

**Cổng rẻ trước khi tốn GPU:** chấm một phần claim train, rồi đo xác suất cặp S/R thắng abstract chưa nhãn cùng hạng 11–30. Mô phỏng ở `2026-12-22/03_rerank.md` cho thấy tín hiệu độc lập cần khoảng 0.60 để thêm +0.008; 14 trong 17 tín hiệu cũ chỉ đạt 0.47–0.54. Model khoảng 1B có thể thử trên laptop 8 GB (trọng số fp16 khoảng 2.5 GB), không tốn quota Kaggle.

### Gaps

- Chưa biết T1 của `_br` + `qwenft`, tỷ lệ trùng top 30 giữa `V44` và `E4`, và T1 DE test của các bài `_qft`.
- Chưa có tốc độ thật của model nào ngoài Qwen-4B, BGE và MiniLM trên T4.

## Reranker nào mới đáng quan tâm (weight mở, ≤ 8B, Ả Rập/Đức hoặc khoa học)?

### Takeaway

Có bốn họ mới mà các note trước chưa có: Yuanbao v1 và v1.5, Nemotron, Instinct, LightOn (cộng Ettin, chỉ tiếng Anh). Không họ nào có bằng chứng thắng Qwen3-Reranker-4B trên claim khí hậu. Nemotron đáng thử nhất vì **khác họ** và có số xuyên ngữ gồm Ả Rập và Đức; Yuanbao dễ cắm nhất.

### Cited Findings

| Model | Ngày | Giấy phép | Điểm so với Qwen3-Reranker-4B | Ngôn ngữ, ghi chú |
|---|---|---|---|---|
| Yuanbao-Reranker-4B | Paper 07-11-2026, repo 06-11-2026 | Apache-2.0 ([HF](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-4B)) | MMTEB-R 74.08 so với 71.29; BEIR 64.74 so với 63.66 ([2611.10405](https://arxiv.org/abs/2611.10405)) | Thẻ ghi zh, en. Kiến trúc Qwen3, chấm yes/no |
| Yuanbao-Reranker-v1.5-2B (2.37B) | Paper 01-12-2026, repo 30-11-2026 | Apache-2.0 theo tệp [LICENSE](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B/raw/main/LICENSE), thẻ ghi "other" | MMTEB-R 72.27 so với 71.29; BEIR 62.73 so với 63.66 ([2612.01429](https://arxiv.org/abs/2612.01429)) | Kernel nhanh hơn bản 4B 1.54–1.67 lần. **Đánh giá chất lượng chạy ở FP16** |
| llama-nemotron-rerank-1b-v2 (1.24B) | Repo 16-10-2025 | OpenMDW-1.1 + Llama 3.2 Community ([HF](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2)) | Không so trực tiếp. MLQA khác ngôn ngữ (7 thứ tiếng, có AR và DE): R@5 86.83%, so với 79.86% khi chưa rerank | Đánh giá trên 26 ngôn ngữ, có Ả Rập và Đức. Cần `trust_remote_code` |
| Nemotron-3.5-Rerank-1B (1.55B, có nhánh ảnh) | Repo 13-11-2026, paper 01-12-2026 | OpenMDW-1.1 ([HF](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16)) | Bảng rerank chỉ có truy hồi tài liệu dạng ảnh (ViDoRe v3.1: 58.35) ([2612.02850](https://arxiv.org/abs/2612.02850)) | Thẻ có ar, de. Phần cứng ghi hỗ trợ: Ampere, Hopper, Blackwell; **không có Turing**. Ví dụ dùng bf16 và FlashAttention 2 |
| Instinct-Reranker 0.8B / 2B / 4B | Paper v2 04-12-2026 | Apache-2.0 ([HF](https://huggingface.co/srpone/zoowork-instinct-reranker-4b)) | Bản 4B: BEIR +0.12 (không rõ khác biệt), MIRACL **−0.61**, MTEB-R −1.20, ClimateFEVER-HN **44.84 so với 52.42** ([2612.00868](https://arxiv.org/abs/2612.00868)) | Mạnh ở dữ liệu có cấu trúc, không phải bài toán này |
| LightOn-rerank PW/LW 0.8B–4B | Repo 08-07-2026 | Apache-2.0 ([HF](https://huggingface.co/lightonai/LightOn-rerank-LW-2B)) | LW-2B: SciFact 75.94, Climate-FEVER 23.81, SCIDOCS 18.76, đều thua jina-reranker-m0 trong cùng bảng | Chỉ học tiếng Anh |
| Ettin reranker 17M–1B | 19-05-2026 | Apache-2.0 | MTEB retrieval 0.6114 (1B) so với 0.6367 ([blog](https://huggingface.co/blog/ettin-reranker)) | Script huấn luyện ghi tiếng Anh; distill từ mxbai-large-v2 |

**Bằng chứng gần bài toán nhất: CheckThat! 2026 Task 1** (bài đăng mạng xã hội EN/DE/FR, tìm abstract khoa học tiếng Anh). Cùng một nhóm báo cáo, rerank top 100:

| Reranker, zero-shot | DE | TB 3 ngôn ngữ |
|---|---:|---:|
| Không rerank (GritLM) | 0.5974 | 0.6394 |
| bge-reranker-v2-m3 | 0.4866 | 0.5301 |
| Qwen3-Reranker-0.6B | 0.5712 | 0.6330 |
| jina-reranker-v3 | 0.5910 | 0.6634 |
| llama-nemotron-rerank-**vl**-1b-v2 | 0.6285 | 0.6930 |
| Qwen3-Reranker-8B | 0.6919 | 0.7380 |

- Nguồn: [Claim2Source, 2607.04043](https://arxiv.org/abs/2607.04043), hạng 1. Bài [2607.15875](https://arxiv.org/abs/2607.15875) của cùng nhóm lặp lại thứ tự này trên claim dịch.
- Ở đội khác, sau fine-tune trên tiếng Anh: Qwen3-Reranker-0.6B 0.7514, 4B 0.7774, 8B 0.7817 (MRR@5 dev EN) — [Outsider, hạng 2](https://ceur-ws.org/Vol-4283/paper70.pdf).
- Audit nhãn ClimateFEVER-HN: 58.6% bài được gán gold chỉ có câu mang nhãn NOT ENOUGH INFO — [2612.00868](https://arxiv.org/abs/2612.00868), phụ lục D.3.

### Inferences

- **Xác nhận** note 2026-12-16: Qwen3-Reranker là họ mạnh nhất ở miền này, còn bản 0.6B yếu.
- **Bổ sung:** BGE zero-shot *làm giảm* điểm trên claim mạng xã hội trong hai bài cùng nhóm, khớp với việc `bge0_orig` gần như không được LTR dùng.
- **Sửa mức tin cậy:** note cũ dựa nhiều vào Climate-FEVER để chọn Qwen-4B. Audit trên cho thấy nhãn tập này yếu, nên chênh lệch vài điểm ở đó là bằng chứng nhẹ. Đây cũng là lý do không nên loại Querit-4B hay Instinct chỉ vì cột này.
- 8B chỉ hơn 4B 0.0043 MRR@5 sau fine-tune, trong khi đắt hơn khoảng 4 lần trên 2×T4. Kết luận "không ưu tiên 8B" giữ nguyên.
- Chọn `llama-nemotron-rerank-1b-v2` trước `Nemotron-3.5-1B`: bản cũ có số xuyên ngữ dạng văn bản và đã giúp trong một ensemble thật (mục sau); bản 3.5 không ghi hỗ trợ Turing. Lưu ý Claim2Source dùng biến thể **VL**, không phải bản này.
- Yuanbao-4B có cùng kiến trúc và cùng kiểu prompt với Qwen3-Reranker, nên về nguyên tắc chỉ cần đổi model id. Phải so prompt từng byte: thẻ v1.5 cảnh báo sai phần đuôi `<think>` thì điểm vô nghĩa mà không báo lỗi.

### Gaps

- Không tìm được số riêng cho AR hoặc DE của Yuanbao, Nemotron và Instinct. MMTEB-R và MIRACL chỉ có trung bình.
- Không tìm được đánh giá reranker nào trên tiếng Ả Rập Levantine. Một preprint về Darija ([preprints 202610.2180](https://www.preprints.org/manuscript/202610.2180)) trả 403, không đọc được.
- Danh sách model mới lấy từ API Hugging Face (100 model text-ranking tạo gần nhất), có thể sót model gắn thẻ khác.

## Listwise, setwise, pairwise bằng LLM trên top 20–30 có thêm gì trên một pointwise mạnh?

### Takeaway

Có tăng nhỏ khi dùng LLM rất lớn (31B trở lên) để chọn một tài liệu đứng đầu. Ở cỡ chạy được trên T4 thì kết quả là không tăng hoặc giảm. Bằng chứng tốt nhất cho việc **thêm thành viên** lại là gộp hai reranker *pointwise* khác họ.

### Cited Findings

- **LLM chọn 1 trong top 10, đặt trên Qwen3-8B (MRR@5 TB):** Gemma-4-31B +0.013, MiniMax-M2.5 (229B) +0.015, Kimi-K2.6 (khoảng 1T) +0.023 — [2607.04043](https://arxiv.org/abs/2607.04043). Ở bài thứ hai: **Qwen3.5-27B +0.000**, Gemma-4-31B +0.012, Kimi +0.025 (có ý nghĩa thống kê) — [2607.15875](https://arxiv.org/abs/2607.15875).
- **Qwen3-8B listwise có suy luận:** thua cross-encoder jina-v3. DE: 0.6054 (top 5) và 0.5962 (top 10) so với 0.6286. EN: 0.7103 và 0.7044 so với 0.7163. Tốn khoảng 4.5 giờ trên một A100 — [PEI](https://ceur-ws.org/Vol-4283/paper93.pdf).
- **GroupRank-7B:** BEIR (5 tập) 46.45, *thấp hơn* first stage 52.88; bản 32B đạt 55.09 — [2511.11653](https://arxiv.org/html/2511.11653v1).
- **TalentCLEF 2026:** khi đầu vào đã xếp tốt, chồng listwise lên listwise không giúp. Phần tăng (graded NDCG 0.7268 lên 0.7734) đến từ việc thêm ứng viên trước tầng listwise. Tầng này dùng Qwen3-235B — [CEUR 479](https://ceur-ws.org/Vol-4283/paper479.pdf).
- **Gộp nhiều reranker, số đo trực tiếp:** CheckMate (hạng 4). Qwen3-Embedding-8B + Qwen3-Reranker-8B 0.7435; thêm llama-nemotron-rerank-1b-v2 thành 0.7567 (**+0.013**), dù Nemotron đứng riêng chỉ 0.7179 so với 0.7400. Trọng số chọn trên chính dev. Điểm nộp giảm từ 0.7600 (dev) xuống 0.7194 (test) — [CEUR 75](https://ceur-ws.org/Vol-4283/paper75.pdf).
- **Pairwise xuyên ngữ, CLEF 2003 (MAP, tài liệu gốc / tài liệu dịch):** Llama-3.1-8B pairwise đạt 0.438 / 0.461 ở EN-DE và 0.371 / 0.385 trung bình 9 cặp. RankZephyr listwise 0.444 / 0.472 và 0.347 / 0.367. Hai cách gần ngang nhau — [2509.14749](https://arxiv.org/abs/2509.14749), Bảng 2 và 4, retriever NV-Embed-v2.

### Inferences

- **Xác nhận** kết luận "không dùng listwise có sinh token" của hai note trước, nay có bằng chứng trên claim mạng xã hội và abstract khoa học.
- Lợi ích của LLM lớn ở đây là đẩy đúng một tài liệu lên hạng 1. Với T1 có nhiều gold thì tác động hẹp hơn, chủ yếu vào R@2.
- Pairwise 8B trên top 20 cần tới 380 lượt so mỗi claim nếu so mọi cặp có thứ tự. Với 1,912 truy vấn là khoảng 727k lượt, không khả thi trên T4. Chất lượng chỉ ngang listwise nên không bù được chi phí.
- Mức +0.013 của CheckMate là cận trên lạc quan: base chỉ có hai tín hiệu, còn dự án đã có hơn mười.

### Gaps

- Không tìm được paper nào đo listwise như **feature thêm** vào một LTR đã mạnh.
- Không có số mới cho setwise ở cỡ ≤ 8B trên dữ liệu gần miền này.

## Fine-tune với khoảng 1.5k truy vấn, nhãn thưa: LoRA 4B, distill, hard negative và false negative

### Takeaway

Ở cỡ dữ liệu này, kết quả công bố lẫn lộn: nhiều đội có dữ liệu lớn hơn vẫn không tăng. Mức +0.039 của `qwenft` khi đứng riêng đã là kết quả tốt; chỗ nghẽn là chuyển nó vào ensemble, không phải công thức học.

### Cited Findings

- **Không giúp:** fine-tune jina-reranker-v3 trên 115k–122k cặp làm giảm ở cả ba ngôn ngữ, bản tốt nhất EN 0.6547 / DE 0.5881 so với gốc 0.7163 / 0.6286 — [PEI](https://ceur-ws.org/Vol-4283/paper93.pdf).
- **Lẫn lộn:** MiniLM-L6 fine-tune trên claim dịch: DE +0.017, FR +0.022, EN −0.027, trung bình +0.004 — [NEXA](https://ceur-ws.org/Vol-4283/paper54.pdf).
- **Dữ liệu ít nhưng đúng ngôn ngữ thua dữ liệu nhiều bằng tiếng Anh:** Qwen3-VL-Reranker-8B học bằng tiếng Anh đạt DE 0.7120; học riêng bằng tập Đức (khoảng 1.5k claim) đạt 0.7085 — [Outsider](https://ceur-ws.org/Vol-4283/paper70.pdf); cỡ tập ở [2607.04043](https://arxiv.org/abs/2607.04043), Bảng 1.
- **LoRA một epoch:** Qwen3-Reranker-8B, nhóm 1 gold + 9 hard negative, đạt 0.7400, so với retriever 0.6793. Bài không có mốc zero-shot nên không tách được phần do fine-tune — [CheckMate](https://ceur-ws.org/Vol-4283/paper75.pdf).
- **False negative:** gán lại nhãn bằng LLM giúp reranker Qwen2.5-3B từ 0.575 lên 0.583 (BEIR, 16 tập) và 0.479 lên 0.497 (7 tập ngoài miền). Nhưng **Climate-FEVER giảm 0.457 xuống 0.430** và SCIDOCS 0.278 xuống 0.270. Tác giả nhận xét cross-encoder có vẻ ít nhạy với false negative hơn retriever — [2505.16967](https://arxiv.org/abs/2505.16967), Bảng 5.
- **Distill:** Yuanbao-4B vượt teacher Qwen3-8B (73.63 so với 72.68) khi kết hợp CE pointwise với hinge theo khoảng cách điểm của teacher, gồm cả cặp negative–negative. Dữ liệu là 2.75 triệu nhóm — [2611.10405](https://arxiv.org/abs/2611.10405).

### Inferences

- **Sửa note 2026-12-16 mục 5.2 và 7:** ở đó LoRA 4B 5 fold bị xếp "không khả thi" (3–5 giờ mỗi fold). Đo thật là khoảng 1.1 giờ mỗi fold nhờ chỉ học 12 layer cuối và nhóm 4 tài liệu. Khả thi, nhưng tốn gần trọn một phiên.
- **Vẫn đúng:** kỳ vọng thấp về lợi ích trong LTR.
- Lọc false negative có lý do riêng ở dự án: 70–86% abstract chưa nhãn trong top 10 được LLM chấm là có bằng chứng ([`2026-12-22/README.md`](../2026-12-22/README.md)). Tuy vậy, metric tính chúng là sai, nên "sửa" chúng thành positive có thể làm T1 giảm. Nếu làm thì chỉ **bỏ khỏi negative**, không đổi thành positive.
- Distill từ LLM lớn không đáng làm trước hạn: bằng chứng dương cần dữ liệu lớn hơn khoảng ba bậc.
- Nếu còn một phiên trống, đổi model gốc của `qwenft` sang Yuanbao-4B (cùng kiến trúc) đáng thử hơn chỉnh siêu tham số, vì cho thêm một thành viên khác. Chi phí khoảng 7.7 giờ như `qwenft`.
- Tập CheckThat! 2026 là nguồn tiền huấn luyện hợp lý về mặt bài toán, nhưng cần được duyệt quyền truy cập và có giấy phép "other" ([HF](https://huggingface.co/datasets/sschellhammer/CT26_Task1_SourceRetrievalForScientificWebClaims)). Không kịp để dựa vào.

### Gaps

- Không tìm được paper nào có ablation LoRA cho reranker 4B ở đúng cỡ 1–2k truy vấn.
- Chưa có ablation trong repo về số tài liệu mỗi nhóm, số layer LoRA hay lọc false negative của `qwenft`.

## Rerank hai lượt, dùng phản hồi và liên tài liệu, graph-based adaptive reranking

### Takeaway

Bằng chứng công bố chủ yếu đến từ việc **tìm thêm ứng viên** khi first stage yếu. Lợi ích teo lại khi first stage mạnh và ngân sách đủ sâu, đúng hoàn cảnh của dự án. Mức +0.002 đến +0.004 đo offline phù hợp với bức tranh đó.

### Cited Findings

- **SlideGAR (listwise + đồ thị tài liệu), nDCG@10, chấm 100 tài liệu:**

| First stage → reranker | DL19 | DL20 |
|---|---|---|
| BM25 → RankZephyr, + đồ thị TCT | 0.714 → 0.747 | 0.708 → 0.779 |
| TCT (dense) → RankZephyr, + đồ thị TCT | 0.763 → 0.789 | 0.772 → 0.770 |
| TCT → RankGPT-4o, + đồ thị TCT | 0.775 → 0.771 | 0.787 → 0.755 |

  Nguồn: [2501.09186](https://arxiv.org/abs/2501.09186), Bảng 1. Mức tăng tiêu đề "tới 13.23%" là trường hợp tốt nhất.
- **Tái lập GAR trên BRIGHT (first stage BM25):** Qwen-4B 20.8 → 22.8, Qwen-0.6B 14.7 → 15.3, còn RankLLaMA-7B giảm 12.7 → 10.6. Chất lượng tín hiệu của reranker quyết định kết quả — [2604.27577](https://arxiv.org/abs/2604.27577), Bảng 2.
- **L2G** dựng đồ thị từ chính kết quả listwise, không cần embedding, đạt ngang SlideGAR — [2510.00887](https://arxiv.org/abs/2510.00887).
- **Chấm pointwise so với một đoạn "neo" tóm từ top đầu:** gộp thêm điểm so sánh giúp khi first stage là BM25, nhưng "gives little or no benefit" với E5. Neo đơn giản (ghép câu đầu của các bài đứng đầu) tốt ngang hoặc hơn neo phức tạp — [2608.10528](https://arxiv.org/abs/2608.10528), CIKM 2026.
- **[repo]** Rerank hai lượt trên pool A: +0.0021 [−0.0011, +0.0053] với 5 seed; +0.0043 [+0.0007, +0.0079] khi gộp 10 seed, phép gộp thêm sau khi thấy kết quả. Láng giềng tài liệu chỉ bắt 73 trong 532 cặp ngoài pool, so với 69 của đối chứng.

### Inferences

- **Mở rộng note 2026-12-22:** GAR để tăng recall không đáng làm. Pool đã có recall 0.84–0.88, và láng giềng không hơn đối chứng.
- Biến thể của dự án (cosine tới top đầu làm *feature*) khác GAR và gần ý "neo" hơn. Bằng chứng ngoài cho first stage mạnh là gần 0, nên không nên kỳ vọng vượt +0.004.
- Vì gần như miễn phí, vẫn đáng chạy **một lần** trên `E4` với 10 seed và quy tắc phá hòa cố định đặt trước. Nên đo bản có `qwenft` trong lượt một, vì chất lượng tín hiệu lượt một là yếu tố quyết định trong nghiên cứu tái lập GAR.

### Gaps

- Không tìm được nghiên cứu nào dùng độ giống với top đầu làm feature LTR trong bối cảnh xuyên ngữ hoặc truy hồi bằng chứng khoa học.

## Rerank bằng claim gốc, bản dịch, hay cả hai?

### Takeaway

Dịch sang tiếng Anh giúp rõ với retriever và reranker yếu; với reranker mạnh lợi ích còn rất nhỏ. Giữ claim gốc cho Qwen là hợp lý. Chỉ nên thử lại view dịch cho **tiếng Ả Rập với bản dịch tốt hơn**.

### Cited Findings

- **CLEF 2003, trung bình 9 cặp ngôn ngữ (MAP, tài liệu gốc → tài liệu dịch, retriever NV-Embed-v2):** RankZephyr 0.347 → 0.367, RankGPT-3.5 0.356 → 0.367, RankGPT-4.1 0.440 → 0.443 — [2509.14749](https://arxiv.org/abs/2509.14749), Bảng 2. Xác nhận số ở note 2026-12-11.
- **CIRAL (ngôn ngữ châu Phi):** dịch giúp RankZephyr 0.365 → 0.477 nDCG@20 nhưng GPT-4.1 chỉ 0.493 → 0.511 (cùng nguồn, Bảng 3, retriever M3). Kết luận của tác giả: lợi ích giảm khi reranker mạnh lên.
- **CheckThat! 2026, tầng truy hồi, DE (gốc / dịch / ghép cả hai):** BM25 0.078 / 0.252 / 0.162; E5 0.187 / 0.468 / 0.396; GritLM-7B 0.494 / 0.573 / 0.527 — [2607.15875](https://arxiv.org/abs/2607.15875). Ghép hai bản vào **một** truy vấn luôn kém bản dịch.
- Ngoại lệ: sau fine-tune, GritLM-F tốt nhất với bản ghép (DE 0.5974 so với 0.5895 khi chỉ dịch) — [2607.04043](https://arxiv.org/abs/2607.04043).
- **Dịch + làm sạch claim trước truy hồi và rerank:** DE 0.6189 → 0.6286, FR 0.7188 → 0.7209 — [PEI](https://ceur-ws.org/Vol-4283/paper93.pdf).
- **[repo]** Qwen-4B trên bản NLLB: Δ TB −0.0007. Bản dịch AR mới thêm vào feature rẻ: T1 AR +0.0191 [+0.0113, +0.0269] trên pool A. Với cấu hình "thay", chấm lại thêm BGE và NLI hầu như không tăng (0.3915 so với 0.3905) — [`2026-12-22/04_dich_lai_ar.md`](../2026-12-22/04_dich_lai_ar.md).

### Inferences

- Cách làm hiện tại, chấm hai view riêng rồi để LTR gộp, phù hợp bằng chứng hơn là ghép hai bản vào một prompt.
- Khi có bản dịch AR mới, thứ tự nên là: MiniLM và truy hồi trước (rẻ, đã có hiệu ứng), rồi mới tới Qwen trên bản mới (khoảng 1.1 giờ: 956 truy vấn AR × 30 cặp / 7.5 cặp/s). Bằng chứng BGE/NLI cho thấy bước Qwen có thể không thêm gì.
- Không áp `qwenft` (học trên claim gốc) lên claim dịch mà không kiểm tra: đầu vào sẽ lệch với lúc học.

### Gaps

- Không tìm được so sánh gốc/dịch cho **tầng rerank** ở cặp AR → EN. Bằng chứng tốt nhất là EN-DE (truy vấn Anh, tài liệu Đức), ngược chiều với dự án.
- Chưa đo Qwen zero-shot hay `qwenft` trên bản dịch AR mới.
