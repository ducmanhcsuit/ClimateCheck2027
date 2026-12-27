# Truy hồi lai xuyên ngữ: bằng chứng 2022–2026 và thí nghiệm đề xuất

Ngày ghi: 2026-12-27. Chỉ gồm tài liệu chưa có trong năm vòng trước (`docs/research/2026-12-11` đến `2026-12-25`), hoặc tài liệu cũ được đọc sâu hơn (có ghi rõ).

- **Mức đọc** ghi sau mỗi nguồn: `[Đ]` gần như toàn văn, `[P]` phần kết quả và bảng, `[B]` abstract và bảng, `[A]` chỉ abstract. Nguồn chỉ thấy trong kết quả tìm kiếm không được dùng làm bằng chứng; chúng nằm ở danh sách cuối file.
- **Viết tắt:** QT là dịch truy vấn, DT là dịch tài liệu, LSR là learned sparse retrieval, LTR là learning to rank, RRF là reciprocal rank fusion, CE là cross-encoder.
- **"Tính lại"** là phép trừ của người ghi từ số in trong bài, không phải số bài báo cáo. Điểm ở thang 0–1 trừ khi ghi khác.

## 1. NeuCLIR 2022–2024, RAGTIME 2025 và đợt kế tiếp nói gì về sức mạnh và tính bổ sung của từng họ truy hồi?

### Takeaway

Dense đa ngữ lớn và PLAID-X hơn rõ BM25 trên bản dịch; gộp RRF giúp ở tin tức nhưng thua nhánh dense tốt nhất trên abstract khoa học. LSR xuyên ngữ (MILCO) ngang PLAID-X trên tin tức nhưng thua cả BM25 + QT trên abstract khoa học. Không overview nào kiểm định ý nghĩa thống kê giữa các họ.

### Cited Findings

**NeuCLIR 2024** — [arXiv 2509.14355](https://arxiv.org/abs/2509.14355) `[P]`

- 274 lượt chạy của 5 đội; truy vấn tiếng Anh, tài liệu Trung / Ba Tư / Nga; thêm bài "tech docs" gồm abstract khoa học tiếng Trung — [NeuCLIR 2024](https://arxiv.org/abs/2509.14355).
- nDCG@20 (R@1000 trong ngoặc) — [NeuCLIR 2024](https://arxiv.org/abs/2509.14355):

  | Hệ | Trung | Ba Tư | Nga | Tech docs |
  |---|---|---|---|---|
  | Gộp nhiều lượt (HLTCOE) | 0.569 (0.993) | 0.629 (0.974) | 0.526 (0.985) | 0.383 (0.922) |
  | PLAID-X, tài liệu gốc | 0.552 (0.947) | 0.607 (0.917) | 0.503 (0.968) | 0.372 (0.842) |
  | PLAID tiếng Anh trên DT | 0.541 (0.961) | 0.605 (0.940) | 0.494 (0.962) | 0.373 (0.838) |
  | BM25dt + SPLADEdt + PLAID (h2oloo) | 0.528 (0.917) | 0.598 (0.936) | 0.501 (0.960) | – |
  | BM25 DT + RM3 | 0.468 (0.874) | 0.455 (0.867) | 0.399 (0.876) | 0.252 (0.665) |
  | BM25 QT, không RM3 | 0.424 | 0.452 | 0.378 | 0.257 |
  | PSQ (không dùng MT) | 0.444 (0.871) | 0.487 (0.870) | 0.359 (0.842) | 0.272 (0.661) |

- Các lượt đứng đầu đều dùng LLM sinh để xếp lại ở bước cuối; ở tech docs, overview ghi "clear separation between the neural and statistical methods of around 0.3 in nDCG@20" — [NeuCLIR 2024](https://arxiv.org/abs/2509.14355).

**NeuCLIR 2022** — [arXiv 2304.12367](https://arxiv.org/abs/2304.12367) `[P]`

- "On average, hybrid approaches that combine dense and sparse retrieval … tend to provide the best nDCG@20" — [NeuCLIR 2022](https://arxiv.org/abs/2304.12367).

**NeuCLIRBench** — [arXiv 2511.14758](https://arxiv.org/abs/2511.14758) `[Đ]` (vòng trước mới thấy qua snippet)

- Tin tức Trung / Ba Tư / Nga, ít nhất 147 topic mỗi ngôn ngữ, 250.128 nhãn. nDCG@20 trung bình: BM25 QT 0.376, BM25 DT 0.429, BGE-M3 sparse 0.061, multilingual-e5-large 0.289, Qwen3-Embedding-0.6B 0.422, MILCO 0.467, PLAID-X 0.495, Qwen3-Embedding-4B 0.538, Qwen3-Embedding-8B 0.555, **RRF của PLAID-X + MILCO + Qwen3-8B 0.590** — [NeuCLIRBench](https://arxiv.org/abs/2511.14758).

**NeuCLIRTech (abstract khoa học)** — [arXiv 2602.05334](https://arxiv.org/abs/2602.05334) `[B]`

- 396.209 abstract khoa học tiếng Trung, 110 truy vấn tiếng Anh, 35.962 nhãn. nDCG: multilingual-e5-large 0.151, BM25 DT 0.237, **MILCO 0.264**, BM25 QT 0.274, PLAID-X 0.362, Qwen3-0.6B 0.377, **RRF 0.431**, Qwen3-4B 0.450, **Qwen3-8B 0.472** — [NeuCLIRTech](https://arxiv.org/abs/2602.05334).

**RAGTIME 2025** — [arXiv 2602.10024](https://arxiv.org/abs/2602.10024) `[P]`

- Truy vấn tiếng Anh, tin tức Ả Rập / Trung / Nga / Anh, chỉ 16 yêu cầu được chấm. nDCG@20 (R@1000): BM25 0.417 (0.551), PLAID-X 0.496 (0.537), LSR 0.512 (0.685), Qwen embed 0.535 (0.722), RRF ba nhánh 0.602 (0.796), RRF + phản hồi giả 0.607 (0.801), Qwen3-8B + jina xếp lại 0.661 (0.610) — [RAGTIME 2025](https://arxiv.org/abs/2602.10024).
- RAGTIME 2026: overview 2025 ghi sẽ giữ Ả Rập, Trung, Anh, Nga, nhưng trang của track (cập nhật 2026-12-16) liệt kê Anh, **Tây Ban Nha**, Trung, Nga và nói điểm cuối 2026 chưa có — [trec-ragtime.github.io](https://trec-ragtime.github.io/), [RAGTIME 2025](https://arxiv.org/abs/2602.10024).

**MILCO, cùng chiều với dự án (truy vấn → tài liệu tiếng Anh)** — [arXiv 2510.00671](https://arxiv.org/abs/2510.00671) `[P]`

- MKQA, R@100 (%), truy vấn Ả Rập / Đức: MILCO 74.9 / 76.6; BGE-M3 dense 71.1 / 76.2; multilingual-e5-large 68.7 / 76.9; PLAID-X 64.2 / 76.0; Qwen3-0.6B 44.8 / 61.6; Qwen3-8B 64.75 / 69.69; BGE-M3 sparse 23.5 / 43.3; BM25 không dịch 18.9 / 35.4 — [MILCO](https://arxiv.org/abs/2510.00671).
- Khoảng cách Đức − Ả Rập (tính lại): MILCO 1.7 điểm, BGE-M3 dense 5.1, multilingual-e5-large 8.2, PLAID-X 11.8, Qwen3-0.6B 16.8 — [MILCO](https://arxiv.org/abs/2510.00671).
- SPLADE-X và BLADE cần một mô hình riêng cho từng cặp ngôn ngữ — [MILCO](https://arxiv.org/abs/2510.00671).

### Inferences

- Bằng chứng gần miền dự án nhất là NeuCLIRTech (gần 400 nghìn abstract, nhưng chiều Anh → Trung). Ở đó RRF không trọng số kém Qwen3-8B 0.041 và LSR xuyên ngữ kém BM25 + QT. Điều này khớp với việc dự án thấy LTR hơn RRF (L1).
- MILCO mạnh ở Ả Rập → Anh trên MKQA (câu hỏi Wikipedia) và có khoảng cách Đức − Ả Rập nhỏ nhất. Đây là lý do duy nhất để thử nó; NeuCLIRTech là lý do ngược lại, nặng ngang.
- Trong 16 nhánh của dự án, LSR đọc claim gốc là họ duy nhất chưa có (SPLADE và ColBERTv2 hiện chỉ đọc bản dịch tiếng Anh).

### Gaps

- Không có kiểm định thống kê theo cặp giữa các họ ở NeuCLIR 2024, NeuCLIRBench, NeuCLIRTech, RAGTIME 2025.
- Không track nào có truy vấn Ả Rập hoặc Đức tìm tài liệu tiếng Anh; mọi track đều hỏi bằng tiếng Anh.
- RAGTIME 2025 không có bảng riêng cho Ả Rập; 16 yêu cầu là quá ít.

## 2. Thiết kế gộp nào hiệu quả giữa các ngôn ngữ, và còn lại bao nhiêu sau CE hoặc LTR?

### Takeaway

Mức tăng của gộp ở tầng đầu là có thật nhưng chỉ còn khoảng 16–30% sau một reranker mạnh (khoảng +0.003 đến +0.006 nDCG@20), dù R@1000 tăng nhiều. Trộn embedding của claim gốc với bản dịch gần như bằng 0 khi tài liệu là tiếng Anh. Gộp danh sách tầng đầu với kết quả reranker thì vẫn có ích, đúng với L19.

### Cited Findings

**Phần còn lại sau reranker**

- NeuCLIR 2024, gộp nhiều lượt trừ PLAID-X (tính lại, Trung / Ba Tư / Nga / tech docs): tầng đầu +0.017 / +0.022 / +0.023 / +0.011 (trung bình +0.018); sau mT5 +0.002 / +0.009 / +0.005 / +0.006 (trung bình +0.0055, còn khoảng 30%); sau mT5 + GPT-4 +0.014 / +0.014 / −0.008 / −0.001 (trung bình +0.005, còn khoảng 26%); trong khi R@1000 tăng +0.046 / +0.057 / +0.017 / +0.080 — [NeuCLIR 2024](https://arxiv.org/abs/2509.14355).
- Naver tại WSDM Cup 2026 `[Đ]`, Anh → Trung / Ba Tư / Nga, 10 triệu tài liệu, nDCG@20 trên dev: SPLARE-7B 0.498, SPLADE-8B 0.512, RRF 0.517. Sau Qwen3-Reranker-4B: 0.545 trên SPLARE, 0.548 trên bản gộp. Mức tăng của gộp từ +0.019 còn +0.003 (tính lại, khoảng 16%) — [arXiv 2602.20986](https://arxiv.org/abs/2602.20986).
- Cùng bài: RRF giữa danh sách tầng đầu và danh sách đã xếp lại đạt **0.559**, hơn chỉ dùng reranker 0.011; độ sâu xếp lại 100–200 tốt nhất, 500–1000 kém hơn (0.534–0.541) — [arXiv 2602.20986](https://arxiv.org/abs/2602.20986).
- NeuCLIRBench: nhiều reranker không hơn chính danh sách gộp 0.590: jina 0.469, Qwen3-Reranker-0.6B 0.489, mT5-XXL 0.551, Qwen3-Reranker-4B và 8B 0.590; chỉ reranker có suy luận hoặc listwise vượt (Rank1 0.628, RankQwen-32B 0.640, Rank-K 0.654) — [NeuCLIRBench](https://arxiv.org/abs/2511.14758).
- PAN 2026 (tìm nguồn cho đoạn văn khoa học, đơn ngữ) `[P]`: BGE-M3 + BM25 nDCG@10 0.6128; bge-reranker-v2-m3 thay hẳn điểm còn 0.4908; trộn 0.7 reranker + 0.3 điểm gộp lên 0.6422 — [CEUR Vol-4283 paper 394](https://ceur-ws.org/Vol-4283/paper394.pdf).

**Trộn khung nhìn gốc và khung nhìn dịch**

- Nội suy embedding truy vấn `[P]`, mMARCO, 1.484 truy vấn, BGE-M3: hỗn hợp tốt nhất hơn đầu mút tốt nhất ở 88/105 cấu hình, trung bình +0.70 điểm nDCG@10; nhưng **khi tài liệu là tiếng Anh, Δ trung bình −0.04**. Với cặp Anh–Ả Rập trên tài liệu tiếng Anh: E5 −0.042, GTE −0.217, jina-v3 +0.010, Qwen3-0.6B −0.446, 4B +0.002, 8B +0.069 — [arXiv 2606.13537](https://arxiv.org/abs/2606.13537).
- Tra luật lao động, Anh → Việt `[B]`, 231 câu hỏi, BGE-M3, R@5: sparse 0.032, dense 0.358, RRF 0.350; dịch truy vấn rồi mới gộp 0.394. Vị trí đặt bước dịch không có tác động phát hiện được bằng thống kê — [arXiv 2609.27376](https://arxiv.org/abs/2609.27376).
- DELTA/DeLP `[P]`, MKQA ∩ KILT, 2.700 câu, BGE-M3, Recall@50 (%), truy vấn gốc → bản dịch tiếng Anh: Ả Rập 13.36 → 23.57, Đức 21.62 → 26.40 — [arXiv 2601.02956](https://arxiv.org/abs/2601.02956).

**Trọng số theo ngôn ngữ và nhánh yếu trong phép gộp**

- CheckThat! 2026, tweet tiếng Đức chưa dịch → bài khoa học tiếng Anh `[P]`: BM25 MRR@5 0.1484, multilingual-e5-large 0.3788, RRF có trọng số **0.2997** (Đức giảm 0.079, Pháp giảm 0.026, tiếng Anh tăng 0.042) — [CEUR Vol-4283 paper 91](https://ceur-ws.org/Vol-4283/paper91.pdf).
- UAE GovTrust `[P]`, chỉ 36 truy vấn Ả Rập và 22 thẻ dịch vụ tiếng Anh: RRF vẫn cấp hạng cho tài liệu có điểm BM25 bằng 0; bỏ các tài liệu đó, số lần trúng đầu của truy vấn Ả Rập tăng 16/36 → 28/36 — [arXiv 2610.32608](https://arxiv.org/abs/2610.32608).
- Gộp có trọng số chọn bằng cross-validation, tiếng Hà Lan `[P]`, 14.500 truy vấn: BM25 + Qwen3-0.6B hơn nhánh tốt nhất ở 4/5 tập (+0.004 đến +0.061 MRR, đã hiệu chỉnh Holm). **Thêm nhánh thứ ba yếu hơn (static embedding) nhận trọng số 0 ở cả 50 lần chọn**; ép trọng số dương làm giảm 0.010–0.036 — [arXiv 2608.02112](https://arxiv.org/abs/2608.02112).
- LoRA chỉ ở phía truy vấn, bật khi hai ngôn ngữ khác nhau `[P]`: nDCG@10 xuyên ngữ 0.241 → 0.291, cùng ngôn ngữ không đổi; cần 113.043 dòng huấn luyện — [arXiv 2610.02875](https://arxiv.org/abs/2610.02875).

### Inferences

- Con số 16–30% của tài liệu gần với kết quả riêng của dự án (reranker mạnh hơn chỉ giữ 10–16% mức tăng khi vào ensemble). Thêm ứng viên hoặc đổi công thức gộp vì vậy khó tạo ra Δ T1 đủ lớn để đo (cần khoảng 0.008–0.011).
- Kết quả của Naver và PAN (giữ điểm tầng đầu bên cạnh điểm reranker) cùng chiều với L19. Dự án đã khai thác phần này.
- Không nên thử trộn embedding claim gốc với bản dịch: số liệu tốt nhất cho tài liệu tiếng Anh là quanh 0, và tỷ lệ trộn trong bài được chọn ngay trên truy vấn test nên còn lạc quan.

### Gaps

- Không tìm thấy bài nào chọn trọng số gốc / dịch **theo từng truy vấn** dựa trên chất lượng dịch.
- Không bài nào đo phần còn lại của gộp sau một LTR (chỉ có sau reranker). Các số "sau reranker" ở trên đều không có kiểm định.
- Trong mMARCO, tiếng Anh là truy vấn gốc và ngôn ngữ khác là bản dịch máy, ngược với dự án.

## 3. Thiên lệch và thiếu nhất quán ngôn ngữ ở embedding và reranker: đo thế nào, lớn bao nhiêu với Ả Rập và Đức, sửa thế nào khi ít dữ liệu?

### Takeaway

Phần lớn bài đo thiên lệch trên kho tài liệu trộn ngôn ngữ; cách sửa của họ (dịch chuyển vector, bỏ đặc trưng ngôn ngữ) không đổi thứ hạng khi kho chỉ có tiếng Anh. Với kho tiếng Anh, vấn đề còn lại là claim gốc và bản dịch cho hai thứ hạng khác nhau, và chênh lệch này ở Ả Rập lớn hơn Đức với đa số mô hình.

### Cited Findings

- CLIRudit `[Đ]`, 357.710 truy vấn từ khóa tiếng Anh → 16.389 abstract tiếng Pháp, MAP (không dịch / QT / DT / truy vấn vàng): BM25 0.181 / 0.390 / 0.549 / 0.611; SPLADE++ 0.284 / 0.426 / 0.572 / 0.609; multilingual-e5 0.434 / 0.412 / 0.490 / 0.526; PLAID-X 0.578 / 0.548 / 0.586 / 0.605; NV-Embed-v2 0.580 / 0.575 / 0.586 / 0.600 — [arXiv 2504.16264](https://arxiv.org/abs/2504.16264).
- Cùng bài: với dense và late interaction đa ngữ, dịch truy vấn hơi hại so với để nguyên; lỗi dịch tập trung ở tên riêng — [arXiv 2504.16264](https://arxiv.org/abs/2504.16264).
- LAURA (ACL 2026) `[P]`, BGE reranker trên kho trộn ngôn ngữ: trên 70% top 5 là tiếng Anh hoặc ngôn ngữ của truy vấn; recall char-3gram so với oracle (Llama-8B): Ả Rập 32.7 so với 53.6, Đức 62.8 so với 76.5. Huấn luyện lại với 17.360 truy vấn: Ả Rập 31.7 → 32.9 (p = 5e-4), Đức 60.3 → 62.1 — [arXiv 2604.20199](https://arxiv.org/abs/2604.20199).
- MLAIRE `[B]` đo tỷ lệ mô hình ưu tiên tài liệu cùng ngôn ngữ với truy vấn (LPR, %). Trên XQuAD, Ả Rập / Đức: multilingual-e5-base 99.66 / 99.66; Qwen3-0.6B 75.80 / 54.96 — [arXiv 2605.07249](https://arxiv.org/abs/2605.07249).
- SHIFT `[B]`: trừ một vector ngôn ngữ cố định khỏi embedding tài liệu; multilingual-e5-large nDCG@20 0.633 → 0.737, BGE-M3 0.715 → 0.717, Qwen3-0.6B 0.721 → 0.725 — [arXiv 2606.18801](https://arxiv.org/abs/2606.18801).
- LangSAE Editing `[B]`, multilingual-e5-large, truy vấn Ả Rập trên kho trộn: Belebele nDCG@20 0.4853 → 0.6810 — [arXiv 2601.04768](https://arxiv.org/abs/2601.04768).
- LaKDA `[B]`, 24 ngôn ngữ EU: tương quan thứ hạng giữa các phiên bản ngôn ngữ của cùng truy vấn (MRC@5 × 100) chỉ 0.6 với BM25, 13.1 với mBERT DPR, 11.7 với XLM-R; sau chưng cất, MRR@100 tiếng Đức 49.7 → 65.3 — [arXiv 2509.06195](https://arxiv.org/abs/2509.06195).
- CLEAR `[B]`, fine-tune tương phản hai chiều multilingual-e5-base: XQuAD Ả Rập 87.29 → 89.83 và 91.22 → 92.61, tập ứng viên nhỏ — [arXiv 2604.05821](https://arxiv.org/abs/2604.05821).
- Ép căn chỉnh Anh–X chỉ với 2.800 mẫu `[B]`: trên kho trộn Anh + Ả Rập, tỷ lệ truy vấn Ả Rập có cả hai bản tài liệu trong top 10 (Comp@10, XQuAD) tăng từ 8.91 lên 53.53 với multilingual-e5-base, nhưng BGE-M3 chỉ 65.71 → 67.98 — [arXiv 2604.05684](https://arxiv.org/abs/2604.05684).
- ChemCLIR-Bench `[B]`, bằng sáng chế, không có Ả Rập; R@10 cùng ngôn ngữ → khác ngôn ngữ: BGE-M3 0.64 → 0.47, Qwen3-0.6B 0.62 → 0.45, e5-large-instruct 0.73 → 0.09 — [arXiv 2609.23231](https://arxiv.org/abs/2609.23231).
- Truy vấn trộn ngôn ngữ (code-switching) `[B]`: điểm trung bình giảm 11.31 với ColBERTv2, 6.56 với BM25, 4.74 với Qwen3-0.6B, 2.38 với BGE-M3, 2.93 với bge-reranker-v2-m3 — [arXiv 2604.17632](https://arxiv.org/abs/2604.17632).
- LLM kiểm chứng xuyên ngữ `[P]`, 20 ngôn ngữ: chỉ dẫn bằng ngôn ngữ gốc kém chỉ dẫn tiếng Anh trung bình 3.86–4.00 điểm macro-F1 khi zero-shot; chênh lệch mất khi thêm mô tả tác vụ — [arXiv 2509.25138](https://arxiv.org/abs/2509.25138).

### Inferences

- Với kho chỉ có tiếng Anh, trừ một vector cố định khỏi mọi tài liệu làm điểm của mọi tài liệu thay đổi cùng một lượng cho mỗi truy vấn (tích vô hướng, chưa chuẩn hóa lại). Thứ hạng gần như không đổi, nên SHIFT và LangSAE không áp dụng được.
- Dự án có sẵn cả hai khung nhìn cho e5, jina và Qwen3-Embedding. Có thể đo độ thiếu nhất quán (overlap@k, tương quan thứ hạng gốc với dịch) mà không cần GPU, làm số liệu cho L25.

### Gaps

- Không có bài nào đo độ thiếu nhất quán của Ả Rập phương ngữ so với bản dịch trên kho tiếng Anh.
- LAURA, MLAIRE, SHIFT, LangSAE đều đo trên kho trộn ngôn ngữ; độ lớn của chúng không chuyển thẳng sang dự án.

## 4. Claim → bài khoa học và claim → fact-check, 2025–2026: tổ hợp nào thắng, hơn bao nhiêu?

### Takeaway

Các đội đứng đầu thắng nhờ fine-tune bộ truy hồi và reranker, không nhờ công thức gộp. Với tiếng Đức, BM25 trên claim chưa dịch làm hỏng phép gộp hoặc không thêm gì; dịch trước rồi gộp mới có ích.

### Cited Findings

**CheckThat! 2026 Task 1 (tweet Anh / Đức / Pháp → 10.000 bài tiếng Anh, MRR@5).** Hệ đứng đầu (Claim2Source) và các hệ khác đã ghi ở vòng 2026-12-23; dưới đây là ba bài mới, đều chỉ báo cáo một lượt chạy và không có CI.

| Bài | Cấu hình | Anh | Đức | Pháp |
|---|---|---|---|---|
| [Paper 91](https://ceur-ws.org/Vol-4283/paper91.pdf) `[P]` | BM25, không dịch | 0.5298 | 0.1484 | 0.2481 |
| | multilingual-e5-large | 0.4954 | 0.3788 | 0.4579 |
| | RRF có trọng số | 0.5371 | 0.2997 | 0.4316 |
| | RRF, e5 fine-tune | 0.5731 | 0.5025 | 0.6517 |
| [Paper 76](https://ceur-ws.org/Vol-4283/paper76.pdf) `[P]` | multilingual-e5-large | 0.4671 | 0.3699 | 0.4524 |
| | BM25 + dense, không dịch | 0.5311 | 0.1035 | 0.1968 |
| | Hệ đầy đủ, dịch bằng MarianMT | 0.5304 | 0.4032 | 0.5449 |
| | Hệ đầy đủ, dịch bằng NLLB-600M | 0.5304 | 0.3744 | 0.5455 |
| | Hệ đầy đủ + SPLADE | 0.5221 | 0.4047 | 0.5249 |
| [Paper 83](https://ceur-ws.org/Vol-4283/paper83.pdf) `[P]` | e5 fine-tune, chỉ dense | 0.5613 | 0.4680 | 0.5899 |
| | e5 fine-tune + BM25 (α = 0.81) | 0.6150 | 0.4659 | 0.5905 |
| | thêm BGE-M3 zero-shot (RRF ba nhánh) | 0.5760 | 0.4330 | 0.5780 |

- Ở paper 83, mMiniLM MS MARCO xếp lại top 50 làm tiếng Đức giảm từ 0.4658 xuống 0.3112 (claim chưa dịch) — [paper 83](https://ceur-ws.org/Vol-4283/paper83.pdf).
- KhyontekAI `[P]`, tiếng Anh dev MRR@5: dense 0.5842 → CE 0.5948 → CE fine-tune 0.6222; độ sâu 20–100 không đổi (0.5942–0.5931); test 0.5565 so với 0.7628 của đội đứng đầu — [arXiv 2610.15837](https://arxiv.org/abs/2610.15837).

**Claim → fact-check (MultiClaim, SemEval-2025 Task 7)**

- Multilingual vs Crosslingual PFCR `[P]`, 850 bài đăng xuyên ngữ, S@10 của multilingual-e5-large: 0.6324 → bge-reranker-v2-m3 0.7069 → LLM xếp lại 0.7283. CE thêm trung bình 5.32 điểm ở xuyên ngữ, chỉ 1.37 điểm ở đa ngữ cùng tiếng — [arXiv 2505.22118](https://arxiv.org/abs/2505.22118).
- MultiMind `[P]`, BGE-M3, dev R@10 xuyên ngữ: claim gốc 0.392, bản dịch tiếng Anh 0.473. Đơn ngữ: Ả Rập gốc 0.846 so với dịch 0.795; Đức gốc 0.663 so với dịch 0.711 — [arXiv 2512.20950](https://arxiv.org/abs/2512.20950).
- UWBa `[P]`: chỉ dùng bản dịch tiếng Anh vì mô hình đa ngữ trên văn bản gốc kém hơn; trộn NV-Embed với GPT hoặc Mistral embedding cho S@10 dev trung bình 0.90, bằng NV-Embed một mình; ở xuyên ngữ trộn không giúp — [arXiv 2508.09517](https://arxiv.org/abs/2508.09517).

### Inferences

- Ba bài CheckThat! ủng hộ lựa chọn hiện tại của dự án: nhánh từ vựng chỉ chạy trên bản dịch. Thêm BM25 trên claim Đức hoặc Ả Rập gốc không có cơ sở.
- SPLADE thêm vào hệ đã có BM25 + dense + dịch gần như không đổi tiếng Đức (+0.0015, một lượt chạy), cùng chiều với L21.
- Mức tăng lớn của CE ở xuyên ngữ (+5.32 điểm) ủng hộ L29: phần có ích của bản dịch thứ hai đến từ CE.

### Gaps

- Không bài nào có truy vấn Ả Rập → bài khoa học tiếng Anh.
- Paper 76 không tách riêng tác động của dịch khỏi tác động của reranker; hàng "không dịch" có thể đã qua một reranker tiếng Anh, bài không nói rõ.

## 5. Truy vấn Ả Rập phương ngữ: có benchmark nào đo phần mất so với MSA không?

### Takeaway

Không tìm thấy benchmark nào đo truy vấn Levantine hoặc Gulf tìm tài liệu tiếng Anh. Bằng chứng gần nhất là vài tập nhỏ hoặc không ghép cặp: mất khoảng 0.05–0.12 R@1 khi đổi từ MSA sang Ai Cập, và R@5 không đổi.

### Cited Findings

- Ar_EduText `[P]`, 158 câu hỏi, 19 đoạn MSA, câu hỏi MSA → Ai Cập, R@1: E5-large 0.88 → 0.81, BGE-M3 0.861 → 0.804, E5-small 0.867 → 0.817, OpenAI ada 0.823 → 0.778, AraBERT 0.595 → 0.475; R@5 của E5-large giữ 0.994 — [arXiv 2408.07425](https://arxiv.org/abs/2408.07425).
- Swan/ArabicMTEB `[P]`, điểm truy hồi MSA / Ai Cập / Maroc: multilingual-e5-base 74.56 / 56.34 / 53.91; multilingual-e5-large 78.65 / 61.34 / 60.66; OpenAI-3-large 81.49 / 78.45 / 64.90; Swan-Large 82.19 / 83.55 / 65.35. Các tập truy vấn khác nhau, không phải so sánh ghép cặp. Phần truy hồi xuyên ngữ không có phương ngữ nào — [arXiv 2411.01192](https://arxiv.org/abs/2411.01192).
- WikiDIR, phương ngữ Đức `[P]` (truy vấn chuẩn, tài liệu phương ngữ): khi dùng biến thể phương ngữ, BM25 0.390 → 0.353, ColBERT 0.428 → 0.411 — [arXiv 2412.12806](https://arxiv.org/abs/2412.12806).
- Phương ngữ tiếng Anh (AAL so với WME) `[P]`, 4.999 truy vấn y tế ghép cặp, 112.165 tài liệu: reciprocal rank giảm 0.023 (Qwen3-8B) đến 0.051 (Llama-Nemotron-8B), BM25 giảm 0.024, mọi p < 2e-5. Dùng gpt-5-mini viết lại về dạng chuẩn (647 truy vấn thật): BGE +0.032, Nemotron +0.044, BM25 +0.023, nhưng Qwen3-8B −0.005 và OpenAI 0.000 (CI chứa 0); không mô hình nào có chênh lệch ban đầu mà khép được hết — [arXiv 2609.36534](https://arxiv.org/abs/2609.36534).

### Inferences

- Chuẩn hóa phương ngữ → MSA trước khi truy hồi chỉ đáng kể với mô hình yếu về phương ngữ (e5) và BM25. Dự án đã có bản dịch LLM đọc thẳng phương ngữ nên bước MSA trung gian có lẽ thừa.

### Gaps

- Không có benchmark Levantine hoặc Gulf → Anh, cũng không có cho → MSA với kho lớn. Đây là khoảng trống mà số liệu AR của dự án có thể đóng góp.

## 6. Một hoặc hai thay đổi nào đem lại tín hiệu mới cho ranker đã thấy 16 nhánh?

### Takeaway

Tài liệu không chỉ ra thay đổi truy hồi lai nào có khả năng cao vượt ngưỡng đo được. Ứng viên hợp lý nhất là khớp từ vựng đọc thẳng claim gốc (MILCO) làm feature cho pool sẵn có; kỳ vọng nhỏ, và phải qua cổng rẻ trên máy trước khi dùng Kaggle.

### Cited Findings

- Checkpoint `omai-research/milco-650m` có giấy phép Apache-2.0, thẻ mô hình liệt kê `de` và `ar`, cho hai phần điểm: 30.522 chiều từ vựng tiếng Anh và 250.002 chiều giữ token gốc (tên riêng, số, viết tắt) — [Hugging Face](https://huggingface.co/omai-research/milco-650m).
- Phần giữ token gốc (LexEcho) thêm 4.17% nDCG@10 trên MIRACL; ClimateFEVER của MILCO 30.8 so với SPLADE-v3 23.3 nhưng thua Qwen3-0.6B 42.1; SciFact 70.1 so với 71.0 và 69.7 — [MILCO](https://arxiv.org/abs/2510.00671).
- mLateOn `[P]`, late interaction đa ngữ 307M, Apache-2.0, có `de` và `ar`; MIRACL nDCG@10 Ả Rập / Đức 78.4 / 64.0 so với Qwen3-0.6B 70.2 / 54.4. **Bài không báo cáo kết quả xuyên ngữ nào** — [arXiv 2607.27178](https://arxiv.org/abs/2607.27178), [Hugging Face](https://huggingface.co/lightonai/mLateOn).
- MATE (SIGIR-AP 2026) `[P]`: mở rộng truy vấn trên QT + BM25, LLM chấm lại thứ hạng trước khi nhận từng đoạn mở rộng. NeuCLIR 2023–2024, 373 cặp topic–ngôn ngữ, nDCG@20: chỉ dịch 0.282, ADORE 0.385, MATE 0.422 (Qwen3.5-9B). Bài ghi rõ **chưa đánh giá với dense, hybrid hay reranker** — [Sadeghi & Lin 2026, DOI 10.1145/3848000.3850209](https://cs.uwaterloo.ca/~jimmylin/publications/Sadeghi_Lin_SIGIR-AP2026a.pdf).
- Hubness `[P]`: CSLS thu 63.5% khoảng cách đối xứng, Recall@1 của Qwen3-8B 0.146 → 0.188 trên 6.518 thành ngữ — [arXiv 2605.26575](https://arxiv.org/abs/2605.26575).

### Inferences

*(Đang viết tiếp: thí nghiệm đề xuất, danh sách không đề xuất.)*

### Gaps

*(Đang viết tiếp: bảng mức đọc, nguồn chỉ thấy qua snippet.)*
