# Truy hồi lai xuyên ngữ: bằng chứng 2022–2026 và thí nghiệm đề xuất

Ngày ghi: 2026-12-27. Chỉ gồm tài liệu chưa có trong năm vòng trước (`docs/research/2026-12-11` đến `2026-12-25`), hoặc tài liệu cũ được đọc sâu hơn (có ghi rõ).

- **Mức đọc** ghi sau mỗi nguồn: `[Đ]` gần như toàn văn, `[P]` phần kết quả và bảng, `[B]` abstract và bảng, `[A]` chỉ abstract. Nguồn chỉ thấy trong kết quả tìm kiếm không được dùng làm bằng chứng; chúng nằm ở cuối file.
- **Viết tắt:** QT là dịch truy vấn, DT là dịch tài liệu, LSR là learned sparse retrieval, LTR là learning to rank, RRF là reciprocal rank fusion, CE là cross-encoder.
- **"Tính lại"** là phép trừ của người ghi từ số in trong bài, không phải số bài báo cáo. Điểm ở thang 0–1 trừ khi ghi khác.
- **`[repo]`** là số đọc từ repo của dự án ngày 2026-12-27, không phải từ tài liệu. Lúc ghi, cấu hình chính là `final_full` (thứ hạng `mlft_full`, T1 OOF 0.4306 AR / 0.4614 DE). Notebook 09–12 đã chạy xong. Các notebook 13 (`ab_*`), 14 (`full_seed`), 15 (`src_*`, V25) và 16 (`fac_*`) đã đăng ký trước và đang chạy hoặc xếp hàng. Notebook 15 phủ một đề xuất ở bản nháp trước của ghi chú này, nên mục 6 đã được viết lại.

## 1. NeuCLIR 2022–2024, RAGTIME 2025 và đợt kế tiếp nói gì về sức mạnh và tính bổ sung của từng họ truy hồi?

### Takeaway

Trên tin tức, dense đa ngữ lớn và PLAID-X hơn rõ BM25, và gộp RRF đứng đầu tầng một. Trên abstract khoa học, RRF ba nhánh lại thua nhánh dense mạnh nhất (0.431 so với 0.472), và LSR xuyên ngữ (MILCO) thấp hơn BM25 trên bản dịch. Không overview nào kiểm định ý nghĩa thống kê giữa các họ.

### Cited Findings

**NeuCLIR 2024** — [arXiv 2509.14355](https://arxiv.org/abs/2509.14355) `[P]`

- Truy vấn tiếng Anh. Tin tức: 56 topic Trung, 68 Ba Tư, 64 Nga. Bài "tech docs" dùng abstract khoa học tiếng Trung, 71 topic — [NeuCLIR 2024](https://arxiv.org/abs/2509.14355).
- nDCG@20 (R@1000 trong ngoặc) — [NeuCLIR 2024](https://arxiv.org/abs/2509.14355):

  | Hệ | Trung | Ba Tư | Nga | Tech docs |
  |---|---|---|---|---|
  | Gộp sáu lượt (HLTCOE) | 0.569 (0.993) | 0.629 (0.974) | 0.526 (0.985) | 0.383 (0.922) |
  | PLAID-X, tài liệu gốc | 0.552 (0.947) | 0.607 (0.917) | 0.503 (0.968) | 0.372 (0.842) |
  | PLAID tiếng Anh trên DT | 0.541 (0.961) | 0.605 (0.940) | 0.494 (0.962) | 0.373 (0.838) |
  | BM25dt + SPLADEdt + PLAID (h2oloo) | 0.528 (0.917) | 0.598 (0.936) | 0.501 (0.960) | – |
  | BM25 DT + RM3 | 0.468 (0.874) | 0.455 (0.867) | 0.399 (0.876) | 0.252 (0.665) |
  | BM25 QT, không RM3 | 0.424 | 0.452 | 0.378 | 0.257 |
  | PSQ (không dùng MT) | 0.444 (0.871) | 0.487 (0.870) | 0.359 (0.842) | 0.272 (0.661) |

- Bản gộp của HLTCOE gồm hai bản PLAID, PSQ, BM25 QT + RM3, BM25 DT + RM3 và ISI SEARCHER. Notebook của đội ghi tech docs là 0.378 (gộp) và 0.368 (PLAID-X), hơi khác overview (0.383 và 0.372) — [HLTCOE, TREC 2024](https://trec.nist.gov/pubs/trec33/papers/hltcoe.neuclir.pdf) `[P]`.
- Lượt tốt nhất ở tech docs là ISI SEARCHER: 0.496 dù R@1000 chỉ 0.807. Overview ghi đa số hệ dùng cả văn bản gốc lẫn bản dịch, "with the exception of the best system" — [NeuCLIR 2024](https://arxiv.org/abs/2509.14355).

**NeuCLIR 2022** — [arXiv 2304.12367](https://arxiv.org/abs/2304.12367) `[P]`

- Trung bình theo loại lượt chạy, nDCG@20 (R@1000), Trung / Ba Tư / Nga: hybrid 0.419 (0.695) / 0.439 (0.788) / 0.516 (0.800); learned-sparse – / 0.449 (0.834) / 0.437 (0.791); sparse 0.283 (0.657) / 0.290 (0.712) / 0.294 (0.679); dense 0.199 (0.463) / 0.198 (0.497) / 0.224 (0.496). Đây là trung bình giữa các đội khác nhau, không phải so sánh có kiểm soát — [NeuCLIR 2022, Table 6](https://arxiv.org/abs/2304.12367).

**NeuCLIRBench** — [arXiv 2511.14758](https://arxiv.org/abs/2511.14758) `[Đ]` (vòng trước mới thấy qua snippet)

- Tin tức Trung / Ba Tư / Nga, ít nhất 147 topic mỗi ngôn ngữ, 250.128 nhãn. nDCG@20 trung bình: BGE-M3 sparse 0.061, multilingual-e5-large 0.289, BM25 QT 0.376, Qwen3-Embedding-0.6B 0.422, BM25 DT 0.429, MILCO 0.467, PLAID-X 0.495, Qwen3-Embedding-4B 0.538, Qwen3-Embedding-8B 0.555, **RRF của PLAID-X + MILCO + Qwen3-8B 0.590** — [NeuCLIRBench](https://arxiv.org/abs/2511.14758).

**NeuCLIRTech (abstract khoa học)** — [arXiv 2602.05334](https://arxiv.org/abs/2602.05334) `[B]`

- 396.209 abstract khoa học tiếng Trung, 110 truy vấn tiếng Anh, 35.962 nhãn. nDCG@20 (tỷ lệ kết quả top 20 đã được chấm) — [NeuCLIRTech, Table 1](https://arxiv.org/abs/2602.05334):

  | Hệ | nDCG@20 | Judged@20 |
  |---|---|---|
  | multilingual-e5-large | 0.151 | 0.43 |
  | BM25 DT | 0.237 | 1.00 |
  | **MILCO** | **0.264** | **0.66** |
  | BM25 QT | 0.274 | 1.00 |
  | PLAID-X | 0.362 | 0.93 |
  | Qwen3-Embedding-0.6B | 0.377 | 0.77 |
  | **RRF của Qwen3-8B + PLAID-X + MILCO** | **0.431** | 0.96 |
  | Qwen3-Embedding-4B | 0.450 | 0.83 |
  | **Qwen3-Embedding-8B** | **0.472** | 0.87 |

- Bài cảnh báo rằng hệ không nằm trong pool chấm có thể bị thấp giả, nên cần đọc cùng Judged@20 — [NeuCLIRTech](https://arxiv.org/abs/2602.05334).

**RAGTIME 2025** — [arXiv 2602.10024](https://arxiv.org/abs/2602.10024) `[P]`

- Truy vấn tiếng Anh, tin tức Ả Rập / Trung / Nga / Anh, chỉ 16 yêu cầu được chấm. nDCG@20 (R@1000): BM25 0.417 (0.551), PLAID-X 0.496 (0.537), LSR 0.512 (0.685), Qwen embed 0.535 (0.722), RRF ba nhánh 0.602 (0.796), RRF + phản hồi giả 0.607 (0.801), Qwen3-8B + jina xếp lại 0.661 (0.610) — [RAGTIME 2025](https://arxiv.org/abs/2602.10024).
- RAGTIME 2026, nguồn mâu thuẫn: overview 2025 ghi sẽ giữ Ả Rập, Trung, Anh, Nga; trang của track (cập nhật 2026-12-16) liệt kê Anh, **Tây Ban Nha**, Trung, Nga và nói điểm cuối 2026 chưa có — [trec-ragtime.github.io](https://trec-ragtime.github.io/), [RAGTIME 2025](https://arxiv.org/abs/2602.10024).

**MILCO, cùng chiều với dự án (truy vấn → tài liệu tiếng Anh)** — [arXiv 2510.00671](https://arxiv.org/abs/2510.00671) `[P]`

- MKQA, R@100 (%), truy vấn Ả Rập / Đức: MILCO 74.9 / 76.6; BGE-M3 dense 71.1 / 76.2; multilingual-e5-large 68.7 / 76.9; Qwen3-8B 64.75 / 69.69; PLAID-X 64.2 / 76.0; Qwen3-0.6B 44.8 / 61.6; BGE-M3 sparse 23.5 / 43.3; BM25 không dịch 18.9 / 35.4 — [MILCO, Table 9](https://arxiv.org/abs/2510.00671).
- Khoảng cách Đức − Ả Rập (tính lại): MILCO 1.7 điểm, BGE-M3 dense 5.1, multilingual-e5-large 8.2, PLAID-X 11.8, Qwen3-0.6B 16.8 — [MILCO](https://arxiv.org/abs/2510.00671).
- SPLADE-X và BLADE cần một mô hình riêng cho từng cặp ngôn ngữ — [MILCO](https://arxiv.org/abs/2510.00671).

### Inferences

- Bằng chứng gần miền dự án nhất là NeuCLIRTech (gần 400 nghìn abstract, nhưng chiều Anh → Trung). Ở đó RRF không trọng số kém Qwen3-8B 0.041. Điều này khớp với việc dự án thấy LTR hơn RRF (L1).
- MILCO có hai bằng chứng ngược chiều. MKQA (câu hỏi Wikipedia, Ả Rập → Anh) cho nó đứng đầu và có khoảng cách Đức − Ả Rập nhỏ nhất. NeuCLIRTech cho nó thấp hơn BM25, nhưng một phần ba kết quả đầu của nó chưa được chấm, nên số này yếu hơn vẻ ngoài.
- Trong 16 nhánh của dự án, SPLADE và ColBERTv2 chỉ đọc bản dịch tiếng Anh. LSR hoặc late interaction đọc claim gốc là loại duy nhất chưa có.

### Gaps

- Không có kiểm định thống kê theo cặp giữa các họ ở NeuCLIR 2024, NeuCLIRBench, NeuCLIRTech, RAGTIME 2025. Điểm từng topic của TREC cần tài khoản tham dự (trang trả lỗi 401), nên tôi không tự tính được.
- Không track nào có truy vấn Ả Rập hoặc Đức tìm tài liệu tiếng Anh; mọi track đều hỏi bằng tiếng Anh.
- RAGTIME 2025 không có bảng riêng cho Ả Rập; 16 yêu cầu là quá ít.

## 2. Thiết kế gộp nào hiệu quả giữa các ngôn ngữ, và còn lại bao nhiêu sau CE hoặc LTR?

### Takeaway

Mức tăng của gộp ở tầng đầu là có thật, nhưng phần lớn mất đi sau reranker mạnh. Trên tin tức, trung bình còn khoảng 16–32%. Trên hai nguồn gần dự án nhất (abstract khoa học xuyên ngữ và claim khoa học SciFact), phần còn lại chỉ từ −0.006 đến +0.007 nDCG. Giữ điểm tầng đầu bên cạnh điểm reranker thì vẫn có ích, đúng với L19. Không tìm thấy cách gộp gốc / dịch theo từng truy vấn nào đã được kiểm chứng.

### Cited Findings

**Phần còn lại sau reranker** (mọi Δ là tính lại; không nguồn nào kiểm định)

| Nguồn | Thay đổi ở tầng đầu | Δ tầng đầu | Δ sau reranker |
|---|---|---|---|
| [NeuCLIR 2024, tech docs](https://arxiv.org/abs/2509.14355) `[P]`, 71 topic, hệ h2oloo ([mô tả lượt chạy](https://trec.nist.gov/pubs/trec33/appendices/trec2024-neuclir-tech.html)) | Thêm ColBERT-X đọc tài liệu gốc vào RRF của BM25 QT + BM25 DT + GTE-Qwen2 | nDCG@20 0.309 → 0.388 (**+0.079**) | monoT5 −0.004; thêm RankZephyr −0.006; Llama-3.1-70B −0.003; GPT-4o +0.006; gộp hai bản listwise −0.002 |
| [HYRR](https://arxiv.org/abs/2212.10528) `[P]`, **SciFact**, đơn ngữ Anh | Hybrid thay cho nhánh đơn tốt nhất | nDCG@10 0.677 → 0.706 (**+0.029**) | −0.002; −0.001; +0.007 (ba reranker) |
| [NeuCLIR 2024](https://arxiv.org/abs/2509.14355) `[P]`, HLTCOE, Trung / Ba Tư / Nga / tech docs | Gộp sáu lượt thay cho PLAID-X | +0.017 / +0.022 / +0.023 / +0.011 | mT5: +0.002 / +0.009 / +0.005 / +0.006. Thêm GPT-4: +0.014 / +0.014 / −0.008 / −0.001 |
| [Naver, WSDM Cup 2026](https://arxiv.org/abs/2602.20986) `[Đ]`, Anh → Trung / Ba Tư / Nga, 10 triệu tài liệu, dev | RRF của SPLARE + SPLADE thay cho SPLARE | nDCG@20 0.498 → 0.517 (**+0.019**) | Qwen3-Reranker-4B trên 100 ứng viên: 0.545 → 0.548 (+0.003) |
| [Appl. Sci. 16(10) 4813](https://doi.org/10.3390/app16104813) `[P]`, SciFact, đơn ngữ Anh | Chênh giữa ba cặp dense + BM25 | nDCG@10 0.390–0.475 (0.085) | MiniLM MS MARCO: 0.512–0.523 (0.011) |

- Con số 16–32% trên tin tức là tính lại từ bảng trên: Naver 16%; HLTCOE trung bình ba ngôn ngữ 26% với mT5 và 32% khi thêm GPT-4. Từng ngôn ngữ dao động mạnh, từ −35% đến 82%, nên không dùng con số này cho abstract khoa học.
- Ở ablation h2oloo, lợi ích còn sót nằm ở phần sâu của danh sách, không ở đầu. R@100 tăng 0.097 trước reranker và 0.019 sau monoT5. AP tăng 0.069 trước và 0.008–0.019 sau năm reranker (tính lại) — [NeuCLIR 2024, Table 12](https://arxiv.org/abs/2509.14355).
- Ở Naver, khi xếp lại từ 50 ứng viên trở lên, bản gộp chỉ hơn nhánh đơn 0.000 đến 0.007 (tính lại). Độ sâu 100–200 tốt nhất; 500–1000 kém hơn (0.534–0.541) — [arXiv 2602.20986](https://arxiv.org/abs/2602.20986).
- NeuCLIRBench: nhiều reranker không hơn chính danh sách gộp 0.590: jina 0.469, Qwen3-Reranker-0.6B 0.489, mT5-XXL 0.551, Qwen3-Reranker-4B và 8B 0.590. Chỉ reranker có suy luận hoặc listwise vượt (Rank1 0.628, RankQwen-32B 0.640, Rank-K 0.654) — [NeuCLIRBench](https://arxiv.org/abs/2511.14758).

**Giữ điểm tầng đầu bên cạnh điểm reranker**

- Naver: RRF giữa danh sách tầng đầu và danh sách đã xếp lại đạt **0.559**, hơn chỉ dùng reranker 0.011 — [arXiv 2602.20986](https://arxiv.org/abs/2602.20986).
- PAN 2026 (tìm nguồn cho đoạn văn khoa học, đơn ngữ) `[P]`: BGE-M3 + BM25 nDCG@10 0.6128; để bge-reranker-v2-m3 thay hẳn điểm thì còn 0.4908; trộn 0.7 reranker + 0.3 điểm gộp lên 0.6422 — [CEUR Vol-4283 paper 394](https://ceur-ws.org/Vol-4283/paper394.pdf).

**Sau LTR** (chỉ tìm được hai bài, đều đơn ngữ, đều dùng LightGBM)

- FERN `[P]`, tìm bảng cho text-to-SQL, 120 feature, ba bộ truy hồi đóng băng (BM25, Qwen3, BGE), 1.534 câu hỏi, complete@5. Đủ feature 93.9; chỉ feature truy hồi 86.2; chỉ feature khác 91.9, tức **cả nhóm truy hồi góp +2.0, CI 95% [1.0, 2.9]**. Nhưng bỏ từng họ một thì đa số không đo được: tám họ, gồm cả họ điểm truy hồi, có Δ từ −0.3 đến +0.1 và CI chứa 0 — [arXiv 2611.14477, Table 9 và 10](https://arxiv.org/abs/2611.14477).
- ABAI tại COLIEE 2026 `[P]`, tìm án lệ, LightGBM trên 34 feature gồm **cả điểm truy hồi lẫn điểm CE**, F1 0.311 (cross-validation). Bỏ CE −0.075; bỏ năm feature trùng từ (#5–9: TF-IDF, Jaccard, bigram, độ dài, thuật ngữ; các cột BM25 vẫn giữ) −0.023; bỏ GNN + BGE-M3 −0.012; bỏ GraphRAG −0.006; bỏ bi-encoder **−0.001**, và tác giả ghi tín hiệu này phần lớn đã nằm trong CE và BM25. Không có CI — [arXiv 2609.26237, Table 4](https://arxiv.org/abs/2609.26237).
- Cùng bài, tám seed: thêm feature **đo bất đồng giữa điểm từ vựng và điểm ngữ nghĩa** chỉ hơn bản có feature đồ thị trích dẫn 0.0023 F1, có seed âm. Tác giả kết luận feature này trùng với điểm BM25 và CE mà ranker đã có. Ở phía xếp hạng, thay đổi duy nhất qua kiểm định theo seed là đồ thị trích dẫn (+0.0141, p = 0.0078) — [arXiv 2609.26237](https://arxiv.org/abs/2609.26237).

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

- Trả lời thẳng câu hỏi về thiết kế gộp:

  | Thiết kế | Bằng chứng ở trên | Với dự án |
  |---|---|---|
  | RRF không trọng số | Giúp khi các nhánh ngang sức; hại khi có nhánh yếu | Đã thay bằng LTR (L1) |
  | Trọng số học theo dữ liệu hoặc ngôn ngữ | Giúp vừa phải; nhánh yếu nhận trọng số 0 | LTR đã học việc này, có cột `lang_ar` |
  | Trọng số theo từng truy vấn | Không tìm thấy bài nào cho cặp gốc / dịch | Chưa có căn cứ |
  | Nội suy embedding gốc – dịch | Quanh 0 khi tài liệu là tiếng Anh | Không thử |
  | Feature đo bất đồng giữa hai nhánh | Trùng thông tin khi đã có LTR | Không ưu tiên |
  | Trộn lại điểm tầng đầu sau reranker | So với bên tốt hơn trong hai bên: +0.011 (Naver), +0.029 (PAN) | Đã có, là L19 |

- Tài liệu và số của dự án cùng chiều. `[repo]` Thêm năm họ nhánh vào pool làm recall tăng +0.045 / +0.040 nhưng T1 −0.0001 (L17). Thêm feature của năm nhánh trên bản dịch AR thứ hai cho T1 AR +0.0006, CI 95% [−0.0048, +0.0062] (`mlft_br`, 2026-12-27).
- Ablation h2oloo là phép đối chứng gần nhất cho L17: cũng thêm late interaction vào BM25 + dense trên abstract khoa học. Nó khác ở chiều ngôn ngữ (Anh → Trung) và ở reranker (LLM listwise).
- **Dùng được ngay cho paper, không cần GPU:** một bảng "mức tăng tầng đầu → phần còn lại sau rerank" gồm năm nguồn trên và L17. Phải ghi rõ các hàng dùng metric khác nhau và không có CI, trừ hàng của dự án. Khi V25 có kết quả, hiệu giữa `nce_*` (chưa có CE) và `src_*` (đã có CE) là phép đo tương ứng trên dữ liệu dự án, có CI.

### Gaps

- Không tìm thấy bài **xuyên ngữ** nào bỏ từng nguồn truy hồi khỏi một ranker học đã có điểm CE. Ở đơn ngữ thì đã có: ABAI làm phép bỏ nhóm kiểu này, không có CI. Khi viết về tính mới của V25 nên ghi "xuyên ngữ, có CI", không ghi "chưa bài nào đo". L17, L19 và V25 lấp được chỗ này.
- Không tìm thấy bài nào chọn trọng số gốc / dịch theo từng truy vấn dựa trên chất lượng dịch. QTT-RAG `[A]` chỉ gắn nhãn chất lượng dịch cho LLM sinh câu trả lời, không dùng để truy hồi — [arXiv 2510.23070](https://arxiv.org/abs/2510.23070).
- Bài Appl. Sci. có baseline thấp, không có hàng "dense + CE", và bảng kiểm định của nó không khớp bảng kết quả ở SciBERT (Δ 0.351 so với 0.183). Chỉ dùng làm bằng chứng phụ.
- Trong mMARCO, tiếng Anh là truy vấn gốc và ngôn ngữ khác là bản dịch máy, ngược với dự án. Tỷ lệ trộn được chọn ngay trên truy vấn test nên số còn lạc quan.
- Không tìm thấy notebook TREC 2024 của h2oloo; mô tả lượt chạy lấy từ phụ lục của NIST.

## 3. Thiên lệch và thiếu nhất quán ngôn ngữ ở embedding và reranker: đo thế nào, lớn bao nhiêu với Ả Rập và Đức, sửa thế nào khi ít dữ liệu?

### Takeaway

Phần lớn bài đo thiên lệch trên kho trộn ngôn ngữ; cách sửa của họ không đổi thứ hạng khi kho chỉ có tiếng Anh. Với kho tiếng Anh, vấn đề còn lại là claim gốc và bản dịch cho kết quả khác nhau. Số sẵn có của dự án cho thấy phần mất này ở Ả Rập lớn hơn Đức 1,8 đến 3,6 lần, và dịch claim thu hẹp 71–89% chênh lệch giữa hai ngôn ngữ.

### Cited Findings

- CLIRudit `[Đ]`, 357.710 truy vấn từ khóa tiếng Anh → 16.389 abstract tiếng Pháp, MAP (không dịch / QT / DT / truy vấn vàng): BM25 0.181 / 0.390 / 0.549 / 0.611; SPLADE++ 0.284 / 0.426 / 0.572 / 0.609; multilingual-e5 0.434 / 0.412 / 0.490 / 0.526; PLAID-X 0.578 / 0.548 / 0.586 / 0.605; NV-Embed-v2 0.580 / 0.575 / 0.586 / 0.600 — [arXiv 2504.16264](https://arxiv.org/abs/2504.16264).
- Cùng bài: với dense và late interaction đa ngữ, dịch truy vấn hơi hại so với để nguyên; lỗi dịch tập trung ở tên riêng — [arXiv 2504.16264](https://arxiv.org/abs/2504.16264).
- LAURA (ACL 2026) `[P]`, BGE reranker trên kho trộn ngôn ngữ: trên 70% top 5 là tiếng Anh hoặc ngôn ngữ của truy vấn; recall char-3gram so với oracle (Llama-8B): Ả Rập 32.7 so với 53.6, Đức 62.8 so với 76.5. Huấn luyện lại với 17.360 truy vấn: Ả Rập 31.7 → 32.9 (p = 5e-4), Đức 60.3 → 62.1 — [arXiv 2604.20199](https://arxiv.org/abs/2604.20199).
- MLAIRE `[B]` đo tỷ lệ mô hình ưu tiên tài liệu cùng ngôn ngữ với truy vấn (LPR, %). Trên XQuAD, Ả Rập / Đức: multilingual-e5-base 99.66 / 99.66; Qwen3-0.6B 75.80 / 54.96 — [arXiv 2605.07249](https://arxiv.org/abs/2605.07249).
- SHIFT `[B]`: trừ một vector ngôn ngữ cố định khỏi embedding tài liệu; multilingual-e5-large nDCG@20 0.633 → 0.737, BGE-M3 0.715 → 0.717, Qwen3-0.6B 0.721 → 0.725 — [arXiv 2606.18801](https://arxiv.org/abs/2606.18801).
- LangSAE Editing `[B]`, multilingual-e5-large, truy vấn Ả Rập trên kho trộn: Belebele nDCG@20 0.4853 → 0.6810 — [arXiv 2601.04768](https://arxiv.org/abs/2601.04768).
- LaKDA `[B]`, 24 ngôn ngữ EU: tương quan thứ hạng giữa các phiên bản ngôn ngữ của cùng truy vấn (MRC@5 × 100) chỉ 0.6 với BM25, 13.1 với mBERT DPR, 11.7 với XLM-R; sau chưng cất, MRR@100 tiếng Đức 49.7 → 65.3 — [arXiv 2509.06195](https://arxiv.org/abs/2509.06195).
- CLEAR `[B]`, fine-tune tương phản hai chiều multilingual-e5-base: XQuAD Ả Rập 87.29 → 89.83 và 91.22 → 92.61, tập ứng viên nhỏ — [arXiv 2604.05821](https://arxiv.org/abs/2604.05821).
- Ép căn chỉnh Anh–X chỉ với 2.800 mẫu `[B]`. Trên kho trộn Anh + Ả Rập, tỷ lệ truy vấn Ả Rập có cả hai bản tài liệu trong top 10 (Comp@10, XQuAD) tăng từ 8.91 lên 53.53 với multilingual-e5-base, nhưng BGE-M3 chỉ 65.71 → 67.98. Khi truy vấn và tài liệu khác ngôn ngữ (jina-v3, XQuAD, nDCG@1), truy vấn Anh 79.5 → 87.1 nhưng **truy vấn Ả Rập chỉ 80.6 → 81.9** — [arXiv 2604.05684](https://arxiv.org/abs/2604.05684).
- ChemCLIR-Bench `[B]`, bằng sáng chế, không có Ả Rập; R@10 cùng ngôn ngữ → khác ngôn ngữ: BGE-M3 0.64 → 0.47, Qwen3-0.6B 0.62 → 0.45, e5-large-instruct 0.73 → 0.09 — [arXiv 2609.23231](https://arxiv.org/abs/2609.23231).
- XBCP `[P]`, câu hỏi tiếng Anh, bằng chứng dịch sang 12 ngôn ngữ (không có Ả Rập), recall bằng chứng của agent: BM25 22.58 → 5.59, multilingual-e5-large 24.28 → 4.40, Qwen3-8B 42.91 → 23.95; riêng tiếng Đức 37.00 so với 49.20 của tiếng Anh — [arXiv 2606.15345](https://arxiv.org/abs/2606.15345).
- HealthDial `[P]`, hội thoại y tế song song, truy hồi **cùng ngôn ngữ**, text-embedding-3-large, R@5: Ả Rập 65.88, Anh 75.72 — [arXiv 2605.30107](https://arxiv.org/abs/2605.30107).
- Truy vấn trộn ngôn ngữ (code-switching) `[B]`: điểm trung bình giảm 11.31 với ColBERTv2, 6.56 với BM25, 4.74 với Qwen3-0.6B, 2.38 với BGE-M3, 2.93 với bge-reranker-v2-m3 — [arXiv 2604.17632](https://arxiv.org/abs/2604.17632).
- LLM kiểm chứng xuyên ngữ `[P]`, 20 ngôn ngữ: chỉ dẫn bằng ngôn ngữ gốc kém chỉ dẫn tiếng Anh trung bình 3.86–4.00 điểm macro-F1 khi zero-shot; chênh lệch mất khi thêm mô tả tác vụ — [arXiv 2509.25138](https://arxiv.org/abs/2509.25138).

### Inferences

- **Dự án đã có sẵn số đo cho đúng câu hỏi này.** `[repo]` Recall@100 trên train, cùng mô hình, claim gốc → bản dịch NLLB. Nguồn là `branches/*.json` trong `outputs/ClimateCheck_02.zip`; chưa có CI, và chưa thấy trong `evidence.md` hay `tables.md`:

  | Mô hình | AR | DE | DE − AR, claim gốc | DE − AR, bản dịch |
  |---|---|---|---|---|
  | multilingual-e5-base | 0.129 → 0.429 | 0.279 → 0.446 | 0.150 | 0.017 |
  | Qwen3-Embedding-0.6B | 0.319 → 0.548 | 0.478 → 0.585 | 0.159 | 0.037 |
  | jina-embeddings-v5-text-small | 0.507 → 0.601 | 0.602 → 0.628 | 0.095 | 0.027 |

- Bảng này cùng chiều với DELTA (dịch giúp Ả Rập nhiều hơn Đức) và ngược với CLIRudit (dịch hơi hại dense đa ngữ). Cặp Anh–Pháp của CLIRudit dễ hơn, nên hai kết quả không loại trừ nhau.
- Với Qwen3-Embedding-0.6B, khoảng cách Đức − Ả Rập trong MKQA (16.8 điểm) gần bằng số của dự án (15.9 điểm). Đây là một lý do để coi con số 1.7 điểm của MILCO là đáng kiểm tra, nhưng chỉ dựa trên một mô hình.
- Với kho chỉ có tiếng Anh, trừ một vector cố định khỏi mọi tài liệu làm điểm của mọi tài liệu đổi cùng một lượng cho mỗi truy vấn (tích vô hướng, chưa chuẩn hóa lại). Thứ hạng gần như không đổi, nên SHIFT và LangSAE không áp dụng được.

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
- "fact check AI" `[A]`, bi-encoder dưới 500 triệu tham số huấn luyện trên T4: phần xuyên ngữ chỉ dùng bản dịch tiếng Anh, S@10 80%, hạng 5 — [arXiv 2508.03475](https://arxiv.org/abs/2508.03475).

**Tìm tài liệu y sinh đa ngữ (chiều ngược: Anh → ngôn ngữ khác)**

- lit-acquisition `[A]`: gộp nhiều nguồn và dịch truy vấn bằng LLM nâng recall tập từ 0.269 lên 0.467 (+0.198, CI [0.123, 0.269], Holm p = 0.0002) — [arXiv 2612.36477](https://arxiv.org/abs/2612.36477).
- Cùng bài: **ranker nào đứng đầu tùy cách tạo nhãn.** Trên bộ nhãn dựa theo tiêu đề, xếp hạng từ vựng hơn bge-reranker-v2-m3 (Recall@20 0.218 so với 0.152); trên bộ trích dẫn ClinVar độc lập, MedCPT lại hơn xếp hạng từ vựng (0.0232 so với 0.0127) — [arXiv 2612.36477](https://arxiv.org/abs/2612.36477).

### Inferences

- Ba bài CheckThat! ủng hộ lựa chọn hiện tại của dự án: nhánh từ vựng chỉ chạy trên bản dịch. Thêm BM25 trên claim Đức hoặc Ả Rập gốc không có cơ sở.
- SPLADE thêm vào hệ đã có BM25 + dense + dịch gần như không đổi tiếng Đức (+0.0015, một lượt chạy), cùng chiều với L21.
- Mức tăng lớn của CE ở xuyên ngữ (+5.32 điểm) ủng hộ L29: phần có ích của bản dịch thứ hai đến từ CE.
- lit-acquisition là trích dẫn tốt cho L32 và V20: nơi khác cũng thấy thứ tự các ranker đảo theo cách tạo nhãn.

### Gaps

- Không bài nào có truy vấn Ả Rập → bài khoa học tiếng Anh.
- Paper 76 không tách riêng tác động của dịch khỏi tác động của reranker; hàng "không dịch" có thể đã qua một reranker tiếng Anh, bài không nói rõ.

## 5. Truy vấn Ả Rập phương ngữ: có benchmark nào đo phần mất so với MSA không?

### Takeaway

Không tìm thấy benchmark nào đo truy vấn Levantine hoặc Gulf tìm tài liệu tiếng Anh hay kho MSA lớn. Bằng chứng gần nhất là vài tập nhỏ hoặc không ghép cặp: khi đổi câu hỏi từ MSA sang Ai Cập, các mô hình embedding hiện đại mất 0.045–0.07 R@1.

### Cited Findings

- Ar_EduText `[P]`, 158 câu hỏi, 19 đoạn MSA, câu hỏi MSA → Ai Cập, R@1: E5-large 0.88 → 0.81, BGE-M3 0.861 → 0.804, E5-small 0.867 → 0.817, OpenAI ada 0.823 → 0.778, AraBERT 0.595 → 0.475. R@5 giữ nguyên 0.994 với E5-large và BGE-M3, giảm 0.025–0.051 với ba mô hình còn lại — [arXiv 2408.07425](https://arxiv.org/abs/2408.07425).
- Swan/ArabicMTEB `[P]`, điểm truy hồi MSA / Ai Cập / Maroc: multilingual-e5-base 74.56 / 56.34 / 53.91; multilingual-e5-large 78.65 / 61.34 / 60.66; OpenAI-3-large 81.49 / 78.45 / 64.90; Swan-Large 82.19 / 83.55 / 65.35. Các tập truy vấn khác nhau, không phải so sánh ghép cặp. Phần truy hồi xuyên ngữ không có phương ngữ nào — [arXiv 2411.01192](https://arxiv.org/abs/2411.01192).
- EDRAC `[A]` có năm phương ngữ, gồm Syria và UAE (499 đoạn, 4.977 cặp hỏi đáp), nhưng đo đọc hiểu, không đo truy hồi — [arXiv 2609.01113](https://arxiv.org/abs/2609.01113).
- WikiDIR, phương ngữ Đức `[P]` (truy vấn tiếng Đức chuẩn, tài liệu phương ngữ), nDCG@10 khi tính cả biến thể phương ngữ: BM25 0.390 → 0.353, ColBERT 0.428 → 0.411 — [arXiv 2412.12806](https://arxiv.org/abs/2412.12806).
- Phương ngữ tiếng Anh (AAL so với WME) `[P]`, 4.999 truy vấn y tế ghép cặp, 112.165 tài liệu: reciprocal rank giảm 0.023 (Qwen3-8B) đến 0.051 (Llama-Nemotron-8B), BM25 giảm 0.024, mọi p < 2e-5 — [arXiv 2609.36534](https://arxiv.org/abs/2609.36534).
- Cùng bài, dùng gpt-5-mini viết lại về dạng chuẩn (647 truy vấn thật): BGE +0.032, Nemotron +0.044, BM25 +0.023, nhưng Qwen3-8B −0.005 và OpenAI 0.000 (CI chứa 0). Không mô hình nào có chênh lệch ban đầu mà khép được hết — [arXiv 2609.36534](https://arxiv.org/abs/2609.36534).

### Inferences

- Chuẩn hóa phương ngữ → MSA trước khi truy hồi chỉ đáng kể với mô hình yếu về phương ngữ (e5) và BM25. Dự án đã có bản dịch LLM đọc thẳng phương ngữ nên bước MSA trung gian có lẽ thừa.
- Bảng recall ở mục 3 là số Levantine → tiếng Anh trên kho 394 nghìn abstract. Tài liệu chưa có số nào như vậy, nên đây là một đóng góp của paper dù T1 không tăng.

### Gaps

- Không có benchmark Levantine hoặc Gulf → Anh, cũng không có cho → MSA với kho lớn.
- Dự án không có bản MSA của các claim, nên không tách được phần mất do phương ngữ khỏi phần mất do tiếng Ả Rập nói chung.

## 6. Một hoặc hai thay đổi nào đem lại tín hiệu mới cho ranker đã thấy 16 nhánh?

### Takeaway

**Tài liệu không chỉ ra thay đổi truy hồi lai nào có khả năng cao vượt ngưỡng đo được của dự án**, và kết quả `mlft_br` càng củng cố điều đó. Loại tín hiệu duy nhất chưa thử là khớp từ vựng đọc thẳng claim gốc (MILCO). Trước khi thử nó, nên chờ `src_no_orig` của notebook 15: phép so này cho biết các điểm đọc claim gốc hiện có còn đóng góp riêng hay không.

### Cited Findings

- Checkpoint `omai-research/milco-650m` có giấy phép Apache-2.0, thẻ mô hình liệt kê `de` và `ar`, cho hai phần điểm: 30.522 chiều từ vựng tiếng Anh (pivot) và phần còn lại giữ token gốc (source). Nạp mô hình cần `trust_remote_code=True` — [Hugging Face](https://huggingface.co/omai-research/milco-650m).
- Phần giữ token gốc (LexEcho) thêm 4.17% nDCG@10 trên MIRACL đơn ngữ (69.4 → 72.3). Chỉ dùng phần source thì còn 5.61, so với 70.02 khi chỉ dùng phần tiếng Anh (bảng quét trọng số); ClimateFEVER của MILCO 30.8 so với SPLADE-v3 23.3 nhưng thua Qwen3-0.6B 42.1; SciFact 70.1 so với 71.0 và 69.7 — [MILCO](https://arxiv.org/abs/2510.00671).
- mLateOn `[P]`, late interaction đa ngữ 307M, Apache-2.0, có `de` và `ar`; MIRACL nDCG@10 Ả Rập / Đức 78.4 / 64.0 so với Qwen3-0.6B 70.2 / 54.4. Mô hình có học cặp xuyên ngữ, nhưng **bài không báo cáo kết quả xuyên ngữ nào** — [arXiv 2607.27178](https://arxiv.org/abs/2607.27178), [Hugging Face](https://huggingface.co/lightonai/mLateOn).
- MATE (SIGIR-AP 2026) `[P]`: mở rộng truy vấn trên QT + BM25, LLM chấm lại thứ hạng trước khi nhận từng đoạn mở rộng. NeuCLIR 2023–2024, 373 cặp topic–ngôn ngữ, nDCG@20: chỉ dịch 0.282, ADORE 0.385, MATE 0.422 (Qwen3.5-9B) — [Sadeghi & Lin 2026, DOI 10.1145/3848000.3850209](https://cs.uwaterloo.ca/~jimmylin/publications/Sadeghi_Lin_SIGIR-AP2026a.pdf).
- Cùng bài, NeuCLIR 2022: bỏ bước kiểm chứng 0.335, giữ ngẫu nhiên 0.374, MATE 0.399. MATE hơn bản giữ ngẫu nhiên khoảng 0.025, p = 0.11 với Qwen3.5-9B và p = 0.016 với GPT-5.4-mini. Bài ghi rõ **chưa đánh giá với dense, hybrid hay reranker** — [Sadeghi & Lin 2026](https://cs.uwaterloo.ca/~jimmylin/publications/Sadeghi_Lin_SIGIR-AP2026a.pdf).
- Hubness `[P]`: CSLS thu 63.5% khoảng cách đối xứng, Recall@1 của Qwen3-8B 0.146 → 0.188 trên 6.518 thành ngữ — [arXiv 2605.26575](https://arxiv.org/abs/2605.26575).

### Inferences

#### Điểm xuất phát `[repo]`

- Ranker của `mlft_full` có 161 cột. Chỉ **20 cột đọc claim gốc**: e5 (2), jina (3), Qwen3-Embedding (3), BGE gốc (4), BGE tinh chỉnh (4), Qwen3-Reranker-4B (4). Không cột nào trong số đó là từ vựng, LSR hay late interaction.
- Để phát hiện được với xác suất khoảng 80%, Δ T1 trung bình hai ngôn ngữ (TB) cần khoảng 0.008–0.011.
- Trên pool A, jina đọc claim gốc từng là tín hiệu truy hồi còn dư rõ nhất: xác suất cặp S/R thắng abstract chưa nhãn cùng hạng là 0.548, CI 90% [0.520, 0.577] ở hạng 11–30, và 0.554 [0.508, 0.602] ở hạng 31–100 (jina trên bản dịch: 0.540 và 0.526). Nhưng ranker ở pool A **chưa có cột jina**. Từ L19 các cột này đã vào ranker, nên phần dư đó có lẽ đã được dùng.

#### Đã được phủ: khung nhìn gốc trong LTR là `src_no_orig` (V25)

Bản nháp trước đề xuất `ab_orig`, bỏ 20 cột đọc claim gốc khỏi `mlft_full`. Notebook 15 đã đăng ký đúng phép này (`src_no_orig`, 148 → 128 cột) và làm kỹ hơn: tính lại các cột gộp, làm trống `qwen4_mt2` ở claim DE vì cột đó chép điểm của claim gốc. **Rút đề xuất `ab_orig`.** `fac_*` (notebook 16) bật tắt bốn họ reranker, không chạm tới câu hỏi gốc / dịch.

Dự đoán từ tài liệu, ghi khi chưa xem số nào của V25. Dấu theo V25: dương nghĩa là nguồn bị bỏ có ích. Đây là suy luận của người ghi, không thay quy tắc đọc đã đăng ký.

| Phép so | Dự đoán | Căn cứ |
|---|---|---|
| `src_no_dense` | Quanh 0 | ABAI: bi-encoder 0.001; L21: họ dense (jina, Qwen3-Embedding) không phát hiện được đóng góp riêng |
| `src_no_lex` | Dương nhỏ, có thể chưa kết luận được | FERN: họ từ vựng +0.3 [−0.4, +1.0]; L21: bỏ họ sparse làm T1 giảm 0.0040, CI chứa 0 |
| `src_no_orig` | Từ 0 đến +0.005 | L27: thêm Nemotron đọc claim gốc cho −0.0001; không có bài nào đo trực tiếp |
| `src_no_trans` | Dương lớn | Bỏ theo toàn bộ MiniLM và NLI; L29 |
| `src_no_ret` | Dương, có thể đo được | FERN: cả nhóm truy hồi +2.0 [1.0, 2.9]; L19: +0.0098 |
| `nce_*` trừ `src_*` | Dương: mỗi nguồn góp ít hơn khi đã có CE | Bảng ở mục 2 |

#### Thí nghiệm A — `view_gap`: đo lệch giữa hai khung nhìn (cho paper, không cần GPU)

| Mục | Nội dung |
|---|---|
| Thay đổi | Không đổi hệ thống. Với e5, jina, Qwen3-Embedding: thêm CI cho bảng recall ở mục 3, đo overlap@10 và @100 giữa thứ hạng của claim gốc và bản dịch, và recall riêng của từng bên cùng hợp của hai bên |
| Dùng lại | `branches/{e5,jina,qwen}_{orig,en}.parquet` trong `outputs/ClimateCheck_02.zip` (600 ứng viên mỗi claim); nhóm phần tư theo độ lệch bản dịch của `scripts/paper/translation_gap.py`; T1 từng claim trong manifest v5.12.0 |
| Kỳ vọng | Overlap ở AR thấp hơn DE, và thấp nhất ở phần tư lệch nhất. Không kỳ vọng tăng T1: `[repo]` bảy feature dự báo độ khó truy vấn và mức đồng thuận giữa các scorer từng cho −0.0052, CI 90% [−0.010, −0.000] (vòng 2026-12-16, ranker 59 feature) |
| Chi phí | Vài phút CPU trên máy (ước lượng) |
| Bị bác bỏ khi | Hiệu AR − DE của overlap có CI chứa 0, hoặc overlap không đổi theo phần tư. Khi đó ý "mô hình đa ngữ có thể góp phần" trong L25 không được ủng hộ |
| Không trùng V25 | V25 đo T1 sau ranker; A đo recall và overlap ở tầng truy hồi, nên giúp giải thích `src_no_orig` và `src_no_trans` |
| Soi vào | L10, L25; V3 và V14 (chọn claim cần người đọc); V25 |

#### Thí nghiệm B — tách `src_no_orig` thành phần truy hồi và phần CE (mô tả, có điều kiện)

| Mục | Nội dung |
|---|---|
| Phần V25 chưa phủ | `src_no_orig` bỏ cả hai phần cùng lúc; `nce_no_orig` chỉ đo phần truy hồi khi **không** có CE. Chưa có cấu hình nào đo phần truy hồi trên claim gốc khi **đã** có CE |
| Thay đổi | Hai cấu hình, mốc `src_all`: bỏ 8 cột truy hồi đọc claim gốc (e5 2, jina 3, Qwen3-Embedding 3); bỏ 12 cột CE đọc claim gốc (BGE 4, BGE tinh chỉnh 4, Qwen3-Reranker-4B 4) |
| Dùng lại | Bảng feature và mã của notebook 15. `SOURCE_DROPS` đang bỏ cột thuộc **bất kỳ** nguồn nào được nêu, nên phải thêm cách bỏ theo **giao** của hai nguồn |
| Điều kiện chạy | Chỉ khi `src_no_orig` có CI trên 0. Đăng ký trước riêng, loại mô tả |
| Kỳ vọng | Mỗi phần từ 0 đến +0.004; nhiều khả năng không tách được |
| Chi phí | Khoảng 30–40 phút CPU, chưa tính nạp dữ liệu. Đo được ở notebook 08 và 12: 12–19 phút mỗi cấu hình |
| Bị bác bỏ khi | Bỏ 8 cột truy hồi có CI 95% chứa 0. Khi đó dừng luôn thí nghiệm C |
| Soi vào | L19, L21, L29; V25 |

#### Thí nghiệm C — `native_lex`: MILCO trên claim gốc (có điều kiện)

| Mục | Nội dung |
|---|---|
| Thay đổi | Thêm vào `mlft_full` điểm MILCO của claim gốc × abstract, tách phần pivot và phần source, mỗi phần ba cột (hạng, điểm, khoảng cách tới điểm đầu). Đối chứng: cùng mô hình trên bản dịch NLLB, để tách "bỏ qua MT" khỏi "mô hình mới". Không thêm ứng viên |
| Dùng lại | Pool `E4` (764.800 cặp, 126.825 abstract khác nhau), fold, bảng feature, cache điểm |
| Vì sao có thể giúp | Đứng đầu ở Ả Rập → Anh trên MKQA và có khoảng cách Đức − Ả Rập nhỏ nhất; giữ được tên riêng và số; chưa có cột nào cùng loại |
| Vì sao có thể không | Phần source đứng một mình gần như không xếp hạng được (5.61); với claim Ả Rập và abstract tiếng Anh, nó có lẽ chỉ khớp số và tên viết chữ Latin (suy luận). NeuCLIRTech cho MILCO thấp hơn BM25; ablation h2oloo còn lại gần 0; `mlft_br` +0.0006; `nemo` −0.0001; `docmt` −0.0013; L29 cho thấy chỉ cột MiniLM tạo ra mức tăng của bản dịch thứ hai |
| Cổng 1 (máy cá nhân) | Đo tín hiệu dư ở hạng 11–30 theo cách của `outputs/ceiling/agentC/c6_residual.py`, nhưng so với hạng OOF của `mlft_full` trên `E4`. Không dùng pool A: ranker ở đó chưa có cột của 12 nhánh, nên một tín hiệu trùng jina cũng trông như còn dư. Notebook 08 và 15 chỉ xuất top 10, nên phải học lại `mlft_full` từ bảng feature (17–19 phút CPU trên Kaggle) |
| Ngưỡng cổng 1 | Xác suất thắng ≥ 0.60 và cận dưới CI 90% > 0.55, cùng quy tắc với cổng `llm_rel`. `[repo]` Theo mô phỏng ngày 2026-12-22, 0.60 ứng với khoảng +0.008 T1. MiniLM chấm từng câu chỉ đạt 0.55–0.58 và cho Δ T1 −0.0014, CI 90% [−0.0052, +0.0025]. Khả năng đạt thấp |
| Giới hạn cổng 1 | So S/R với abstract **chưa nhãn**, nên tín hiệu giống MiniLM được lợi (L32) |
| Cổng 2 | Thí nghiệm B: phần truy hồi trên claim gốc có CI trên 0. Nếu không, dừng |
| Kỳ vọng | Δ TB từ 0 đến +0.004, dưới ngưỡng phát hiện. Nhiều khả năng kết thúc bằng "không phát hiện được" |
| Chi phí (chưa đo) | Cổng 1 khoảng 1 giờ: jina-v5-small từng mã hóa 394.269 abstract trong 169 phút trên máy này. Phiên `E4` khoảng 3–4 giờ T4 x2; có thể ngắn hơn nếu chỉ tính điểm trên GPU rồi học ranker bằng CPU như notebook 15 |
| Bị bác bỏ khi | Cổng 1 không đạt; hoặc Δ T1 TB có CI 95% chứa 0; hoặc bản claim gốc không hơn bản đối chứng trên bản dịch |
| An toàn | Mã tùy biến và trọng số dạng `.bin`: ghim revision, đọc mã trước khi chạy |
| Soi vào | L19, L21, L25, L29, V17, V25 |

#### Thứ tự đề nghị

1. A cùng bảng "phần còn lại sau rerank" ở mục 2: không cần GPU, dùng cho paper hạn 2027-01-11.
2. Chờ V25. Chỉ chạy B nếu `src_no_orig` có CI trên 0.
3. C chỉ khi cả hai cổng đạt. Nếu không, ghi trong paper là hướng chưa thử.

#### Không đề xuất

- **Dùng điểm LLM của top 30 để mở rộng truy vấn (kiểu MATE).** Bài gốc chỉ đo trên QT + BM25. `[repo]` Cổng `llm_rel` không đạt nên không có điểm cho cả top 30; PRF và rerank hai lượt trước đây cho gần 0.
- **Bản dịch thứ ba hoặc thêm nhánh trên bản dịch khác.** `[repo]` −0.0010 (`add3`) và +0.0006 (`mlft_br`).
- **BM25 trên claim chưa dịch.** Làm hỏng tiếng Đức ở hai bài CheckThat!; sparse chưa dịch chỉ đạt R@5 0.032 ở bài luật lao động.
- **Công thức gộp hoặc trọng số mới, nội suy embedding, feature đo bất đồng giữa các nhánh.** Xem bảng ở mục 2; `[repo]` feature đồng thuận giữa các scorer từng cho −0.0052. Lý do cuối cũng đáng cân nhắc cho đề xuất "độ bất đồng giữa hai bản dịch" ở ghi chú 02.
- **Thêm dense nhỏ hoặc static embedding.** Nhận trọng số 0 ở bài tiếng Hà Lan; họ dense trùng tín hiệu ở L21.
- **Xếp lại sâu hơn 200.** Naver thấy 500–1000 ứng viên kém hơn 100–200; KhyontekAI thấy 20–100 như nhau.
- **SHIFT, LangSAE, CSLS.** Hai cách đầu không đổi thứ hạng khi kho chỉ có tiếng Anh; `[repo]` tín hiệu hubness ở 0.496–0.511.
- **LoRA phía truy vấn.** Cần khoảng 113 nghìn dòng huấn luyện.
- **Dịch abstract sang ngôn ngữ claim.** `[repo]` −0.0013 (`docmt`).

### Gaps

#### Chưa kiểm chứng được

- MILCO và mLateOn chưa có số nào cho claim Ả Rập hoặc Đức → abstract khoa học tiếng Anh, và không rõ chúng xử lý tiếng Levantine ra sao.
- Tốc độ của MILCO trên T4 và trên máy cá nhân chưa đo; mọi chi phí của thí nghiệm C là ước lượng.
- Kỳ vọng Δ ở ba thí nghiệm và dự đoán cho V25 là suy luận của người ghi, không phải số từ tài liệu.
- Không gặp đoạn văn bản nào trong trang web hoặc PDF tìm cách ra lệnh cho người đọc.

#### Mức đọc

| Mức | Nguồn (arXiv, trừ khi ghi khác) |
|---|---|
| `[Đ]` gần toàn văn | 2511.14758, 2602.20986, 2504.16264 |
| `[P]` kết quả và bảng | 2509.14355, 2304.12367, 2212.10528, 2602.10024, 2510.00671, 2606.13537, 2601.02956, 2604.20199, 2607.27178, 2610.02875, 2605.26575, 2509.25138, 2505.22118, 2512.20950, 2508.09517, 2610.15837, 2408.07425, 2411.01192, 2412.12806, 2609.36534, 2610.32608, 2608.02112, 2606.15345, 2605.30107, 2611.14477, 2609.26237; DOI 10.1145/3848000.3850209; DOI 10.3390/app16104813; CEUR Vol-4283 paper 76, 83, 91, 394; notebook HLTCOE TREC 2024 |
| `[B]` abstract và bảng | 2602.05334, 2609.27376, 2605.07249, 2606.18801, 2601.04768, 2509.06195, 2604.05821, 2604.05684, 2609.23231, 2604.17632 |
| `[A]` chỉ abstract | 2508.03475, 2609.01113, 2510.23070, 2612.36477 |

- Đã mở nhưng không dùng, vì không đo xuyên ngữ, không tách phần sau reranker, hoặc quá nhỏ: 2604.01733, 2605.12028, 2603.16877, 2601.15518, 2611.09200, 2609.12913, 2510.19758, 2604.21511, 2605.24556, 2610.34362, 2611.26514, 2612.16540, 2607.22841, 2610.29523, 2603.13277, 2408.16672, 2606.13905. Bài 2404.18797 (PSQ) đã có ở ghi chú 02.

#### Chỉ thấy trong kết quả tìm kiếm hoặc danh mục trích dẫn, chưa mở

- arXiv 2510.00908 (khảo sát CLIR, thấy trong trích dẫn của hai bài đã đọc). Không dùng số nào từ nguồn này.
- arXiv 2609.22796 (AlexandriaX 2026) cũng chưa mở ở lượt này; ghi chú 02 có nhắc tới.
