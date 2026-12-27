# Thành phần nào còn giá trị sau reranker mạnh hoặc learned fusion, và cách thiết kế ablation khi có ít truy vấn

Ngày ghi: 2026-12-27. Trạng thái: hoàn tất. Đã đối chiếu `PROGRESS.md` và `evidence.md` sau khi có kết quả notebook 08F–12 và sau khi đăng ký V23 (`ab_*`), V24 (`full_seed`), V25 (`src_*`).

Quy ước mức đọc, ghi ngay sau mỗi nguồn: **[F]** đọc phần lớn hoặc toàn văn · **[P]** đọc các phần nêu rõ (bảng kết quả, ablation, phương pháp) · **[A]** chỉ đọc abstract hoặc trang mô tả · **[S]** chỉ thấy trong đoạn trích của máy tìm kiếm, không dùng làm căn cứ. "Không kiểm định" nghĩa là bài không báo cáo kiểm định hay khoảng tin cậy cho so sánh đó. Phần Cited Findings chỉ ghi điều bài báo nói; mọi suy luận về dự án nằm ở Inferences.

## Câu hỏi 1: Sau một reranker đã tinh chỉnh hoặc learned fusion, thành phần nào còn giúp?

### Takeaway

Cross-encoder giúp rõ khi tầng đầu yếu, nhưng trên bộ truy hồi đã tinh chỉnh thì mức tăng thường không có ý nghĩa hoặc âm; khi đã có reranker mạnh, các bổ sung phía chỉ mục và phía pool gần như bằng 0, trong đó một nghiên cứu còn chứng minh được sự **tương đương** chứ không chỉ "không khác biệt". Phần lớn system paper 2025–2026 không báo cáo khoảng tin cậy, nên bằng chứng dương trong đó chỉ đáng tin ở mức gợi ý.

### Cited Findings

**Bảng 1a. Thêm reranker hoặc fusion vào hệ truy hồi (claim hoặc bài đăng → bài báo khoa học, CheckThat! 2026 Task 1, MRR@5, một bài đúng mỗi truy vấn, kho 10 nghìn bài).**

| Thành phần thêm vào | Nền | Thay đổi | Ý nghĩa thống kê | Số truy vấn | Nguồn |
|---|---|---|---|---|---|
| bge-reranker-v2-m3 zero-shot | bge-m3 đã tinh chỉnh | **−.021 EN / −.062 DE / −.028 FR** | Wilcoxon + Holm (91 cặp): p 7e-5 / 1.5e-5 / .065 | 6.076 / 876 / 1.220 (test) | [SEUPD Cobalt](https://ceur-ws.org/Vol-4283/paper58.pdf) [F] |
| Cùng cross-encoder, đã tinh chỉnh | bge-m3 đã tinh chỉnh | **−.040 / −.076 / −.059** | p 6.4e-14 / 1.6e-7 / 1.9e-6 | như trên | như trên |
| CE tinh chỉnh + RRF với BM25 | bge-m3 tinh chỉnh + doc2query | **−.020 / −.222 / −.179** | p 3e-5 / 2e-41 / 4.6e-42 | như trên | như trên |
| TinyBERT cross-encoder | BM25 trên bản dịch (nền yếu) | +.036 / +.056 / +.040 | có ý nghĩa | như trên | như trên |
| doc2query (3 truy vấn sinh mỗi abstract, mT5) | bge-m3 đã tinh chỉnh | −.000 / +.001 / +.005 | p 1.00 / 1.00 / .29 | như trên | như trên |
| bge-reranker-v2-m3 | Stella-1.5B (dense mạnh) | +.014 (.5769 → .5911) | "never statistically significant" (ANOVA + Tukey) | tập dev | [FELLA](https://ceur-ws.org/Vol-4283/paper61.pdf) [P] |
| bge-reranker-base | BM25 + dịch (nền yếu) | +.043 (.4539 → .4964) | — | tập dev | như trên |
| RRF nhiều nguồn | Stella-1.5B | −.011 (.5663) | — | tập dev | như trên |
| HyDE (Qwen2.5-3B) | Stella-1.5B | −.019 (.5578) | — | tập dev | như trên |
| BGE cross-encoder, top 10 | mE5-large đã tinh chỉnh | +.032 DE / +.031 FR / +.053 EN | không kiểm định | tập dev | [Awakened X-IBIS](https://ceur-ws.org/Vol-4283/paper62.pdf) [P] |
| Nội suy 0,15 điểm dense vào điểm CE | mE5 tinh chỉnh + BGE CE | +.010 / +.004 / +.001 | không kiểm định | tập dev | như trên |
| Bộ dò metadata và chuỗi | Qwen3-Embedding-0.6B **chưa** tinh chỉnh | +.018 (.5846 → .6025) | không có CI | tập dev | [Varytrieval](https://ceur-ws.org/Vol-4283/paper66.pdf) [P] |
| Cùng bộ dò | Qwen3-Embedding-0.6B **đã** tinh chỉnh | +.009 (.6798 → .6887) | không có CI | tập dev | như trên |
| bge-reranker-v2-gemma zero-shot | hệ đã tinh chỉnh ở trên | EN .6887 → .6778/.6755 (giảm); DE .5592 → .5693; FR .6750 → .7110 | không có CI | tập dev | như trên |
| CE zero-shot (mMiniLM) @50 | E5 tinh chỉnh + BM25 | .6184/.5974/.4658 → .3853/.4124/.3112 (EN/FR/DE) | "no confidence intervals or significance tests" | tập dev | [AKSH](https://ceur-ws.org/Vol-4283/paper83.pdf) [P] |
| Thêm BGE-M3 zero-shot bằng RRF | E5 tinh chỉnh + BM25 | .5760/.5780/.4330 (giảm) | như trên | tập dev | như trên |
| CE zero-shot | dense đã tinh chỉnh | +.011 (.5842 → .5948) | không kiểm định | dev EN | [KhyontekAI, arXiv 2610.15837](https://arxiv.org/abs/2610.15837) [P] |
| **CE đã tinh chỉnh** (phản ví dụ) | dense đã tinh chỉnh | **+.038** (.5842 → .6222) | không kiểm định | dev EN | như trên |
| **Không trích dòng này:** khi đọc lại PDF, hai mục đầu là biến thể *có dùng* thành phần đó, không phải phép bỏ. Bỏ BGE reranker / bỏ field-aware / đổi sang SPLADE / đổi sang NLLB | hệ đầy đủ .4928 | .4760 / .4906 / .4839 / .4834 | không kiểm định | dev, trung bình ngôn ngữ | [Infraglyph](https://ceur-ws.org/Vol-4283/paper76.pdf) [P] |
| RRF toàn cục / fusion theo ngôn ngữ / + BGE rerank top 60 | E5 .4389 | .2869 / .4488 / .4832 | không kiểm định | tập dev | [SINAI-UGPLN](https://ceur-ws.org/Vol-4283/paper88.pdf) [P] |
| Truy vấn do LLM sinh | hệ .4840 (dev EN) | .3727 (giảm) | trên test giảm có ý nghĩa (ANOVA/Tukey) | — | [SAGASU](https://ceur-ws.org/Vol-4283/paper60.pdf) [P] |

**Bảng 1b. Sau khi reranker mạnh đã có mặt.**

| Thành phần | Nền | Thay đổi | Ý nghĩa thống kê | Số truy vấn | Nguồn |
|---|---|---|---|---|---|
| Bỏ reranker (jina-reranker-v3) | pipeline đầy đủ, nDCG@10 .644 | → .034 | p < .001 | 363 | ["Beyond the Reranker", arXiv 2606.28367](https://arxiv.org/abs/2606.28367) [F] |
| Bỏ HyDE | như trên | → .542 | p < .001 | 363 | như trên |
| Bỏ RAPTOR | như trên | → .650 | p .004 trên test nhưng **đổi dấu trên dev** → "not reliable" | 363 | như trên |
| Bỏ mở rộng qua đồ thị | như trên | → .641 | p .214 | 363 | như trên |
| Bỏ tầng liên tài liệu | như trên | → .644 | p .213 | 363 | như trên |
| Bỏ CRAG | như trên | → .644 | p .478 | 363 | như trên |
| Bỏ đường RRF kép | như trên | → .644 | p 1.00 | 363 | như trên |
| Làm giàu tài liệu bằng LLM (tiêu đề, tóm tắt, từ khoá, **câu hỏi**) | BM25 | +8,7 điểm | — | 951 (Qasper) / 235 (FreshStack) | ["Upgrade the Retriever First", arXiv 2603.23533](https://arxiv.org/abs/2603.23533) [P] |
| Cùng thành phần | hybrid | +5,5 [CI 90% 3,3; 7,7] và +2,7 (Holm p .057, không xác nhận) | — | như trên | như trên |
| Cùng thành phần | hybrid + Qwen3-Reranker-0.6B | **+0,4 [−1,7; +2,5] và +0,8 [−1,4; +3,0]** | **tương đương** theo TOST, biên ±5/±4 điểm | như trên | như trên |
| Tinh chỉnh ms-marco-MiniLM-L-6-v2 | chính nó zero-shot, FiQA .347 | tối đa .351 (các seed .363/.340) | CI bootstrap ghép cặp [−.008; +.016]; 170 truy vấn tăng, 163 giảm | 648 | ["Are LLM Rankers Worth It?", arXiv 2612.23681](https://arxiv.org/abs/2612.23681) [P] |
| GPT-5 rerank | Cohere rerank .626 | .624 | không khác | 648 | như trên |
| Đổi nguồn ứng viên (dense, sparse, RRF…) | bge-reranker-v2-m3 trên top 30 | các nguồn chênh nhau ≤ .011 nDCG@10, trừ khi sparse mạnh hơn rõ | — | 7 tập BEIR | ["The Fusion Tax", arXiv 2610.30612](https://arxiv.org/abs/2610.30612) [P] |
| RRF của BM25 và dense | dense một mình | fusion xếp tài liệu đúng **thấp hơn** nhánh tốt hơn ở 13–48% truy vấn | — | 7 tập BEIR | như trên |
| Cộng điểm bộ truy hồi vào cross-encoder đầy đủ | cross-encoder một mình | không tập con nào đạt tối ưu khi bỏ điểm truy hồi; trọng số tối ưu trung vị 0,80 cho CE; xếp chỉ bằng CE mất trung bình 1,5 điểm NDCG@5, nhiều nhất 4,3 | không thấy kiểm định cho bảng này | 24 tập con, tài liệu dạng ảnh | [RidgeRank, arXiv 2609.34192](https://arxiv.org/abs/2609.34192) [P, phụ lục B] |
| Lớp phủ trích dẫn (số trích dẫn vào, tốc độ) | BM25 toàn văn + lớp phủ thời gian | nDCG@10 chính thức **giống hệt** (.285/.267/.180); trên dev của một hệ khác giảm .2680 → .2543 | không kiểm định; tác giả ghi chưa có ablation sạch cho riêng trích dẫn | LongEval-Sci 2026, 3 snapshot | [Vol-4283 paper384](https://ceur-ws.org/Vol-4283/paper384.pdf) [P] |
| Phản hồi từ bộ kiểm chứng làm tín hiệu huấn luyện reranker (**bằng chứng dương**) | monoT5-3B, cùng cách học nhưng tắt tín hiệu kiểm chứng | SciFact R@1 57,89 → 62,20; R@3 73,21 → 75,60; R@5 78,95 → 82,30; R@10 85,65 → 87,08 | không kiểm định | SciFact; cũng tăng trên SciFact-Open, Check-COVID so với monoT5-3B ở phần lớn mức cắt | [+VeriRel, arXiv 2508.11122](https://arxiv.org/abs/2508.11122) [P] |

**Bảng 1c. Truy hồi bằng chứng y sinh.**

| Thành phần | Nền | Thay đổi | Ý nghĩa thống kê | Số truy vấn | Nguồn |
|---|---|---|---|---|---|
| bge-reranker-v2-m3 | RRF lai .696 MRR | .649 (giảm) | "absence of strict control tests" | batch 1–4 của 13B | [BIT.UA, arXiv 2609.04999](https://arxiv.org/abs/2609.04999) [P] |
| Cùng reranker | tổng có trọng số .622 | **.738** (tăng) | như trên | như trên | như trên |
| Negative khó dần (ShifterSampler, cửa sổ co lại) thay negative ngẫu nhiên (BasicSampler), pairwise loss | tinh chỉnh MiniLM-L6 với negative ngẫu nhiên, .5928 MAP@10 | +.0445 (.6373), lớn nhất trong 4 mô hình; bge-v2-m3 +.0335; bge-base .6312 → .6686; PubMedBERT .6239 → .6291 | không kiểm định | như trên | như trên |
| Lọc tài liệu bằng LLM | hệ UniTor đầy đủ | MAP 27,12/29,86/20,00/6,95 so với **bỏ lọc** 27,84/30,65/20,29/7,24: bộ lọc làm giảm ở cả 4 batch | không kiểm định | 4 batch | [UniTor, BioASQ 2025](https://ceur-ws.org/Vol-4038/paper_10.pdf) [P] |
| Pseudo-relevance feedback | như trên | bỏ PRF: 30,04/29,21/20,11/6,26, **dấu đảo giữa các batch** | không kiểm định | 4 batch | như trên |
| Tinh chỉnh reranker | cùng hệ, không tinh chỉnh MAP .1781 | .1791 | trong khoảng .001 | — | [BioASQ, Vol-4283 paper6](https://ceur-ws.org/Vol-4283/paper6.pdf) [P, đọc lướt] |
| Thay bài đăng bằng bản viết lại của LLM | CheckThat! 2025 | giảm ≥ .06; nối thêm: +.03 ở truy hồi, còn khoảng +.01 sau rerank | không kiểm định | — | [DS@GT CheckThat! 2025](https://ceur-ws.org/Vol-4038/paper_93.pdf) [P] |
| Dense thay BM25 | CheckThat! 2025 | +.02 đến +.035 trước rerank, dưới .01 sau rerank | không kiểm định | dev | [ATOM](https://ceur-ws.org/Vol-4038/paper_98.pdf) [P] |

Các điểm bổ sung:

- Trong SEUPD, RRF với BM25 phá hỏng DE và FR (−.222 và −.179) trong khi EN chỉ −.020, tức tương tác mạnh giữa thành phần và ngôn ngữ — [SEUPD Cobalt](https://ceur-ws.org/Vol-4283/paper58.pdf) [F].
- "Beyond the Reranker" chỉ gọi một kết quả là "reliable" khi vừa có ý nghĩa sau hiệu chỉnh Holm vừa cùng dấu trên dev và test; HyDE có ý nghĩa trên MuSiQue và HetDocQA nhưng **không** có ý nghĩa trên QASPER (văn bản khoa học); không router nào khả thi thắng cấu hình cố định tốt nhất — [arXiv 2606.28367](https://arxiv.org/abs/2606.28367) [F].
- Trong 2612.23681, 98,7% top 100 của BM25 và 90,7% top 10 của reranker đã tinh chỉnh không có nhãn; tinh chỉnh với 200–500 truy vấn huấn luyện làm giảm điểm (.335/.327 so với .347); kết luận của tác giả: "no configuration reliably beats the pretrained model" — [arXiv 2612.23681](https://arxiv.org/abs/2612.23681) [P].
- Rerank bằng tín hiệu embedding cùng nguồn gốc với bộ truy hồi có tác dụng hạn chế; cần tín hiệu khác loại — [arXiv 2606.28337](https://arxiv.org/abs/2606.28337) [P], 500 câu hỏi.
- SciFact với 100 truy vấn: SciNCL .503, thêm RRF với BM25 .475 (−.028), thêm MS MARCO MiniLM CE .523 (+.048 so với RRF); RM3 và MaxP làm giảm; các hàng fusion và CE không có kiểm định, và Δ báo cáo có chỗ không khớp nội bộ — [Appl. Sci. 16(10):4813](https://www.mdpi.com/2076-3417/16/10/4813) [P].

### Inferences

- (Suy luận) Điều dự án thấy, tức reranker mạnh hơn chỉ giữ lại 10–16% mức tăng độc lập khi vào tổ hợp, khớp với hình ảnh chung: tác dụng biên co lại khi nền mạnh lên. Hai cặp số cùng bài cho thấy độ co: bộ dò metadata còn một nửa (+.018 → +.009), làm giàu tài liệu còn dưới một phần mười (+8,7 → +0,4 đến +0,8).
- (Suy luận) Không nguồn nào ở đây cho thấy một thành phần **phía pool hoặc phía tài liệu** còn thắng rõ sau reranker mạnh. Điều đó ủng hộ việc dừng các thí nghiệm mở rộng pool.
- (Suy luận) Phản ví dụ đáng giữ là KhyontekAI: tinh chỉnh cross-encoder vẫn thêm +.038 trên nền dense đã tinh chỉnh. Kết hợp với `mlft` của dự án, "tinh chỉnh đúng miền cho mô hình nhỏ" là dạng thay đổi duy nhất lặp lại được ở nhiều nơi, nhưng cũng có bằng chứng ngược (2612.23681, SEUPD).

### Gaps

- Không tìm thấy bài 2025–2026 nào báo cáo ablation của một LambdaRank trên nhiều nhóm đặc trưng cho nhiệm vụ claim → bài báo khoa học, có khoảng tin cậy.
- Nhiều ô "không kiểm định" ở trên là số trên tập dev đã dùng để chọn cấu hình; không nên trích như bằng chứng xác nhận.

## Câu hỏi 2: Loại tín hiệu mới nào (không phải mô hình lớn hơn) tăng được điểm trên tổ hợp mạnh?

### Takeaway

Không loại tín hiệu mới nào có bằng chứng vững, kèm kiểm định, rằng nó còn tăng điểm trên một tổ hợp mạnh. Cách lấy negative cho cross-encoder nhỏ là nơi tác dụng lớn nhất nhưng **trái chiều**: negative khó giúp khi nhãn đầy đủ hoặc loss pairwise, và làm sập kết quả với InfoNCE khi cửa sổ quá sát đầu danh sách; tín hiệu sinh phía tài liệu có bằng chứng âm khá mạnh khi đã có reranker.

### Cited Findings

**Phía tài liệu: claim, câu hỏi sinh sẵn, doc2query.** Bằng chứng nghiêng về âm.
- doc2query trên bi-encoder đã tinh chỉnh: −.000/+.001/+.005, Holm p 1.00/1.00/.29 với 6.076/876/1.220 truy vấn — [SEUPD Cobalt](https://ceur-ws.org/Vol-4283/paper58.pdf) [F].
- Làm giàu bằng LLM gồm cả câu hỏi giả định: tương đương 0 dưới hybrid + reranker, và không bổ sung nào thắng đối chứng không dùng LLM — [arXiv 2603.23533](https://arxiv.org/abs/2603.23533) [P].
- Bài đăng do GPT-4o-mini sinh cho mỗi bài báo, đưa vào chỉ mục dense: có trong hệ hạng 10/37 nhưng **không có ablation riêng** — [Awakened X-IBIS](https://ceur-ws.org/Vol-4283/paper62.pdf) [P].
- Phản ví dụ: CoRank dùng danh mục, đề mục và từ khoá do LLM rút từ bài báo để rerank thô trước khi đọc toàn văn, trên 5 tập khoa học: nDCG@10 trung bình 47,2 → 54,9 khi không dùng cửa sổ trượt, 54,1 → 56,2 khi có. Đây là LLM rerank listwise trên tầng đầu yếu (Contriever), và tác giả cho rằng lợi ích đến một phần từ việc xét được nhiều ứng viên hơn; không thấy kiểm định — [arXiv 2505.13757](https://arxiv.org/abs/2505.13757) [P].
- Làm giàu vector bài báo bằng ngữ cảnh các bài trích dẫn nó: Recall@10 tốt nhất có thể khi không làm giàu → khi có: ACL-200 38,6 → 53,7; FTPR 43,6 → 57,2; Refseer 29,0 → 32,1; arXiv 28,9 → 33,4; ArSyTa 26,2 → 26,3. Đây là gợi ý trích dẫn, đo ở tầng đầu, cần văn bản của bài trích dẫn — [arXiv 2603.17361](https://arxiv.org/abs/2603.17361) [P].

**Cặp huấn luyện tổng hợp cho mô hình nhỏ.** Lẫn lộn.
- InPars-Light với MiniLM-L6-30M xuất phát từ MS MARCO rồi tinh chỉnh trên truy vấn sinh có lọc nhất quán: tỉ số trung bình so với BM25 1,21 → 1,24, thắng 5/7 → 7/7 tập; nhưng từng tập trái dấu: MS MARCO .3080 → .2944 và NQ .4646 → .4320 (giảm có ý nghĩa), Robust04 .3923 → .4730 và TREC-COVID .7476 → .7898 (tăng có ý nghĩa); với DeBERTa trung bình 1,42 → 1,36 (giảm). 3 seed — [arXiv 2301.02998](https://arxiv.org/abs/2301.02998) [P].
- InPars+: reranker MiniLM huấn luyện trên dữ liệu sinh đạt SciFact khoảng .70–.745, TREC-COVID khoảng .73–.775; bước lọc giúp tập này và hại tập kia; bộ sinh lớn hơn không tốt hơn; không kiểm định (ánh xạ hàng của Bảng 3 không chắc chắn) — [arXiv 2508.13930](https://arxiv.org/abs/2508.13930) [P].
- SemEval-2025 Task 7, bài đăng do LLM sinh cho fact-check chưa có cặp, bi-encoder MiniLM: S@10 đơn ngữ 89,54 → 90,09, xuyên ngữ 74,17 → 77,19 ở biến thể tốt nhất; năm biến thể khác từ −.84 đến +1.61; trên test chính thức 88,69 → 89,53 và 72,93 → 74,48; tác giả: "only marginally improves performance"; viết lại bài đăng có sẵn không giúp; không kiểm định — [CAIDAS](https://aclanthology.org/2025.semeval-1.214.pdf) [P].
- MedQuAD nDCG@10 .905 → .952 nhưng đo trên test tổng hợp do LLM gán nhãn (500 truy vấn, vòng lặp); ngoài miền gần như phẳng (.603 → .602–.613) — [arXiv 2510.01229](https://arxiv.org/abs/2510.01229) [P].

**Loss, negative khó và distillation cho cross-encoder nhỏ.** Trái chiều.
- 162 lần huấn luyện (9 backbone × 6 loss × 3 seed): InfoNCE (hạng trung bình 1,57) và MarginMSE (2,80) tốt nhất và tương đương theo TOST, BCE kém nhất (5,59), Friedman p < 1e-12; negative khó quan trọng ít nhất bằng loss; Hinge với negative khó từ ColBERTv2 ngang hoặc hơn distillation từ LLM khi ngoài miền — [arXiv 2603.03010](https://arxiv.org/abs/2603.03010) [P].
- **Cùng bài, bằng chứng chống negative quá khó:** InfoNCE lấy 7 negative ngẫu nhiên từ top 500 của ColBERTv2 thuộc nhóm tốt nhất, nhưng "its effectiveness collapses when restricted to the top-50 sampling pool", "yielding the lowest nDCG@10 scores across all evaluation settings"; tác giả quy cho mật độ false negative cao hơn. Với MiniLM-L12, đọc bằng mắt từ Hình 2 nên chỉ xấp xỉ: BEIR-13 khoảng .50 → .27. Mô hình ở đây học từ `MiniLM-L12-H384-uncased` trên MS MARCO, không phải học tiếp từ checkpoint MS MARCO — [arXiv 2603.03010](https://arxiv.org/abs/2603.03010) [P].
- **Bằng chứng ủng hộ negative khó, khi nhãn đầy đủ:** xếp đoạn văn trong **một** bài báo đã biết nhãn, Qwen3-Reranker-8B; negative khó so với negative ngẫu nhiên: Hit@1 +26,26 điểm (5 negative) và +30,17 điểm (15 negative). Một seed, không kiểm định — [HNR-DAC, arXiv 2608.07204](https://arxiv.org/abs/2608.07204) [P].
- **Tác vụ gần dự án nhất gần như không phân biệt được:** jina-reranker-v2, CheckThat! 2026, negative lấy từ top 200 trừ bài gold và các bài hạng cao nhất; MRR@5 dev EN/DE/FR/trung bình: lấy từ cả pool .674/.590/.729/.664, cụm gần nhất .672/.592/.732/.665, ngoài cụm gold .674/.593/.734/.667. Không kiểm định; "the absolute gains remain small" — [MeVer, arXiv 2605.24236](https://arxiv.org/abs/2605.24236) [P; dự án đã dùng bài này cho phần dịch, điểm mới là Bảng 6 về negative của reranker].
- Distillation thắng contrastive khi teacher mạnh hơn; với teacher cùng cỡ thì không có lợi thế, nhất là ngoài miền — [arXiv 2507.08336](https://arxiv.org/abs/2507.08336) [A, thêm phần mở đầu].
- Lộ trình negative khó cho MiniLM-L6: +.0445 MAP@10, không kiểm định — [arXiv 2609.04999](https://arxiv.org/abs/2609.04999) [P].

**Tự huấn luyện và thích nghi trên truy vấn test.**
- Reranker học trò vượt thầy .430 → .437 MRR@10 — [arXiv 2311.15563](https://arxiv.org/abs/2311.15563) [P, đọc lướt].
- TTT-Embed: tinh chỉnh embedding truy vấn lúc test theo điểm thưởng của reranker, tới +8,36 nDCG@10 trên 15 tác vụ MTEB; đây là bộ truy hồi dense, không phải cross-encoder hay tổ hợp — [arXiv 2608.12569](https://arxiv.org/abs/2608.12569) [A].
- DART: cập nhật một ma trận nhỏ lúc test từ 5 tài liệu đầu và 20 tài liệu cuối, dense BGE-small, 6 tập BEIR: trung bình +2,1% nDCG@10 tương đối, nhưng **SciFact −0,1%** và TREC-COVID +0,8%; optimizer chọn theo từng tập; PRF bằng vector chỉ +0,3% — [KnowFM 2026](https://aclanthology.org/2026.knowfm-1.8) [P].
- GAR (mở rộng ứng viên theo đồ thị tài liệu trong lúc rerank): tăng có ý nghĩa chủ yếu khi pool yếu; SPLADE → MonoT5-base, 100 tài liệu, DL19 nDCG .750 → .762 — [arXiv 2208.08942](https://arxiv.org/abs/2208.08942) [P].

**LLM graded relevance.**
- Nhãn relevance của LLM dùng làm **nhãn huấn luyện** bổ sung cho LTR ở App Store: +0,24% chuyển đổi trong A/B, có ý nghĩa; đây là dùng làm nhãn, không phải đặc trưng, và không phải miền khoa học — [arXiv 2602.23234](https://arxiv.org/abs/2602.23234) [P].

**Phân rã claim.**
- Phân rã cho mức tăng không ổn định; giúp bộ kiểm chứng yếu, còn với bộ mạnh nhiễu của phân rã bù mất lợi ích — [arXiv 2411.02400](https://arxiv.org/abs/2411.02400) [P].

**Metadata và fusion có học.**
- Bộ dò metadata và chuỗi: +.018 khi chưa tinh chỉnh, +.009 khi đã tinh chỉnh, không có CI — [Varytrieval](https://ceur-ws.org/Vol-4283/paper66.pdf) [P].
- LambdaMART ở TREC ToT 2025: gain lớn nhất thuộc điểm truy hồi (16,39 và 14,93), lượt xem trang 5,80, PageRank rất ít — [arXiv 2601.15518](https://arxiv.org/abs/2601.15518) [P].
- Fusion có học trên nhiều góc nhìn truy vấn của LLM: chỉ MAP trên DL19 có ý nghĩa so với RRF; đặc trưng độ trùng lặp không có ý nghĩa trên DL20; LambdaMART trên cùng đặc trưng kém MLP — [XViewRank, arXiv 2610.20122](https://arxiv.org/abs/2610.20122) [P].

### Inferences

- (Suy luận) Với dự án, claim hoặc câu hỏi sinh phía tài liệu cho 394.269 abstract là đắt nhất và có bằng chứng âm mạnh nhất, nên không nên chạy.
- (Suy luận) Số lượt trích dẫn đã là đặc trưng `meta_cites`, phân rã claim, HyDE, multi-query, ColBERT, SPLADE, RM3 và đồ thị đã là nhánh. Những loại tín hiệu chưa có trong hệ chỉ còn: nhãn mềm từ teacher, cặp tổng hợp, và pseudo-label trên claim chưa gán nhãn. Nhãn mềm ít hứa hẹn vì các teacher của dự án (BGE tinh chỉnh, Qwen3-Reranker-4B) đứng riêng đều kém MiniLM tinh chỉnh theo độ đo này.
- (Suy luận) Các kết quả về negative khớp với một giả thuyết chung: negative khó có lợi khi nhãn đầy đủ và có hại khi vùng đầu danh sách nhiều bài đúng chưa gán nhãn. Dự án nằm ở phía thứ hai: L23 thấy 70–86% abstract chưa nhãn trong top 10 được LLM chấm là có bằng chứng, so với 10–16% ở hạng BM25 300–600. Công thức `mlft` hiện lấy negative ở hạng cascade 20–200, chưa từng so với cửa sổ khác.
- (Suy luận) +VeriRel là bằng chứng gần nhất cho feature NLI, thứ hệ đã có. Mức tăng R@1 4,31 điểm chỉ ứng với khoảng 9 abstract, nếu mẫu số là 209 (các tỷ lệ trong bảng đều là bội của 1/209).

### Gaps

- Không tìm thấy bằng chứng 2025–2026 cho: điểm relevance phân bậc của LLM dùng làm **đặc trưng** LTR trong truy hồi khoa học; đồng thuận liên tài liệu trên nền reranker mạnh (chỉ có kết quả null cho mở rộng qua đồ thị trong 2606.28367); đặc trưng số trích dẫn có ablation sạch (paper384 chỉ cho kết quả null gộp); cặp tổng hợp xuyên ngữ cho cross-encoder nhỏ; pseudo-label kiểu transductive trên claim test cho cross-encoder.

## Câu hỏi 3: Thiết kế và báo cáo ablation khi nhóm đặc trưng tương quan mạnh, ít truy vấn, dùng lại cùng dữ liệu nhiều lần

### Takeaway

Leave-one-out (LOO) một mình đánh giá thấp các nhóm trùng lặp, còn add-one-in đánh giá cao; cách báo cáo an toàn là in cả hai cùng một độ đo theo tập con, kèm khoảng tin cậy ghép cặp, hiệu chỉnh đa so sánh, và kiểm định tương đương cho những hàng muốn nói "không có tác dụng".

### Cited Findings

**LOO, add-one-in, Shapley, MCI.**
- "Ablation and Shapley-based methods fail when features are highly correlated": nhân bản một đặc trưng ba lần làm Shapley của nó giảm từ .65 xuống .15 trong khi các đặc trưng khác tăng .15 → .18; MCI (đóng góp biên lớn nhất trên mọi tập con) không đổi khi nhân bản và là chặn trên của cả Shapley lẫn ablation — [arXiv 2010.07910](https://arxiv.org/abs/2010.07910) [P].
- Độ đo gia số có điều kiện (kiểu LOCO) hợp cho **chọn đặc trưng** và coi thông tin chung là dư thừa; quy công cho từng đặc trưng là một đại lượng khác — [arXiv 2507.00260](https://arxiv.org/abs/2507.00260) [A, thêm phần mở đầu].
- Hướng dẫn thống kê 2026: LOO, add-one-in và hoán đổi thành phần là ba thiết kế khác nhau; dùng cùng seed, có CI và effect size cho mọi hàng; "Ablations are evidence about the contribution of components, not proof of design optimality" — [arXiv 2605.00428](https://arxiv.org/abs/2605.00428) [P, §11 và §13].
- Nếu hai đầu vào đóng vai trò quan trọng và giống hệt nhau nhưng chỉ cần một, "then leave-one-out would assign each a value of zero, despite both being important. In contrast, the Shapley Value of both players would be non-zero and identical" — [Ethayarajh & Jurafsky 2021, arXiv 2105.14652](https://arxiv.org/abs/2105.14652) [P, §5].
- Ví dụ bỏ từng nhóm đặc trưng của gradient boosting trên 50 truy vấn Robust04, Friedman + Bonferroni; hồi quy P@10 theo việc có hay không có từng họ: embedding tài liệu .0168, trùng từ .0068, embedding truy vấn .0061, TF-IDF .0004, R² = .414 — [LAAM, arXiv 2611.16488](https://arxiv.org/abs/2611.16488) [P].

**Thiết kế giai thừa và lưới thành phần.**
- 2^4 đầy đủ (16 cấu hình × 24 truy vấn × 2 mô hình, 759 lượt): CC d = +.48; ToC d = +.22 (BH p .005); AS d = +.14 có p thô .050 nhưng BH .066; ToC cho +.30 khi đứng một mình nhưng chỉ +.06 khi CC bật: "One-at-a-time testing cannot see the overlap"; 1 trong 11 tương tác khác 0 là mức ngẫu nhiên cho phép, nên tương tác chỉ báo cáo dạng khám phá — [arXiv 2609.35774](https://arxiv.org/abs/2609.35774) [P].
- Lưới một phần Resolution IV 2^(4−1): tác dụng chính không lẫn với tương tác hai yếu tố, chỉ cần nửa số lượt chạy — [arXiv 2606.09774](https://arxiv.org/abs/2606.09774) [P].
- Grid of Points + GLMM/ANOVA trên TREC 5–8 (50 chủ đề mỗi năm): phương sai do chủ đề lớn hơn do hệ; stop list × mô hình IR tương tác lớn và có ý nghĩa, stemmer × mô hình không bao giờ; ngưỡng effect size ω² ≥ .14 lớn, .06–.14 vừa — [Ferro & Silvello, SIGIR 2016](https://www.dei.unipd.it/~ferro/papers/2016/SIGIR2016-FS.pdf) [P].
- Mô hình hỗn hợp với random intercept theo truy vấn, 800 câu hỏi, 72.000 hàng, Holm trên 180 so sánh, quy tắc chọn cấu hình khai báo trước — [arXiv 2609.31660](https://arxiv.org/abs/2609.31660) [P].
- Mẫu báo cáo sẵn dùng trong một system paper: Friedman theo từng ngôn ngữ → Wilcoxon + Holm → Nemenyi, ANOVA hai chiều pipeline × ngôn ngữ, mô hình hỗn hợp `mrr5 ~ pipeline*language + (1|topic)`; ICC theo chủ đề .78 (sparse) và .72 (neural) — [SEUPD Cobalt](https://ceur-ws.org/Vol-4283/paper58.pdf) [F].

**Seed.**
- 100 seed trên 3 tác vụ phân loại: độ lệch chuẩn F1 của transformer trên .075 ở 9/11 trường hợp (phân loại, không phải xếp hạng) — [Yuan & Zobel, arXiv 2509.20804](https://arxiv.org/abs/2509.20804) [P].
- "With only three seeds, differences between close-performing objectives should be interpreted with caution" — [arXiv 2603.03010](https://arxiv.org/abs/2603.03010) [P].
- Hai seed của cùng một MiniLM tinh chỉnh cho .363 và .340 trên FiQA, chênh lớn hơn tác dụng của tinh chỉnh — [arXiv 2612.23681](https://arxiv.org/abs/2612.23681) [P].
- Chỉ đổi seed đã làm kết quả tinh chỉnh BERT trên GLUE dao động lớn — [Dodge et al. 2020, arXiv 2002.06305](https://arxiv.org/abs/2002.06305) [A, thêm phần mở đầu].

**Lực kiểm định, kết quả null, tương đương.**
- Kiểm định thiếu lực phóng đại những tác dụng tình cờ có ý nghĩa (sai số Type-M, Type-S); nên tính lực bằng mô phỏng — [Card et al. 2020, arXiv 2010.06595](https://arxiv.org/abs/2010.06595) [P].
- "a non-significant Nemenyi result does not by itself imply two methods are equivalent—it may simply reflect low statistical power" → dùng TOST — [arXiv 2603.03010](https://arxiv.org/abs/2603.03010) [P].
- Kiểm "validity of the null results": xác nhận rằng thành phần thật sự làm thay đổi danh sách ứng viên trước khi kết luận nó không có tác dụng — [arXiv 2606.28367](https://arxiv.org/abs/2606.28367) [F].
- Biên không thua kém −.005, CI 95% bootstrap ghép cặp 2.000 lần, n = 340; nói rõ CI ở n khoảng 80–85 quá rộng, người lặp lại nên có ≥ 150 — [UTS, BioASQ 2026](https://ceur-ws.org/Vol-4283/paper15.pdf) [P].

**Đăng ký trước.**
- Ví dụ làm thật trong IR/RAG: kế hoạch công khai trước lần lập chỉ mục đầu tiên, sửa đổi có ghi ngày, ba bậc bằng chứng, họ Holm, biên TOST chọn từ pilot để đạt lực .85 — [arXiv 2603.23533](https://arxiv.org/abs/2603.23533) [P].
- Danh mục câu hỏi cần trả lời trước, phân biệt khám phá với xác nhận, cho phép lệch kế hoạch nếu ghi lại — [van Miltenburg et al., NAACL 2021, arXiv 2103.06944](https://arxiv.org/abs/2103.06944) [P].
- Lợi và hại: chống HARKing và thiên lệch công bố, nhưng có thể đẩy nghiên cứu về phía an toàn; phải cho phép xếp lại kết quả thành khám phá — [Søgaard et al., EACL 2023](https://aclanthology.org/2023.eacl-main.6.pdf) [P].

**Lỗi báo cáo cần tránh.**
- Danh mục thực hành đáng ngờ trong ML gồm: module thừa không ai biết vì bỏ ablation ("superfluous cog"), chọn seed đẹp ("golden seed"), báo cáo một lần chạy không có thanh sai số, giấu kết quả âm. Câu hỏi kiểm tra: "Have any necessary ablations been omitted? This includes ablating every change from the baseline in isolation and in combination." — [arXiv 2407.12220](https://arxiv.org/abs/2407.12220) [P].

**Người phản biện chờ gì ở system paper.**
- SemEval: "focus more on results and analysis and less on discussing rankings; report results on several runs of the system (even beyond the official submissions); present ablation experiments showing usefulness of different features and techniques; show comparisons with baselines."; bài hay nhất "need not be the highest-scoring system in the task, but it must have a strong analysis component" — [SemEval paper requirements](https://semeval.github.io/paper-requirements.html) [F].
- ARR: không bắt buộc ablation; "a paper only needs to present sufficient evidence for the claim that the authors are making" (H13); kết quả âm có giá trị (H6); kết quả chính nên có CI hoặc kiểm định, nêu cách tính và nguồn biến thiên (R5); cảnh báo "p-hacking, presenting the 'best' results out of an unknown number of trials" — [ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines) [P].

### Inferences

- (Suy luận) Bộ ablation tối thiểu cho paper: (1) bảng LOO theo nhóm trên cấu hình cuối, (2) add-one-in theo thứ tự xây dựng, (3) RRF so với learned fusion trên cùng đầu vào, (4) trước và sau khi tinh chỉnh MiniLM, (5) ablation nhãn Task 2, (6) một bảng "đã thử nhưng không vượt quy tắc". Mỗi hàng có Δ, CI ghép cặp theo claim, số claim, dấu ở AR và DE.
- (Suy luận) V23 (`ab_*`) đã phủ mục (1) cho sáu nguồn. Điều còn thiếu là phần "in combination": một CI chứa 0 ở V23 không phân biệt được nhóm **trùng lặp** với nhóm **không có tác dụng**. Mục (2) có thể lấy miễn phí từ các manifest `E4` đã có, nhưng thang cộng dồn chỉ cho một thứ tự và không thay được giai thừa.
- (Suy luận, đọc lại **sau khi đã thấy số**, phải ghi là hậu kiểm) Với biên ±0,005 mà V25 đã chọn trước, vài kết quả null cũ có trọn CI 95% trong biên nên được viết là "nhỏ hơn 0,005": gộp hai seed MiniLM [−0,0031; +0,0026], `ens5` [−0,0040; +0,0036], `nemo` [−0,0039; +0,0037]. Ngược lại, BGE tinh chỉnh trong LTR [−0,003; +0,011], `qwenft` [−0,0011; +0,0098] và `mlft_br` ở AR [−0,0048; +0,0062] là **chưa kết luận**.

### Gaps

- Không tìm thấy hướng dẫn phản biện riêng cho NSLP/SDP 2027 về ablation; hai nguồn trên là của SemEval và ARR.
- Không tìm thấy số liệu công bố về độ lệch theo seed của MiniLM trên một tổ hợp LTR. Notebook 11 của dự án lấp được chỗ này: ba seed đứng riêng cho T1 TB .3831/.3717/.3713 (khoảng .012), nhưng trong tổ hợp chỉ .4415/.4402/.4399 (khoảng .0016). Đây là số của dự án, tính từ `PROGRESS.md`.
- Không truy cập được toàn văn, nên không trích số: Carterette (TOIS 2012), Boytsov et al. (SIGIR 2013), Zobel (SIGIR 1998), Webber & Park (2009), Ferro & Silvello (JASIST 2017), Ferro & Sanderson (SIGIR 2024).

## Câu hỏi 4: Khi pool chú giải được chọn bởi mô hình cùng họ với một thành phần

### Takeaway

Pool do một họ mô hình chọn làm điểm của họ đó được lợi và có thể đảo thứ hạng; cách báo cáo phù hợp là kèm tỉ lệ có nhãn trong top 10 cho **từng hàng** ablation và thêm một hàng bỏ trọn họ mô hình đó.

### Cited Findings

- 8 reranker thuộc 3 họ dùng làm người chấm trên TREC-DL 2019–2023: mỗi người chấm xếp reranker của chính nó cao nhất, rồi tới cùng họ; đồng thời đánh giá BM25 quá cao; judged@10 của BM25 → Rank1-7B .847/.824/.757 so với BM25 → RankLLaMA-7B .958/.985/.972 — [arXiv 2601.04455](https://arxiv.org/abs/2601.04455) [P].
- Người chấm LLM xếp mọi LLM ranker trên cả oracle ranker mà con người chấm cao hơn; "sufficient to completely reverse the relative ranking" — [arXiv 2503.19092](https://arxiv.org/abs/2503.19092) [P].
- TREC-COVID trong BEIR: Hole@10 của BM25+CE 1,6%, docT5query 2,8%, BM25 6,4%, so với ANCE 14,4%, DPR 30,6%, TAS-B 31,8%. Sau khi chú giải bù 980 cặp: BM25+CE .757 → .760, BM25 .656 → .668, còn ANCE .654 → .735, DPR .332 → .445, ColBERT .677 → .735. "CE" ở đây chính là một **MiniLM 6 lớp, 384 chiều học trên MS MARCO, rerank top 100 của BM25** — [BEIR §6, arXiv 2104.08663](https://arxiv.org/abs/2104.08663) [P; bài đã có trong dự án, điểm mới là phép đo này].
- Pool chỉ từ hệ truyền thống làm lệch đánh giá hệ neural, kể cả khi so neural với neural — [Yilmaz et al. 2020, arXiv 2004.13486](https://arxiv.org/abs/2004.13486) [P].
- NeuCLIR 2024 kiểm bằng leave-one-run-out và leave-one-team-out: nDCG@20 ổn định (τ .99/.97 trên tài liệu kỹ thuật), R@1000 dao động nhiều hơn — [arXiv 2509.14355](https://arxiv.org/abs/2509.14355) [P].
- Chú giải lại DL'19: thứ tự hệ nhìn chung ổn định nhưng các hệ đứng đầu đã ngang người chấm (trần hợp lý khoảng nDCG@10 .81), nên điểm cao hơn "may already overfit to the relevance labels"; bỏ tài liệu chưa chấm khi tính điểm "is known to overestimate the retrieval effectiveness" — [arXiv 2502.20937](https://arxiv.org/abs/2502.20937) [P].
- PRECISE: dùng 30–100 truy vấn có nhãn người để khử lệch của người chấm LLM khi ước lượng Precision@K — [arXiv 2601.18777](https://arxiv.org/abs/2601.18777) [P].
- Nhãn gộp lệch chống lại hệ không góp vào pool — [Büttcher et al. 2007](https://www.nist.gov/publications/reliable-information-retrieval-evaluation-incomplete-and-biased-judgements) [A]; pool cỡ cố định trên kho lớn lệch về tài liệu chứa từ trong tiêu đề — [Buckley et al. 2007](https://www.nist.gov/publications/bias-and-limits-pooling-large-collections) [A].

### Inferences

- (Suy luận) Hàng BM25+CE của BEIR gần đúng tình huống dự án nhất: hệ cùng dạng với hệ chọn pool gần như không có lỗ hổng nhãn và gần như không đổi điểm khi bù nhãn, còn hệ khác họ tăng tới +.11.
- (Suy luận) Cách báo cáo cho mỗi hàng ablation: T1, Δ + CI, judged@10, và số abstract trong top 10 bị thay đổi. Nếu bỏ một họ làm T1 giảm **và** judged@10 giảm cùng lúc, không được quy toàn bộ phần giảm cho chất lượng. Không thay T1 bằng điểm bỏ tài liệu chưa nhãn, vì cách đó lệch theo hướng ngược lại; chỉ dùng làm phân tích độ nhạy.
- (Suy luận) PRECISE không dùng thẳng được cho nhãn của ban tổ chức vì nhãn đó không phải mẫu ngẫu nhiên; muốn dùng phải rút ngẫu nhiên claim và chấm mới, như V14 và V20.

### Gaps

- Không tìm thấy nghiên cứu nào đo đúng trường hợp "pool do BM25 + MiniLM chọn, hệ được đánh giá có MiniLM làm đặc trưng".

## Câu hỏi 5: Danh sách rút gọn thí nghiệm

### Takeaway

**Thời gian còn lại đáng dùng cho ablation của paper hơn là thêm một lần cố nâng điểm:** sau reranker mạnh, các mức tăng tìm thấy trong tài liệu phần lớn gần 0 hoặc không có kiểm định, còn dự án chỉ phát hiện chắc được khoảng 0,008–0,011 T1 TB. Hai thí nghiệm khuyến nghị: `fac_ce` (giai thừa bốn họ cross-encoder, chỉ CPU) và `mlft_neg` (cửa sổ negative của MiniLM, 2×T4).

### Cited Findings

- Một thành phần cho +.30 khi đứng một mình nhưng chỉ +.06 khi thành phần kia bật; giai thừa 2^4 với 16 cấu hình thấy được, còn "One-at-a-time testing cannot see the overlap" — [arXiv 2609.35774](https://arxiv.org/abs/2609.35774) [P].
- LOO gán 0 cho hai đầu vào trùng nhau dù cả hai quan trọng — [arXiv 2105.14652](https://arxiv.org/abs/2105.14652) [P]; Shapley cũng bị chia nhỏ khi đặc trưng trùng nhau — [arXiv 2010.07910](https://arxiv.org/abs/2010.07910) [P].
- Cửa sổ negative: InfoNCE sập ở top 50 — [arXiv 2603.03010](https://arxiv.org/abs/2603.03010) [P]; negative khó dần giúp MiniLM-L6 +.0445 MAP@10 với pairwise loss — [arXiv 2609.04999](https://arxiv.org/abs/2609.04999) [P]; ba cách lấy negative chênh nhau tối đa .003 MRR@5 — [arXiv 2605.24236](https://arxiv.org/abs/2605.24236) [P].
- Cặp tổng hợp: xuyên ngữ S@10 +3,02 ở biến thể tốt nhất, năm biến thể khác −.84 đến +1,61 — [CAIDAS](https://aclanthology.org/2025.semeval-1.214.pdf) [P]; InPars-Light với MiniLM 1,21 → 1,24 so với BM25, từng tập trái dấu — [arXiv 2301.02998](https://arxiv.org/abs/2301.02998) [P].

### Inferences

Toàn bộ phần này là suy luận và đề xuất. Mọi mục ở trạng thái **đề xuất, chưa đăng ký, chưa cài**.

**Đã có phiên khác làm, không đề xuất lại:** 08F, 09, 10, 11, 12 (xong); V23 `ab_*` và V24 `full_seed` (notebook 13, 14, đang xếp hàng); V25 `src_*` (đã đăng ký, theo cách tìm và ngôn ngữ truy vấn). Khi đọc V23 nên thêm hai cột mô tả như V25: judged@10 và số abstract top 10 bị đổi.

#### 1. `fac_ce`: giai thừa 2^4 trên bốn họ cross-encoder — KHUYẾN NGHỊ 1

- **So sánh chính xác.** Nền cố định gồm mọi feature không phải cross-encoder của `mlft_full` (77 cột: truy hồi 21, nhánh 40, prior 12, meta 4). Bốn yếu tố bật/tắt: MiniLM (12 cột, gốc và tinh chỉnh), BGE (24), NLI (40), Qwen3-Reranker-4B (8). Tổng 16 tập con, cùng pool `E4`, 5 fold, nhãn A, 10 seed LightGBM cộng logreg. Với mỗi họ X: `Δ_in` = (nền + X) − nền; `Δ_out` = đủ − (đủ bỏ X); **độ trùng lặp O(X) = Δ_in − Δ_out**.
- **Khác V23 và V25.** V23 chỉ có `Δ_out`. V25 bỏ **cả khối** cross-encoder để xem các nguồn truy hồi. Không lượt nào cho biết các cross-encoder thay thế nhau tới đâu.
- **Tác dụng kỳ vọng.** `Δ_out` của BGE, NLI, Qwen nhiều khả năng dưới ngưỡng 0,008–0,011 (L3: BGE tinh chỉnh trong LTR +0,004 [−0,003; +0,011]). `Δ_in` dự kiến lớn hơn nhiều vì nền không có cross-encoder nào, nhưng chưa có số để ước lượng. Đây không phải thí nghiệm nâng điểm.
- **Quy tắc chốt trước.** Bốn phép so chính O(X), Δ T1 TB, CI 98,75% (chia 4), bootstrap ghép cặp 10.000 lần theo claim. O(X) có CI trên 0: "tín hiệu của X trùng một phần với các cross-encoder khác". CI chứa 0: không được giải thích một `Δ_out` null bằng trùng lặp. Riêng `Δ_out`: cả CI trong ±0,005 thì viết "nhỏ hơn 0,005", như V25. Mô tả, không kiểm định: Shapley chính xác từng họ (tổng bằng T1 đủ trừ T1 nền), đóng góp biên lớn nhất, sáu tương tác cặp, từng ngôn ngữ, judged@10. Không đổi cấu hình chính.
- **Điều bác bỏ.** Cả bốn O(X) đều có CI chứa 0: giả thuyết "các cross-encoder trùng nhau nên bỏ từng cái không thấy gì" sai hoặc không đo được, và paper không được viết câu đó.
- **Chi phí.** Đọc `v5_store/features.parquet` như V25, không chấm lại mô hình nào, **không tốn quota GPU**. Đo được ở notebook 11: khoảng 700 s LightGBM và 185 s logreg mỗi cấu hình đủ cột. 16 cấu hình: tối đa khoảng 4 giờ CPU; ít hơn nếu dùng lại hàng của V23, với điều kiện `mlft_full` chạy lại khớp.
- **Rủi ro.** (1) MiniLM và BGE dựng cascade chọn cặp cho scorer đắt, nên ô trống của BGE, NLI, Qwen vẫn mang thông tin của cascade dù bỏ cột MiniLM. (2) T1 lợi cho MiniLM vì pool gán nhãn cùng họ (L32). (3) Cùng 658 claim đã dùng nhiều lần.
- **Lấp chỗ trống.** Cách viết L3, L29, L30 trên cấu hình cuối, và hạn chế "các nhóm trùng thông tin có thể bù nhau" mà V23 tự nêu.

#### 2. `mlft_neg`: cửa sổ negative khi tinh chỉnh MiniLM — KHUYẾN NGHỊ 2

- **So sánh chính xác.** Chỉ đổi `FT_NEG_RANKS` của `mlft`: `deep` = [100, 400), `top` = [0, 50), mốc = [20, 200). Giữ nguyên loss softmax, nhóm 1 + 5, tối đa 2 NEI, 1 epoch, lr 1e-5, bản dịch, fold. Seed 127 và 227 cho mỗi nhánh; mốc đứng riêng cùng hai seed đã có từ notebook 11, mốc trong tổ hợp phải chờ notebook 14.
- **Vì sao đáng chạy.** Tài liệu cho dự đoán trái ngược: 2603.03010 nói `top` sẽ hỏng, BIT.UA nói negative khó hơn sẽ tốt hơn. Dự án có đúng điều kiện để phân xử: loss kiểu InfoNCE và vùng đầu danh sách phần lớn chưa có nhãn.
- **Quy tắc chốt trước.**
  - *Câu hỏi khoa học:* MiniLM đứng riêng, trung bình hai seed, `deep` − `top`, Δ T1 TB, CI 95% hai phía. Trên 0: ủng hộ giải thích bằng false negative. Dưới 0: negative khó giúp cả khi nhãn thiếu. Chứa 0: chưa kết luận.
  - *Nhận vào cấu hình chính:* chỉ `deep` được xét. Thay 4 cột `mlft` trong `mlft_full` bằng của `deep`, so trung bình hai seed với trung bình `mlft_full_s127` và `mlft_full_s227`. ĐẠT khi Δ T1 TB có CI 95% trên 0 và không ngôn ngữ nào giảm quá 0,003. Nếu đạt, bản dùng để nộp là seed 127, chốt trước.
- **Tác dụng kỳ vọng so với ngưỡng.** Trên pool A, 32–43% mức tăng đứng riêng của MiniLM còn lại trong tổ hợp. Muốn có +0,008 trong tổ hợp cần khoảng +0,02 đứng riêng, lớn hơn cả mức tăng của tinh chỉnh đo trên pool A (+0,0145 và +0,0177). Vì vậy **khả năng cao không đạt quy tắc nhận**; giá trị chính là phát hiện về negative.
- **Điều bác bỏ.** `top` không kém `deep`: giả thuyết false negative không giải thích được hành vi của `mlft`.
- **Chi phí.** Notebook 11 đo 6.719 s cho hai seed, tức khoảng 56 phút mỗi lần học và chấm đủ 5 fold. Bốn lần: 3,7 giờ; ranker khoảng 1 giờ; khởi động và truy hồi khoảng 0,9 giờ; các thí nghiệm đối chiếu tới 1,5 giờ. Tổng ước lượng 6–7 giờ trên 2×T4, chưa đo.
- **Rủi ro.** CI theo claim không tính dao động theo seed, mà ba seed đứng riêng đã lệch nhau tới 0,012 TB; phải in từng seed và không kết luận nếu hai seed trái dấu. `deep` có thể quá dễ. Thêm phép so trên cùng claim.
- **Lấp chỗ trống.** L30 mới có một công thức học; bổ sung cho L33.

#### 3. `mlft_syn`: học trước MiniLM trên claim tổng hợp

- **So sánh.** LLM sinh claim kiểu tweet, cả ủng hộ lẫn bác bỏ, từ abstract trong pool; học trước MiniLM trên các cặp này rồi tinh chỉnh như `mlft`; so với `mlft` cùng seed.
- **Kỳ vọng.** Nếu đứng riêng tăng khoảng 0,01 thì trong tổ hợp còn khoảng 0,003–0,004, dưới ngưỡng. Bằng chứng ở trên lẫn lộn. Đây là hướng duy nhất trong danh sách thêm dữ liệu huấn luyện mới.
- **Chi phí, quy tắc.** Sinh claim 1–2 giờ (chưa đo), học và chấm khoảng 1 giờ, ranker 0,25 giờ. Cổng: đứng riêng phải ≥ +0,01 TB ở cả hai seed mới ghép vào tổ hợp; sau đó dùng quy tắc nhận của mục 2.
- **Bác bỏ và rủi ro.** Không qua cổng thì dừng. Phải kiểm quy định trước: LLM có thể sinh lại câu gần giống claim tiếng Anh gốc. Lấp L30.

#### 4. `judged_bias` (V20, đã đăng ký) kèm judged@10 theo từng scorer

- **So sánh và quy tắc.** Giữ đúng mục đăng ký ngày 2026-12-25: chấm mù 680 cặp chưa nhãn mà MiniLM và Qwen xếp trái ngược. Phần judged@10 chỉ là mô tả.
- **Vì sao.** BEIR §6: hệ BM25 + MiniLM chỉ tăng .003 khi bù nhãn, hệ khác họ tăng tới .11. Cần cho việc viết về L32 và cho cách đọc V23 cùng `fac_ce`.
- **Chi phí.** Không cần GPU; cần LLM chấm và người kiểm khoảng 60 cặp, nên không phải ứng viên cho Kaggle. Không tăng T1.

#### 5. Pseudo-label trên claim chưa gán nhãn cho MiniLM

- **So sánh.** Coi fold giữ lại là claim chưa nhãn, lấy đầu và cuối thứ hạng của tổ hợp học trên các fold khác làm nhãn giả, học thêm, so với `mlft`.
- **Kỳ vọng.** Thấp nhất danh sách: DART −0,1% trên SciFact; không có bằng chứng cho cross-encoder. L33 cũng không ủng hộ: positive là abstract chưa nhãn hạng cao cho +0,0004 [−0,0040; +0,0048].
- **Chi phí, quy tắc.** Khoảng 1–2 giờ 2×T4, ước lượng; cùng cổng và quy tắc như mục 3. Phải kiểm quy định về dùng claim test. Chỉ làm khi mục 1–2 xong.

**Tính độc lập.** `fac_ce` không học mô hình nào và không chọn cấu hình; `mlft_neg` không đổi tập feature. Kết quả của thí nghiệm này không quyết định thí nghiệm kia có chạy hay không. Cả hai vẫn dùng chung claim và pool, nên không phải bằng chứng độc lập về mặt thống kê.

**Không khuyến nghị.** Claim hoặc câu hỏi sinh phía tài liệu cho 394.269 abstract; chấm relevance phân bậc bằng LLM mở (hai mô hình không qua cổng); distillation từ BGE hoặc Qwen; thêm nguồn vào RRF; phân rã claim; lớp phủ trích dẫn.

### Gaps

- Không tìm thấy bài nào dự đoán được cỡ của O(X) hoặc của cửa sổ negative trên một tổ hợp LTR cho claim → bài báo; mọi con số kỳ vọng ở trên là ngoại suy.
- Thời gian là suy từ stage của notebook 11, chưa đo cho hai thí nghiệm này. Chưa kiểm tra phiên Kaggle chỉ CPU.
- Hình 2 của 2603.03010 chỉ đọc bằng mắt; phần trích lời là nguyên văn.
- Quy định về claim tổng hợp và về dùng claim test để học chưa được kiểm trong lượt này.
