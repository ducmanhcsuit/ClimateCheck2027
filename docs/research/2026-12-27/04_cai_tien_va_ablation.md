# Thành phần nào còn giá trị sau reranker mạnh hoặc learned fusion, và cách thiết kế ablation khi có ít truy vấn

Ngày ghi: 2026-12-27. Trạng thái: bản đang mở rộng (các mục đã ghi đều đã kiểm trong nguồn).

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
| Bỏ BGE reranker / bỏ field-aware / đổi sang SPLADE / đổi sang NLLB | hệ đầy đủ .4928 | .4760 / .4906 / .4839 / .4834 | không kiểm định | dev, trung bình ngôn ngữ | [Infraglyph](https://ceur-ws.org/Vol-4283/paper76.pdf) [P] |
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

**Bảng 1c. Truy hồi bằng chứng y sinh.**

| Thành phần | Nền | Thay đổi | Ý nghĩa thống kê | Số truy vấn | Nguồn |
|---|---|---|---|---|---|
| bge-reranker-v2-m3 | RRF lai .696 MRR | .649 (giảm) | "absence of strict control tests" | batch 1–4 của 13B | [BIT.UA, arXiv 2609.04999](https://arxiv.org/abs/2609.04999) [P] |
| Cùng reranker | tổng có trọng số .622 | **.738** (tăng) | như trên | như trên | như trên |
| Negative khó theo lộ trình | tinh chỉnh MiniLM-L6 cơ bản .5928 MAP@10 | +.0445 (.6373), lớn nhất trong 4 mô hình; bge-v2-m3 +.0335; bge-base .6312 → .6686; PubMedBERT .6239 → .6291 | không kiểm định | như trên | như trên |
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

Bằng chứng tốt nhất nghiêng về dữ liệu huấn luyện khó hơn cho cross-encoder nhỏ, và ngay cả ở đó kết quả cũng lẫn lộn; tín hiệu sinh từ phía tài liệu (claim hoặc câu hỏi sinh sẵn) có bằng chứng âm khá mạnh khi đã có reranker.

### Cited Findings

**Phía tài liệu: claim, câu hỏi sinh sẵn, doc2query.** Bằng chứng nghiêng về âm.
- doc2query trên bi-encoder đã tinh chỉnh: −.000/+.001/+.005, Holm p 1.00/1.00/.29 với 6.076/876/1.220 truy vấn — [SEUPD Cobalt](https://ceur-ws.org/Vol-4283/paper58.pdf) [F].
- Làm giàu bằng LLM gồm cả câu hỏi giả định: tương đương 0 dưới hybrid + reranker, và không bổ sung nào thắng đối chứng không dùng LLM — [arXiv 2603.23533](https://arxiv.org/abs/2603.23533) [P].
- Bài đăng do GPT-4o-mini sinh cho mỗi bài báo, đưa vào chỉ mục dense: có trong hệ hạng 10/37 nhưng **không có ablation riêng** — [Awakened X-IBIS](https://ceur-ws.org/Vol-4283/paper62.pdf) [P].

**Cặp huấn luyện tổng hợp cho mô hình nhỏ.** Lẫn lộn.
- InPars-Light với MiniLM-L6-30M xuất phát từ MS MARCO rồi tinh chỉnh trên truy vấn sinh có lọc nhất quán: tỉ số trung bình so với BM25 1,21 → 1,24, thắng 5/7 → 7/7 tập; nhưng từng tập trái dấu: MS MARCO .3080 → .2944 và NQ .4646 → .4320 (giảm có ý nghĩa), Robust04 .3923 → .4730 và TREC-COVID .7476 → .7898 (tăng có ý nghĩa); với DeBERTa trung bình 1,42 → 1,36 (giảm). 3 seed — [arXiv 2301.02998](https://arxiv.org/abs/2301.02998) [P].
- InPars+: reranker MiniLM huấn luyện trên dữ liệu sinh đạt SciFact khoảng .70–.745, TREC-COVID khoảng .73–.775; bước lọc giúp tập này và hại tập kia; bộ sinh lớn hơn không tốt hơn; không kiểm định (ánh xạ hàng của Bảng 3 không chắc chắn) — [arXiv 2508.13930](https://arxiv.org/abs/2508.13930) [P].
- SemEval-2025 Task 7, bài đăng do LLM sinh cho fact-check chưa có cặp, bi-encoder MiniLM: S@10 đơn ngữ 89,54 → 90,09, xuyên ngữ 74,17 → 77,19 ở biến thể tốt nhất; năm biến thể khác từ −.84 đến +1.61; trên test chính thức 88,69 → 89,53 và 72,93 → 74,48; tác giả: "only marginally improves performance"; viết lại bài đăng có sẵn không giúp; không kiểm định — [CAIDAS](https://aclanthology.org/2025.semeval-1.214.pdf) [P].
- MedQuAD nDCG@10 .905 → .952 nhưng đo trên test tổng hợp do LLM gán nhãn (500 truy vấn, vòng lặp); ngoài miền gần như phẳng (.603 → .602–.613) — [arXiv 2510.01229](https://arxiv.org/abs/2510.01229) [P].

**Loss, negative khó và distillation cho cross-encoder nhỏ.**
- 162 lần huấn luyện (9 backbone × 6 loss × 3 seed): InfoNCE và MarginMSE tốt nhất, BCE kém có ý nghĩa ở mọi nơi; negative khó quan trọng ít nhất bằng loss; Hinge với negative khó từ ColBERTv2 ngang hoặc hơn distillation từ LLM khi ngoài miền — [arXiv 2603.03010](https://arxiv.org/abs/2603.03010) [P].
- Distillation thắng contrastive khi teacher mạnh hơn; với teacher cùng cỡ thì không có lợi thế, nhất là ngoài miền — [arXiv 2507.08336](https://arxiv.org/abs/2507.08336) [A, thêm phần mở đầu].
- Lộ trình negative khó cho MiniLM-L6: +.0445 MAP@10, không kiểm định — [arXiv 2609.04999](https://arxiv.org/abs/2609.04999) [P].

**Tự huấn luyện và thích nghi trên truy vấn test.**
- Reranker học trò vượt thầy .430 → .437 MRR@10 — [arXiv 2311.15563](https://arxiv.org/abs/2311.15563) [P, đọc lướt].
- TTT-Embed: tinh chỉnh embedding truy vấn lúc test theo điểm thưởng của reranker, tới +8,36 nDCG@10 trên 15 tác vụ MTEB; đây là bộ truy hồi dense, không phải cross-encoder hay tổ hợp — [arXiv 2608.12569](https://arxiv.org/abs/2608.12569) [A].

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
- (Suy luận) Số lượt trích dẫn đã là đặc trưng `meta_cites`, phân rã claim, HyDE, multi-query, ColBERT, SPLADE, RM3 và đồ thị đã là nhánh. Những loại tín hiệu chưa có trong hệ chỉ còn: nhãn mềm từ teacher, cặp tổng hợp, và pseudo-label trên claim chưa gán nhãn.

### Gaps

- Không tìm thấy bằng chứng 2025–2026 cho: điểm relevance phân bậc của LLM dùng làm **đặc trưng** LTR trong truy hồi khoa học; đồng thuận liên tài liệu trên nền reranker mạnh (chỉ có kết quả null cho mở rộng qua đồ thị trong 2606.28367); đặc trưng số trích dẫn; cặp tổng hợp xuyên ngữ cho cross-encoder nhỏ; pseudo-label kiểu transductive trên claim test cho cross-encoder.

## Câu hỏi 3: Thiết kế và báo cáo ablation khi nhóm đặc trưng tương quan mạnh, ít truy vấn, dùng lại cùng dữ liệu nhiều lần

### Takeaway

Leave-one-out (LOO) một mình đánh giá thấp các nhóm trùng lặp, còn add-one-in đánh giá cao; cách báo cáo an toàn là in cả hai cùng một độ đo theo tập con, kèm khoảng tin cậy ghép cặp, hiệu chỉnh đa so sánh, và kiểm định tương đương cho những hàng muốn nói "không có tác dụng".

### Cited Findings

**LOO, add-one-in, Shapley, MCI.**
- "Ablation and Shapley-based methods fail when features are highly correlated": nhân bản một đặc trưng ba lần làm Shapley của nó giảm từ .65 xuống .15 trong khi các đặc trưng khác tăng .15 → .18; MCI (đóng góp biên lớn nhất trên mọi tập con) không đổi khi nhân bản và là chặn trên của cả Shapley lẫn ablation — [arXiv 2010.07910](https://arxiv.org/abs/2010.07910) [P].
- Độ đo gia số có điều kiện (kiểu LOCO) hợp cho **chọn đặc trưng** và coi thông tin chung là dư thừa; quy công cho từng đặc trưng là một đại lượng khác — [arXiv 2507.00260](https://arxiv.org/abs/2507.00260) [A, thêm phần mở đầu].
- Hướng dẫn thống kê 2026: LOO, add-one-in và hoán đổi thành phần là ba thiết kế khác nhau; dùng cùng seed, có CI và effect size cho mọi hàng; "Ablations are evidence about the contribution of components, not proof of design optimality" — [arXiv 2605.00428](https://arxiv.org/abs/2605.00428) [P, §11 và §13].
- Ví dụ bỏ từng nhóm đặc trưng của gradient boosting trên 50 truy vấn Robust04, Friedman + Bonferroni — [LAAM, arXiv 2611.16488](https://arxiv.org/abs/2611.16488) [P].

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

**Lực kiểm định, kết quả null, tương đương.**
- Kiểm định thiếu lực phóng đại những tác dụng tình cờ có ý nghĩa (sai số Type-M, Type-S); nên tính lực bằng mô phỏng — [Card et al. 2020, arXiv 2010.06595](https://arxiv.org/abs/2010.06595) [P].
- "a non-significant Nemenyi result does not by itself imply two methods are equivalent—it may simply reflect low statistical power" → dùng TOST — [arXiv 2603.03010](https://arxiv.org/abs/2603.03010) [P].
- Kiểm "validity of the null results": xác nhận rằng thành phần thật sự làm thay đổi danh sách ứng viên trước khi kết luận nó không có tác dụng — [arXiv 2606.28367](https://arxiv.org/abs/2606.28367) [F].
- Biên không thua kém −.005, CI 95% bootstrap ghép cặp 2.000 lần, n = 340; nói rõ CI ở n khoảng 80–85 quá rộng, người lặp lại nên có ≥ 150 — [UTS, BioASQ 2026](https://ceur-ws.org/Vol-4283/paper15.pdf) [P].

**Đăng ký trước.**
- Ví dụ làm thật trong IR/RAG: kế hoạch công khai trước lần lập chỉ mục đầu tiên, sửa đổi có ghi ngày, ba bậc bằng chứng, họ Holm, biên TOST chọn từ pilot để đạt lực .85 — [arXiv 2603.23533](https://arxiv.org/abs/2603.23533) [P].
- Danh mục câu hỏi cần trả lời trước, phân biệt khám phá với xác nhận, cho phép lệch kế hoạch nếu ghi lại — [van Miltenburg et al., NAACL 2021, arXiv 2103.06944](https://arxiv.org/abs/2103.06944) [P].
- Lợi và hại: chống HARKing và thiên lệch công bố, nhưng có thể đẩy nghiên cứu về phía an toàn; phải cho phép xếp lại kết quả thành khám phá — [Søgaard et al., EACL 2023](https://aclanthology.org/2023.eacl-main.6.pdf) [P].

**Người phản biện chờ gì ở system paper.**
- SemEval: "focus more on results and analysis and less on discussing rankings; report results on several runs of the system (even beyond the official submissions); present ablation experiments showing usefulness of different features and techniques; show comparisons with baselines."; bài hay nhất "need not be the highest-scoring system in the task, but it must have a strong analysis component" — [SemEval paper requirements](https://semeval.github.io/paper-requirements.html) [F].
- ARR: không bắt buộc ablation; "a paper only needs to present sufficient evidence for the claim that the authors are making" (H13); kết quả âm có giá trị (H6); kết quả chính nên có CI hoặc kiểm định, nêu cách tính và nguồn biến thiên (R5); cảnh báo "p-hacking, presenting the 'best' results out of an unknown number of trials" — [ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines) [P].

### Inferences

- (Suy luận) Bộ ablation tối thiểu cho paper: (1) bảng LOO theo nhóm trên cấu hình cuối, (2) add-one-in theo thứ tự xây dựng, (3) RRF so với learned fusion trên cùng đầu vào, (4) trước và sau khi tinh chỉnh MiniLM, (5) ablation nhãn Task 2, (6) một bảng "đã thử nhưng không vượt quy tắc". Mỗi hàng có Δ, CI ghép cặp theo claim, số claim, dấu ở AR và DE.

### Gaps

- Không tìm thấy hướng dẫn phản biện riêng cho NSLP/SDP 2027 về ablation; hai nguồn trên là của SemEval và ARR.
- Không có số liệu công bố về độ lệch theo seed của MiniLM trên một tổ hợp LTR.

## Câu hỏi 4: Khi pool chú giải được chọn bởi mô hình cùng họ với một thành phần

### Takeaway

Pool do một họ mô hình chọn làm điểm của họ đó được lợi và có thể đảo thứ hạng; cách báo cáo phù hợp là kèm tỉ lệ có nhãn trong top 10 cho **từng hàng** ablation và thêm một hàng bỏ trọn họ mô hình đó.

### Cited Findings

- 8 reranker thuộc 3 họ dùng làm người chấm trên TREC-DL 2019–2023: mỗi người chấm xếp reranker của chính nó cao nhất, rồi tới cùng họ; đồng thời đánh giá BM25 quá cao; judged@10 của BM25 → Rank1-7B .847/.824/.757 so với BM25 → RankLLaMA-7B .958/.985/.972 — [arXiv 2601.04455](https://arxiv.org/abs/2601.04455) [P].
- Người chấm LLM xếp mọi LLM ranker trên cả oracle ranker mà con người chấm cao hơn; "sufficient to completely reverse the relative ranking" — [arXiv 2503.19092](https://arxiv.org/abs/2503.19092) [P].
- TREC-COVID trong BEIR: Hole@10 của BM25+CE 1,6%, docT5query 2,8%, BM25 6,4%, so với ANCE 14,4%, DPR 30,6%, TAS-B 31,8%. Sau khi chú giải bù 980 cặp: BM25+CE .757 → .760, BM25 .656 → .668, còn ANCE .654 → .735, DPR .332 → .445, ColBERT .677 → .735 — [BEIR §6, arXiv 2104.08663](https://arxiv.org/abs/2104.08663) [P].
- Pool chỉ từ hệ truyền thống làm lệch đánh giá hệ neural, kể cả khi so neural với neural — [Yilmaz et al. 2020, arXiv 2004.13486](https://arxiv.org/abs/2004.13486) [P].
- NeuCLIR 2024 kiểm bằng leave-one-run-out và leave-one-team-out: nDCG@20 ổn định (τ .99/.97 trên tài liệu kỹ thuật), R@1000 dao động nhiều hơn — [arXiv 2509.14355](https://arxiv.org/abs/2509.14355) [P].
- Nhãn gộp lệch chống lại hệ không góp vào pool — [Büttcher et al. 2007](https://www.nist.gov/publications/reliable-information-retrieval-evaluation-incomplete-and-biased-judgements) [A]; pool cỡ cố định trên kho lớn lệch về tài liệu chứa từ trong tiêu đề — [Buckley et al. 2007](https://www.nist.gov/publications/bias-and-limits-pooling-large-collections) [A].

### Inferences

- (Suy luận) Hàng BM25+CE của BEIR gần đúng tình huống dự án nhất: hệ cùng dạng với hệ chọn pool gần như không có lỗ hổng nhãn và gần như không đổi điểm khi bù nhãn, còn hệ khác họ tăng tới +.11.

### Gaps

- Không tìm thấy nghiên cứu nào đo đúng trường hợp "pool do BM25 + MiniLM chọn, hệ được đánh giá có MiniLM làm đặc trưng".

## Câu hỏi 5: Danh sách rút gọn thí nghiệm

### Takeaway

Với mức phát hiện được khoảng 0,008–0,011 T1 và tác dụng trong tài liệu gần 0 sau reranker mạnh, thời gian còn lại đáng dùng cho **ablation cấu hình cuối** hơn là thêm một lần cố nâng điểm. (Mục này sẽ được viết đầy đủ sau khi kiểm lại `PROGRESS.md` và `evidence.md`.)

### Cited Findings

- Xem Câu hỏi 1–4.

### Inferences

- Đang viết.

### Gaps

- Đang viết.
