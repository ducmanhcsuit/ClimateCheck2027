# Reranking, fine-tune reranker, score fusion và claim verification: tổng hợp nghiên cứu

- Ngày: 2026-12-11
- Phạm vi: stage 2 (reranking + fusion) và Task 2 (verification) của pipeline ClimateCheck 2027 (claim DE/AR, 394,269 abstract tiếng Anh, Kaggle 2×T4 chỉ FP16).
- Quy ước: số liệu đều lấy từ nguồn gốc (paper, model card, blog của tác giả mô hình), có ghi nguồn. Chỗ nào không kiểm tra được thì ghi **"chưa xác minh"**. Phần chi phí trên T4 là **ước lượng của người viết**, chưa đo; cần đo lại trên Kaggle.

---

## 1. Tóm tắt các điểm chính

1. **Bằng chứng mạnh nhất nằm ngay trong cuộc thi.** Đội thắng ClimateCheck 2025 (Ant Bridge, Subtask I = 0.457, R@10 = 0.665, Bpref = 0.495) và đội thắng retrieval 2026 (ClimateSense, Score1.1 = 0.466) dùng cùng một công thức: BM25 lấy top-5,000 rồi đưa qua **ensemble 5 cross-encoder BGE được fine-tune toàn bộ**, mỗi positive đi kèm **10 random negative + 5 hard negative** (hard negative lấy từ BGE-reranker gốc chấm lại top-1,000 BM25). Huấn luyện bằng MarginRankingLoss, 1 epoch, lr 1e-5, gộp bằng RRF (ClimateSense dùng k = 6). Pipeline của mình chỉ fine-tune 2 layer cuối, chỉ lấy NEI làm negative, không có random/hard negative và chỉ chạy một model. Đây là khoảng cách công thức lớn nhất so với hai đội thắng.
2. **B-pref không phạt tài liệu chưa được đánh giá (unjudged), nhưng phạt nặng tài liệu NEI đã được đánh giá nằm trên tài liệu relevant.** Theo định nghĩa trec_eval: bpref = (1/R)·Σ_r (1 − |n xếp trên r| / min(R,N)), trong đó n là tài liệu đã được đánh giá là không relevant (ở đây là cặp NEI). Vì mỗi claim chỉ nộp 10 tài liệu nên **Bpref ≤ Recall@10**. Phần chênh R@10 − Bpref chính là mức phạt do NEI xếp trên relevant. Ở đội thắng 2025, phần chênh này khoảng 0.17 (0.665 so với 0.495). Hệ quả: sắp xếp lại top-10 sao cho cặp "có vẻ NEI" rơi xuống dưới có thể tăng Bpref (cùng R@2/R@5) mà không đổi R@10.
3. **Qwen3-Reranker-4B gần như ngang 8B trên đa ngữ** (MMTEB-R 72.74 so với 72.94; MTEB-R 69.76 so với 69.02; FollowIR 14.84 so với 8.05). Vì vậy không đáng lượng tử hóa 8B để nhét vừa T4. Thêm nữa, lượng tử hóa làm hại các ngôn ngữ không dùng chữ Latin (tiếng Ả Rập) nhiều nhất (Marchisio et al. 2024), và bitsandbytes int8 trên T4 còn có báo cáo chậm hơn FP16.
4. **So sánh reranker trên dữ liệu khoa học** (jina-reranker-v3 paper, cùng tập top-100 ứng viên): Qwen3-Reranker-4B cho SCIDOCS 26.01 / Climate-FEVER 47.59 / SciFact 78.41 / TREC-COVID 87.08. bge-reranker-v2-m3 tương ứng là 17.79 / 38.69 / 72.64 / 82.19. mxbai-rerank-large-v2 SciFact 78.86, Climate-FEVER 42.03. Trên MIRACL (đa ngữ, cùng ngôn ngữ) thì bge-reranker-v2-m3 lại cao nhất (69.32 so với 67.52 của Qwen3-4B).
5. **Xuyên ngữ (cross-lingual):** reranker mạnh vẫn được lợi từ việc dịch, nhưng lợi ích giảm dần khi reranker mạnh lên. Trên CLEF 2003, MAP trung bình của RankGPT-4.1 là 0.440 khi để ngôn ngữ gốc và 0.443 khi dịch tài liệu; với RankZephyr là 0.347 so với 0.367 (Zuo et al. 2025). Như vậy việc giữ cả view claim gốc lẫn view dịch sang tiếng Anh là đúng hướng, và nên để reranker nhỏ dựa nhiều hơn vào view tiếng Anh.
6. **Hard negative mining cần lọc false negative.** Theo NV-Retriever, Naive top-K có 38.8% false negative (NQ, LLM làm judge), còn lọc theo TopK-PercPos 95% điểm positive cho NDCG@10 trung bình 0.5856 so với 0.5407. Theo RocketQA, hard negative không khử nhiễu làm MRR@10 rớt xuống 26.03, còn khi khử nhiễu bằng cross-encoder (giữ những cái có điểm < 0.1) thì đạt 36.38. Corpus ClimateCheck có rất nhiều tài liệu unjudged nên rủi ro false negative cao.
7. **Distillation từ LLM reranker sang cross-encoder là khả thi.** Theo Rank-DistiLLM, monoELECTRA-Large distill từ RankZephyr đạt nDCG@10 0.765/0.799 (DL19/DL20, ColBERTv2), ngang hoặc hơn teacher, và nhanh hơn khoảng 100 lần. Loss pairwise RankNet đủ dùng; loss listwise không giúp thêm.
8. **Verification:** ở cả ClimateCheck 2025 và 2026, LLM đều thắng DeBERTa fine-tune nhưng chênh lệch nhỏ. Năm 2025, đội EFC có DeBERTa-v3-large fine-tune đạt tổng 1.257, so với 1.291 của Qwen3-14B, với runtime chỉ bằng khoảng 0.0026 lần. Năm 2026, ClimateSense có gpt-oss-120b zero-shot vượt DeBERTa-v3-large fine-tune trên validation. Trên SciFact + CliniFact, Qwen3-8B đạt macro-F1 0.794, còn DeBERTa-v3-base-mnli-fever-anli (NLI baseline) chỉ 0.316. Rủi ro chính là **LLM rất hiếm khi nói NEI**: Ant Bridge ghi nhận dưới 1% NEI khi đưa từng cặp riêng lẻ, nên phải hiệu chỉnh phân phối nhãn. Nhãn "Refutes" là khó nhất (overview 2026).
9. **Fusion:** RRF nhạy với tham số. Convex combination trên điểm đã chuẩn hóa thắng RRF cả in-domain lẫn out-of-domain và chỉ cần ít query để tune (Bruch et al. 2023). Trọng số cố định 0.35 / k = 20 nên được chọn bằng CV trên dev, có thể tách riêng theo ngôn ngữ.

---

## 2. Chủ đề 1: Reranker vừa 2×T4 và benchmark

### 2.1 Bảng tổng hợp mô hình

| Mô hình | Kiến trúc / cỡ | Ngữ cảnh | Ghi chú cho T4 (FP16, không có FA2) |
|---|---|---|---|
| bge-reranker-v2-m3 | XLM-R (bge-m3), 568M | 8192 (thực tế dùng 512–1024) | Đang dùng. FP16 ổn. |
| bge-reranker-large | XLM-R-large, EN/ZH | 512 | 4/5 model trong ensemble của cả hai đội thắng là model này (chạy trên claim tiếng Anh). |
| bge-reranker-v2-gemma | Gemma-2B | — | Có thông số fine-tune LoRA (r32, lr 2e-4). Số MIRACL chỉ có dạng ảnh (chưa xác minh). |
| bge-reranker-v2-minicpm-layerwise | MiniCPM-2B, chọn được layer 8–40 | — | Card khuyến nghị bf16, nên FP16 trên T4 chưa xác minh. |
| Qwen3-Reranker-0.6B / 4B / 8B | Qwen3 decoder, điểm = P("yes") | 32K | 4B ở FP16 ≈ 8 GB trọng số; 8B ở FP16 ≈ 16 GB trọng số nên không vừa 1 T4 (ước lượng). |
| jina-reranker-v2-base-multilingual | 278M | — | Được cài bằng FlashAttention-2; chạy trên T4 thì chưa xác minh. Throughput gấp 15 lần bge-v2-m3 (theo Jina). |
| jina-reranker-m0 | 2.4B (đa phương thức) | — | Giấy phép cần kiểm tra (chưa xác minh). |
| jina-reranker-v3 | 0.6B, listwise (Qwen3-0.6B) | — | Giấy phép cần kiểm tra (chưa xác minh). |
| mxbai-rerank-base/large-v2 | Qwen2.5, 0.5B / 1.5B | 8K | Huấn luyện theo GRPO → contrastive → preference. Hỗ trợ hơn 100 ngôn ngữ. |
| gte-multilingual-reranker-base | 306M | 8192 | Có ví dụ chạy FP16. Hơn 70 ngôn ngữ. |

### 2.2 Benchmark do nhà phát triển công bố (Qwen3-Reranker card, rerank top-100 từ Qwen3-Embedding-0.6B)

| Model | Params | MTEB-R (en) | CMTEB-R | MMTEB-R | MLDR | FollowIR |
|---|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B (retriever) | 0.6B | 61.82 | 71.02 | 64.64 | 50.26 | 5.09 |
| jina-multilingual-reranker-v2-base | 0.3B | 58.22 | 63.37 | 63.73 | 39.66 | −0.68 |
| gte-multilingual-reranker-base | 0.3B | 59.51 | 74.08 | 59.44 | 66.33 | −1.64 |
| bge-reranker-v2-m3 | 0.6B | 57.03 | 72.16 | 58.36 | 59.51 | −0.01 |
| Qwen3-Reranker-0.6B | 0.6B | 65.80 | 71.31 | 66.36 | 67.28 | 5.41 |
| **Qwen3-Reranker-4B** | 4B | **69.76** | 75.94 | 72.74 | 69.97 | **14.84** |
| Qwen3-Reranker-8B | 8B | 69.02 | 77.45 | 72.94 | 70.19 | 8.05 |

Nhận xét: trên MMTEB-R, 8B chỉ hơn 4B 0.20 điểm, và về instruction-following (FollowIR) thì 4B còn tốt hơn. Card cũng cho biết instruction viết riêng cho tác vụ thường giúp thêm 1–5%, và khuyên viết instruction bằng tiếng Anh ngay cả khi dùng cho đa ngữ.

### 2.3 Benchmark độc lập hơn: jina-reranker-v3 paper (cùng ứng viên top-100 từ jina-embeddings-v3, nDCG@10)

| Model | Size | BEIR (13) | MIRACL | MKQA | TREC-COVID | SCIDOCS | Climate-FEVER | SciFact |
|---|---|---|---|---|---|---|---|---|
| jina-embeddings-v3 (first stage) | 0.5B | 55.81 | 58.90 | 65.63 | 77.81 | 19.91 | 42.33 | 72.40 |
| jina-reranker-v3 | 0.6B | 61.94 | 66.50 | 67.84 | 84.32 | 23.08 | 40.77 | 75.98 |
| jina-reranker-v2 | 0.3B | 57.06 | 63.65 | 67.90 | 80.53 | 20.03 | 37.17 | 76.50 |
| jina-reranker-m0 | 2.4B | 58.95 | 66.75 | 68.19 | 84.17 | 22.91 | 36.42 | 79.94 |
| bge-reranker-v2-m3 | 0.6B | 56.51 | **69.32** | 67.88 | 82.19 | 17.79 | 38.69 | 72.64 |
| mxbai-rerank-base-v2 | 0.5B | 58.40 | 55.32 | 64.24 | 82.75 | 18.09 | 42.93 | 77.76 |
| mxbai-rerank-large-v2 | 1.5B | 61.44 | 57.94 | 67.06 | 81.51 | 18.58 | 42.03 | 78.86 |
| Qwen3-Reranker-0.6B | 0.6B | 56.28 | 57.70 | 65.34 | 87.08 | 20.98 | 44.11 | 74.89 |
| **Qwen3-Reranker-4B** | 4B | 61.16 | 67.52 | – | **87.08** | **26.01** | **47.59** | 78.41 |

Lưu ý:
- Bảng này do Jina tự chạy. Ánh xạ tên cột của bảng per-dataset (TC/SD/CFV/SF) do người viết suy ra từ thứ tự cột BEIR; giá trị khớp với phạm vi thường thấy, nhưng vẫn cần đối chiếu PDF.
- Blog của Jina có ghi MKQA cho Qwen3-4B, còn arXiv v2 để "–", nên số liệu không nhất quán.
- MKQA là benchmark xuyên ngữ: query thuộc 25 ngôn ngữ không phải tiếng Anh, corpus là English Wikipedia (BGE-M3 paper). Đây là benchmark gần với bài toán AR/DE → EN của mình nhất. Trên MKQA các reranker gần như ngang nhau (67–68).
- Climate-FEVER (47.59) và SCIDOCS (26.01) là hai tập gần miền climate/khoa học nhất. Qwen3-Reranker-4B dẫn rõ ở cả hai. Điều này khớp với việc 4B cho thêm +0.017 Task 1 AR ở pipeline của mình.
- Qwen3-0.6B lại cao trên Climate-FEVER (44.11) nhưng làm hại pipeline của mình. Benchmark tổng quát không đảm bảo chuyển giao sang ClimateCheck, nên phải đo trên dev.

### 2.4 Benchmark từ Mixedbread (blog mxbai-rerank-v2, nDCG@10)

| Model | BEIR avg | Mr.TyDi (đa ngữ) | Latency/query (A100, NFCorpus) |
|---|---|---|---|
| mxbai-rerank-large-v2 | 57.49 | 29.79 | 0.89 s |
| mxbai-rerank-base-v2 | 55.57 | 28.56 | 0.67 s |
| bge-reranker-v2-gemma | 55.38 | 30.40 | 7.20 s |
| jina-reranker-v2-base-multilingual | 54.35 | — | — |
| bge-reranker-v2-m3 | 53.94 | 30.99 | 3.05 s |

Số latency chỉ có tính tương đối vì đo trên A100, không đo trên T4.

### 2.5 Listwise / setwise LLM reranker

| Phương pháp | Bằng chứng | Phù hợp với mình? |
|---|---|---|
| RankZephyr 7B (Zephyr-β/Mistral, cửa sổ 20, stride 10) | nDCG@10 DL19 0.7816, DL20 0.8159, TREC-COVID 0.8535 (SPLADE++ top-100). RankGPT-4 lần lượt là 0.7464 / 0.7076 / 0.8792. | Gần như chỉ tiếng Anh, phải chạy trên claim đã dịch. Trên CLEF xuyên ngữ, RankZephyr để ngôn ngữ gốc kém hơn bản dịch tài liệu (MAP 0.347 so với 0.367). Chạy 7B sliding window trên T4 rất chậm: 24 s cho 100 passage trên GPU của paper Rank-DistiLLM. |
| FIRST | Đọc logit token đầu tiên để ra cả thứ hạng, tăng tốc suy luận 50% (abstract). Số BEIR chưa xác minh. | Chỉ là kỹ thuật tăng tốc cho listwise; không ưu tiên. |
| Setwise (Zhuang et al., SIGIR 2024) | Giảm số lần gọi LLM và số token so với pairwise/listwise (abstract). Số liệu chưa xác minh. | Không ưu tiên. |
| RankGPT (GPT-4.1) trong ClimateCheck 2025 | Đội akiepura_jlam (hạng 2) dùng làm stage 3 trên top-20, đạt R@10 0.601, thấp hơn ensemble cross-encoder của Ant Bridge (0.665). | Bằng chứng trong miền cho thấy listwise LLM không thắng được ensemble cross-encoder fine-tune. |

### 2.6 Xuyên ngữ (query AR/DE, tài liệu EN)

- **Zuo et al. 2025** (CLEF 2003, có cặp EN-DE và DE-x; không có tiếng Ả Rập). Ví dụ EN-DE với retriever NV-Embed-v2:
  - RankZephyr: 0.444 khi để ngôn ngữ gốc (OG), 0.472 khi dịch tài liệu (DT).
  - RankGPT-4.1: 0.506 (OG), 0.517 (DT).
  - Trung bình 9 cặp: RankGPT-4.1 OG 0.440 so với DT 0.443.
  - Kết luận của tác giả: lợi ích của việc dịch giảm khi reranker mạnh hơn, và khi không có MT thì các reranker SOTA "fall severely short" trong CLIR.
- **Adeyemi et al. 2024** (CIRAL, EN ↔ 4 ngôn ngữ châu Phi): rerank hoàn toàn bằng tiếng Anh (dịch tài liệu) cho kết quả tốt nhất. Cross-lingual tốt hơn rerank bằng ngôn ngữ ít tài nguyên.
- **mMARCO:** reranker đa ngữ fine-tune trên MS MARCO bản dịch tốt hơn reranker chỉ fine-tune trên bản tiếng Anh khi đánh giá zero-shot trên Mr.TyDi. Chất lượng dịch tương quan dương với hiệu quả retrieval. Đây là căn cứ cho translate-train.
- Hàm ý cho mình: tiếng Ả Rập Levantine là phương ngữ, MT có thể kém hơn tiếng Đức. Nên giữ hai view (gốc + EN) và để fusion học trọng số theo ngôn ngữ.

### 2.7 Lượng tử hóa để chạy 8B trên T4

| Bằng chứng | Kết quả |
|---|---|
| Marchisio et al. 2024 (Findings EMNLP) | Các ngôn ngữ không dùng chữ Latin bị hại nhiều nhất. Ở model 103B, ngôn ngữ chữ Latin chỉ giảm −0.7% so với FP16, còn chữ không Latin giảm nhiều hơn. Thiệt hại thực tế (theo người đánh giá) lớn hơn những gì metric tự động cho thấy. |
| Qwen3 quantization study (arXiv 2505.02214) | Theo abstract: hiệu năng giữ được ở bit-width vừa phải, suy giảm rõ ở bit cực thấp. Số chi tiết cho 4/8-bit chưa xác minh. |
| Qwen3-Embedding-8B AWQ (cộng đồng) | SciFact nDCG@10 từ 0.787 (BF16) xuống 0.777 (AWQ). Đây là embedding chứ không phải reranker, thiết lập nhỏ, chưa xác minh độc lập. |
| bitsandbytes int8 trên Kaggle T4 (blog) | Chậm hơn FP16 khoảng 2.5 lần, VRAM đỉnh còn tăng 44–63%. Chỉ là một nguồn blog, cần tự đo. |
| Qwen3-Reranker-8B bnb-4bit (HF cộng đồng) | Có checkpoint nhưng không có số đánh giá. |

Kết luận: với 2×T4 và lợi ích 8B so với 4B gần như bằng 0 trên MMTEB-R, **không nên** đầu tư vào 8B lượng tử hóa. Nếu bắt buộc thử thì nên shard FP16 qua 2 GPU (`device_map="auto"`, khoảng 8 GB mỗi GPU) thay vì dùng 4-bit, vì tiếng Ả Rập nhạy với lượng tử hóa. Cách shard này làm throughput giảm khoảng một nửa vì không còn chạy song song được (ước lượng).

---

## 3. Chủ đề 2: Fine-tune reranker với khoảng 1.5k–6k cặp có nhãn

### 3.1 Bằng chứng trong miền: hai đội thắng ClimateCheck

| | Ant Bridge 2025 (hạng 1) | ClimateSense 2026 (hạng 1 Task 1.1) |
|---|---|---|
| Ứng viên | BM25 top-5,000 | BM25 top-5,000 → mỗi model giữ top-500 |
| Model | 4× bge-reranker-large + 1× bge-reranker-v2-m3, fine-tune toàn bộ | Giống Ant Bridge (batch 8/16, margin 0.20/0.25, lr 1e-5) |
| Negative | Mỗi positive đi với 10 random + 5 hard. Hard negative: BM25 top-1000 → bge-reranker gốc chấm lại → bỏ positive → lấy top-500 làm pool rồi sample | Như Ant Bridge, mining bằng bge-reranker-large |
| Loss / epoch | MarginRankingLoss (triplet) | MarginRankingLoss, 1 epoch, max_len 512, chọn checkpoint theo triplet accuracy trên 15% claim held-out (chia stratified) |
| Fusion | RRF Σ 1/(k + r) (không công bố k) | RRF k = 6 |
| Kết quả test | R@2 0.218, R@5 0.451, R@10 0.665, Bpref 0.495 → 0.457 | R@2 0.221, R@5 0.443, Bpref 0.489 → 0.466 (metric 2026 không có R@10) |

Những điểm khác với pipeline hiện tại của mình:
- Hai đội fine-tune toàn bộ, mình chỉ fine-tune 2 layer cuối.
- Hai đội có random negative và hard negative, mình chỉ có NEI.
- Hai đội dùng ensemble 5 model, mình dùng 1.
- Hai đội có tới 5,000 ứng viên, mình có 280. Đổi lại, mình có dense/hybrid retriever.

Lưu ý thêm: overview 2026 có nhận xét "implementation and training matter more than data volume". ClimateSense có nhiều dữ liệu hơn nhưng vẫn thấp hơn Ant Bridge khi chạy trên cùng test set (0.466 so với 0.473).

### 3.2 Hard-negative mining và rủi ro false negative

| Nguồn | Phương pháp | Số liệu |
|---|---|---|
| NV-Retriever (Moreira et al. 2024) | Mining có tính đến positive: chỉ giữ negative có điểm < 95% điểm positive (TopK-PercPos), teacher là e5-mistral-7b | NDCG@10 trung bình (NQ, HotpotQA, FiQA): Naive top-K 0.5407; top-K shifted N=10 0.5695; TopK-Abs(0.7) 0.5759; TopK-MarginPos(0.05) 0.5835; **TopK-PercPos(95%) 0.5856**. Tỉ lệ false negative của Naive top-K là 38.8% (NQ) và 47% (StackExchange); các phương pháp positive-aware giảm 57% / 50%. |
| RocketQA (Qu et al. 2021) | Khử nhiễu hard negative bằng cross-encoder: chỉ giữ hard negative có điểm < 0.1; cặp có điểm > 0.9 thì dùng làm positive cho augmentation | MRR@10 MS MARCO: cross-batch 33.32; hard negative không khử nhiễu **26.03**; có khử nhiễu **36.38**; thêm augmentation 37.02. Khi kiểm tra tay, khoảng 70% passage top chưa gán nhãn thực ra là positive hoặc rất liên quan. |
| SciFact-Open (Wadden et al. 2022) | Dùng pooling trên khoảng 500K abstract | Hệ thống phát triển trên corpus nhỏ giảm ít nhất 15 F1. Pool chưa đầy đủ là vấn đề thực tế. |
| Sentence-Transformers v4 (Aarsen 2025) | `mine_hard_negatives` có các tham số `range_min/range_max/max_score/margin` | Tác giả cảnh báo chỉ dùng hard negative có thể hại; nên trộn thêm random negative. Kết quả ví dụ trên GooAQ: ModernBERT-base fine-tune đạt 77.14, cao hơn bge-reranker-v2-m3 (73.56) trên top-30. |

Hàm ý: corpus ClimateCheck có rất nhiều tài liệu unjudged gần chủ đề, nên hard negative top-1 của một reranker mạnh rất có thể là positive chưa được đánh giá. Nên làm như sau:
- (a) dùng ngưỡng tương đối so với điểm positive (95%), hoặc bỏ qua top-N đầu (shift N);
- (b) dùng Qwen3-Reranker-4B làm bộ lọc: bỏ ứng viên có P(yes) cao;
- (c) giữ NEI làm hard negative "chắc chắn", vì đây là negative đã được người đánh giá.

### 3.3 Fine-tune toàn bộ, một phần hay LoRA

- Không tìm được nghiên cứu nào so sánh trực tiếp ba cách này trên cross-encoder với khoảng 3k cặp và đo bằng nDCG.
- Hai đội thắng ClimateCheck fine-tune toàn bộ, 1 epoch, lr 1e-5. Đây là bằng chứng thực nghiệm gần nhất và trùng cỡ dữ liệu: khoảng 3,023 cặp train năm 2026.
- Có một paper e-commerce cho thấy LoRA (khoảng 1% tham số) ngang hoặc nhỉnh hơn full fine-tune; chưa xác minh chi tiết.
- Với LLM reranker (Qwen3-Reranker), cách khả thi trên T4 là LoRA.
  - Một paper code search (arXiv 2605.04615) dùng LoRA r = α = 16 trên mọi linear, 2 epoch, lr 1e-5, rồi lấy trung bình 2 seed. Chi tiết chưa xác minh trực tiếp.
  - ms-swift hỗ trợ loss pointwise BCE và listwise CE cho Qwen3-Reranker, với điểm = logit("yes") − logit("no").
  - Rủi ro: Qwen3 được huấn luyện ở bf16, còn T4 chỉ có FP16, nên dễ overflow hoặc NaN khi train. Cần GradScaler và có thể phải giữ LoRA ở FP32.

### 3.4 Distillation từ LLM reranker sang cross-encoder nhỏ

Rank-DistiLLM (Schlatt et al., ECIR 2025), đo nDCG@10:

| Model | DL19 / DL20 (BM25) | DL19 / DL20 (ColBERTv2) | TIREx (OOD) |
|---|---|---|---|
| RankZephyr (teacher) | 0.719 / 0.720 | 0.749 / 0.798 | 0.320 |
| monoELECTRA-Base (nhãn MS MARCO) | 0.687 / 0.698 | 0.739 / 0.760 | 0.267 |
| monoELECTRA-Base (distill) | 0.720 / 0.711 | 0.768 / 0.770 | 0.309 |
| monoELECTRA-Large (distill) | 0.733 / 0.727 | 0.765 / 0.799 | 0.318 |

- RankNet (pairwise) tốt hơn ADR-MSE (listwise) khoảng 0.001–0.002, nên listwise là "(currently) unnecessary".
- First-stage dùng để tạo dữ liệu distill quan trọng nhất: ColBERTv2 tốt hơn BM25.
- Hiệu quả đạt đỉnh khi có khoảng 50 mẫu/query. Paper dùng 10k query; mình chỉ có khoảng 1.5k claim (cả hai ngôn ngữ), cộng thêm view dịch.
- Về tốc độ, với 100 passage: monoELECTRA-Large mất 0.215 s, RankZephyr mất 24 s.

### 3.5 Loss pointwise, pairwise, listwise

- LCE (Gao et al. 2021): softmax trên một nhóm gồm 1 positive và nhiều hard negative lấy từ chính first-stage. Pradeep et al. 2022 thấy LCE tốt hơn CE và hinge trên MS MARCO.
- Rank-DistiLLM: listwise không vượt được RankNet khi distill.
- Hai đội ClimateCheck dùng margin (pairwise) và thắng.
- Kết luận: loss không phải đòn bẩy chính. Chất lượng negative và ensemble quan trọng hơn. Một lựa chọn rẻ để thử là LCE hoặc InfoNCE theo nhóm (1 positive + 15 negative), vì nó tận dụng NEI và hard negative trong cùng một nhóm.

### 3.6 Augment bằng dữ liệu train đã dịch và ensemble

- **Translate-train:** mMARCO (mục 2.6) là căn cứ. Với mình, mỗi cặp train có thể sinh hai mẫu: (claim gốc, abstract) và (claim EN, abstract). Như vậy dữ liệu train tăng gấp đôi và khớp với hai view lúc suy luận.
- **Ensemble theo seed/fold:** bằng chứng trực tiếp là hai đội thắng ClimateCheck (5 model khác nhau về hyperparameter/shuffle, gộp bằng RRF). ClimateSense tự nhận hạn chế là 4/5 model dùng chung kiến trúc nên ensemble kém đa dạng. Không tìm được ablation công bố về mức lợi ích của từng thành viên (chưa xác minh).

---

## 4. Chủ đề 3: Fusion và hiệu chỉnh điểm giữa các reranker

| Phương pháp | Bằng chứng | Ghi chú |
|---|---|---|
| RRF (Cormack et al. 2009), Σ 1/(k + r), k mặc định 60 | Phương pháp chuẩn và bền. Hai đội thắng ClimateCheck đều dùng (ClimateSense k = 6). | Bruch et al. 2023 thấy RRF **nhạy với tham số**, trái với các nghiên cứu trước. |
| Convex combination (CC) của điểm đã chuẩn hóa | Bruch et al. 2023 (TOIS): CC thắng RRF cả in-domain lẫn out-of-domain; chỉ cần ít mẫu để tune một tham số; ít phụ thuộc vào cách chuẩn hóa | Với 3–4 ranker, nên dùng min-max hoặc z-score theo từng claim. |
| Trọng số thích ứng theo query (DAT, Hsu et al. 2025) | LLM chấm top-1 của mỗi retriever rồi đặt α cho từng query; hơn hybrid trọng số cố định tới 7.5% P@1 trên query khó (theo tóm tắt, chưa xác minh bảng) | Phiên bản rẻ cho mình: tách trọng số theo **ngôn ngữ** (AR/DE), vì Qwen-4B giúp AR. |
| LTR (LightGBM LambdaMART) trên đặc trưng của nhiều ranker | Không tìm được bằng chứng công bố trên tập nhỏ khoảng 1.5k query (chưa xác minh) | Bắt buộc dùng OOF score (cross-fit theo claim) để tránh leakage. Ít đặc trưng (khoảng 10–15), cây nông, early stopping trên fold. Rủi ro overfit cao. Chỉ nên thử sau khi CC/RRF đã được tune. |

---

## 5. Chủ đề 4: Tối ưu Recall@k và B-pref

### 5.1 Định nghĩa B-pref (trec_eval 8.0+, theo phụ lục TREC 16)

bpref = (1/R) · Σ_{r ∈ relevant đã retrieve} ( 1 − |n xếp trên r| / min(R, N) )

- R là số tài liệu relevant đã được đánh giá. Với ClimateCheck, đó là các cặp Supports/Refutes của claim.
- N là số tài liệu đã được đánh giá là không relevant, tức các cặp NEI của claim. n chỉ tính trong "R tài liệu không relevant đã retrieve đầu tiên".
- "Based on the relative ranks of judged documents only": **tài liệu unjudged bị bỏ qua hoàn toàn**.
- Bpref tương quan cao với MAP khi bộ đánh giá đầy đủ, và giữ được thứ hạng hệ thống khi đánh giá không đầy đủ (Buckley & Voorhees 2004).
- Sakai 2007 ("Alternatives to bpref") cho rằng áp AP/Q/nDCG lên *condensed list* (danh sách đã bỏ tài liệu unjudged) là giải pháp đơn giản và tốt hơn bpref. Các bài sau của Sakai bổ sung rằng condensed list hiệu quả khi dữ liệu rất thiếu nhưng không bị thiên lệch, còn khi có thiên lệch pooling thì không hẳn hơn.

### 5.2 Hệ quả trực tiếp cho ClimateCheck (top-10)

1. **Bpref ≤ Recall@10.** Mỗi số hạng ≤ 1 và chỉ cộng trên tài liệu relevant nằm trong top-10. Chênh lệch R@10 − Bpref đúng bằng mức phạt do NEI xếp trên relevant.
   - Ant Bridge 2025: 0.665 − 0.495 = 0.170.
   - akiepura: 0.601 − 0.482 = 0.119.
   - EFC: 0.574 − 0.450 = 0.124.
2. **Tài liệu unjudged xếp trên relevant không bị phạt Bpref**, nhưng nó chiếm chỗ trong top-k nên làm giảm R@k.
3. **Tài liệu NEI (đã được đánh giá) bị phạt nặng.** Khi min(R, N) nhỏ, ví dụ R = 2 và N = 1, chỉ một NEI xếp trên một relevant là xóa trắng đóng góp của relevant đó.
4. Vì vậy, đòn bẩy Bpref tốt nhất là **phân biệt evidentiary với NEI** ở các vị trí đầu. Pipeline của mình train reranker với NEI làm negative là đúng hướng. Bước tiếp theo nên là sắp xếp lại top-10 theo P(evidentiary) từ verifier: R@10 không đổi, còn Bpref, R@2 và R@5 có thể tăng.
5. **Chiến lược "chọn tài liệu trông như đã được đánh giá" có hai mặt.** Pool đánh giá năm 2025 được tạo bằng BM25 + cross-encoder MS MARCO cộng pooling từ 6 model, và được bổ sung lặp từ submission (overview 2025 thừa nhận điều này gây thiên lệch có lợi cho đội nộp sớm). Tài liệu giống kiểu của pool thì nhiều khả năng đã được đánh giá: có thể là relevant (được cộng R@k) hoặc NEI (bị trừ Bpref). Tài liệu ngoài pool thì không được cộng gì.
   - Overview 2026 cho thấy đội ytsoneva đứng cuối theo metric chính thức nhưng có Ev²R cao nhất (0.672), vì đội này chủ yếu retrieve tài liệu unjudged.
   - Kết luận: **không nên** cố tình đa dạng hóa ra khỏi pool. Đa dạng hóa có lợi cho người dùng nhưng bị metric phạt qua R@k.
6. **Nộp đủ 10 tài liệu.** ClimateSense ghi nhận nộp 10 thay vì 5 giúp tăng điểm.
7. **Near-duplicate:** corpus gộp từ OpenAlex và S2ORC nên có thể có bản trùng (chưa xác minh). Nếu bản trùng là unjudged thì nó chiếm chỗ vô ích. Có thể dedup theo DOI/tiêu đề, nhưng chỉ làm khi đã kiểm tra trên dev rằng bản trùng không được đánh giá riêng.

---

## 6. Chủ đề 5: Scientific claim verification

### 6.1 Leaderboard và số liệu tham chiếu

| Benchmark | Hệ thống | Kết quả |
|---|---|---|
| SciFact test (open, abstract-level label-only F1 / sentence F1) | MultiVerS (Longformer-large) | **72.5** / 67.2 |
| | ParagraphJoint | 69.1 / 60.9 |
| | VERT5ERINI | 68.2 / 63.4 |
| | ARSJoint | khoảng 68.1 theo bảng của BEVERS; ánh xạ tên chưa xác minh |
| SciFact zero-shot / few-shot (45 claim) | MultiVerS | 46.7 / 63.3 (abstract F1) |
| SciFact-Open (khoảng 500K abstract) | Các hệ thống SOTA năm 2022 | Giảm ít nhất 15 F1 so với SciFact gốc |
| Check-COVID (1,504 claim tin tức, evidence từ CORD-19) | Hệ thống chuyên fact-checking / GPT-3.5 | F1 76.99 / 69.90 (theo tóm tắt, chưa xác minh bảng gốc) |
| CLIMATE-FEVER (1,535 claim, 7,675 cặp claim–evidence) | ALBERT train trên FEVER (baseline) | Label accuracy 38.78%, weighted F1 32.85% (cùng pipeline đạt 77.7% trên FEVER dev) |
| SciFact + CliniFact (2,035 claim, top-5 câu hybrid) | Qwen3-8B / Llama-3.1-8B / Mistral-7B / DeBERTa-v3-base-mnli-fever-anli | Macro-F1 **0.794** / 0.720 / 0.639 / **0.316**. Rule "chỉ gán S/R khi LLM và NLI đồng ý, còn lại là NEI" làm **giảm** macro-F1 (Qwen3: 0.739). |
| SciFact / HealthVer (QLoRA, 1,008 mẫu train) | Mistral-7B QLoRA so với GPT-4o / GPT-5 zero-shot | Theo abstract: vượt cả hai, tới +12% F1. Bài cũng chỉ ra SciFact có một artifact cấu trúc làm phồng điểm in-domain. Số cụ thể chưa xác minh. |
| ClimateCheck 2025 Subtask II (weighted F1) | Ant Bridge (Gemini 2.5 Pro, ép ≥30% NEI) / akiepura (GPT-4.1, 2 bước) / EFC (Qwen3-14B) / baseline | 0.725 / 0.696 / 0.717 / 0.631. DeBERTa-v3-large fine-tune của EFC đạt tổng 1.257 so với 1.291 của Qwen3-14B, runtime bằng khoảng 0.0026 lần. |
| ClimateCheck 2026 Task 1.2 (weighted F1) | ClimateSense (gpt-oss-120b zero-shot) / baseline (DeBERTa NLI fine-tune trên 6 tập) | 0.740 / 0.679. DeBERTa-v3-large fine-tune của ClimateSense kém gpt-oss-120b trên validation. |

### 6.2 NLI encoder

| Model | Số liệu |
|---|---|
| DeBERTa-v3-large-mnli-fever-anli-ling-wanli | MNLI-m 0.912, ANLI-all 0.702, ANLI-r3 0.64, WANLI 0.77, LingNLI 0.87. Train 4 epoch, lr 5e-6, fp16; train lâu hơn thì kém đi. |
| mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 | XNLI: en 0.871, **de 0.824**, **ar 0.794**. Có khoảng 10% cặp xuyên ngữ (hypothesis EN, premise ngôn ngữ khác, và ngược lại). |
| Translate-test (Artetxe et al. 2023) | Dịch về tiếng Anh tốt hơn nhiều so với những gì các nghiên cứu trước giả định, nếu MT đủ mạnh và giảm được lệch giữa dữ liệu train và văn bản dịch. |

Hàm ý: DeBERTa-v3-base với 2 layer cuối như hiện nay là cấu hình yếu nhất trong số các phương án đã được công bố. Nâng lên v3-large và fine-tune toàn bộ trên claim đã dịch sang tiếng Anh có căn cứ (EFC 2025).

### 6.3 LLM verification: các bài học thực tế

- **Thiên lệch nhãn:** Ant Bridge ghi nhận khi đưa từng cặp riêng lẻ thì xác suất model trả lời NEI dưới 1%. Họ phải batch khoảng 50 cặp và ép tỉ lệ NEI ≥ 30%.
  - Trong overview 2026, lỗi phổ biến là đoán "Supports" cho mẫu NEI hoặc Refutes. Refutes có độ chính xác thấp nhất.
  - Phân phối train 2026: Supports 46.3%, NEI 38.8%, Refutes 14.9%.
- **Prompt 2 bước** (akiepura 2025): hỏi trước "abstract có evidentiary không", rồi mới hỏi support hay refute.
- **Prompt "strict NLI"** (ClimateSense): chỉ dựa vào abstract; "Topic similarity alone does NOT imply support"; "Absence of evidence is NOT refutation"; không chắc thì mặc định NEI; output dạng JSON với guided decoding.
- **Với macro-F1** (metric của mình, khác weighted-F1 của 2025/2026), lớp Refutes hiếm nhưng có trọng số ngang các lớp khác. Vì vậy nên hiệu chỉnh ngưỡng hoặc prior để tối đa macro-F1 trên dev, thay vì argmax.

### 6.4 Chọn rationale / câu evidence

- MultiVerS: dùng toàn bộ abstract và multitask (nhãn + rationale) nên học được từ dữ liệu chỉ có nhãn cấp tài liệu. Đạt 72.5 so với 69.1 của ParagraphJoint.
- Pipeline của mình đã dùng toàn bộ abstract cộng cửa sổ evidence. Không có bằng chứng mới cho thấy cần thêm bước chọn câu riêng khi dùng LLM có ngữ cảnh dài. Abstract thường dưới 512 token, ClimateSense chỉ cắt ở 4,000 ký tự.

---

## 7. Đề xuất áp dụng cho hệ thống của chúng ta

Quy ước đo trên dev:
- **T1-proxy** = mean(R@2, R@5, R@10, Bpref), tính theo từng ngôn ngữ trên CV chia theo claim. Relevant là Supports/Refutes, judged-nonrelevant là NEI. Báo cáo thêm **R@10 − Bpref** để thấy mức phạt NEI.
- **T2-e2e** = macro-F1 trên top-10 dự đoán, chỉ tính các cặp đã được đánh giá.

Theo `CLAUDE.md`, mọi thay đổi chạy trên `notebooks/archive/climatecheck-2027-ablation.ipynb`, chọn tham số trên dev, không dùng điểm Codabench. Trạng thái của mọi đề xuất dưới đây là **đề xuất**.

### Đ1. Sắp xếp lại top-10 theo P(evidentiary) để tăng Bpref — ưu tiên **P0** (rẻ nhất)
- **Căn cứ:** định nghĩa bpref ở mục 5.1. Gap R@10 − Bpref của các đội top 2025 là 0.12–0.17.
- **Thay đổi:** sau khi chốt top-10 (giữ nguyên tập top-10 để không đổi R@10), sắp lại thứ tự theo `α·rank_fused + (1−α)·rank(P_S + P_R)`, trong đó P_S, P_R lấy từ verifier. Phương án mạnh hơn là đổi những cặp NEI rất tự tin ở vị trí 8–10 lấy ứng viên 11–15 có P(evidentiary) cao. Chọn α và ngưỡng trên dev.
- **Chi phí:** gần như 0, vì đã có điểm DeBERTa trên top-30.
- **Rủi ro:** verifier sai, nhất là với AR. Nếu cho đổi tài liệu ra khỏi top-10 thì R@10 có thể giảm.
- **Đo:** T1-proxy, từng thành phần Bpref, R@2, R@5, và gap R@10 − Bpref.

### Đ2. Huấn luyện lại bge-reranker-v2-m3 theo công thức của đội thắng — **P0**
- **Căn cứ:** Ant Bridge 2025 và ClimateSense 2026 (mục 3.1).
- **Thay đổi:**
  - Fine-tune **toàn bộ** model, 1–2 epoch, lr 1e-5, AMP FP16 + GradScaler, max_len 512.
  - Mỗi positive (S/R) đi với **10 random + 5 hard negative**, và **luôn kèm NEI** của claim đó làm hard negative.
  - Hard negative mining từ 280 ứng viên hiện có: bỏ positive; bỏ ứng viên có điểm ≥ 95% điểm positive (NV-Retriever) **hoặc** có P(yes) của Qwen3-4B ≥ ngưỡng (kiểu RocketQA); sample trong khoảng rank 10–200.
  - Mỗi cặp train sinh 2 mẫu (claim gốc + claim EN).
  - Loss: MarginRankingLoss (margin 0.2) để giống đội thắng. Thêm một biến thể LCE với nhóm 1+15.
- **Chi phí (ước lượng):** 568M tham số × (trọng số + grad + 2 trạng thái Adam ở FP32) ≈ 9 GB, cộng activation ở len 512 với batch 8 và gradient checkpointing. Vừa 1 T4. Số triplet khoảng 3k positive × 15 × 2 view ≈ 90k cho 1 epoch. Throughput chưa đo, cần chạy thử 500 bước để ước lượng. Hai GPU train song song được 2 fold.
- **Rủi ro:** overfit khi chỉ có khoảng 780 claim/ngôn ngữ; false negative trong hard negative; FP16 overflow.
- **Đo:** T1-proxy trên CV chia theo claim; so riêng "2 layer cuối, chỉ NEI" với "full, rand + hard + NEI".

### Đ3. Ensemble 3–5 cross-encoder theo fold/seed, gộp bằng RRF k nhỏ — **P1**
- **Căn cứ:** cả hai đội thắng (5 model, ClimateSense dùng RRF k = 6).
- **Thay đổi:** K-fold theo claim (K = 5) cho ra 5 model kèm điểm OOF. Dùng điểm OOF cho Đ5. Tăng đa dạng kiến trúc:
  - bge-reranker-v2-m3 trên cả hai view;
  - bge-reranker-large chỉ trên view EN (model này chỉ hỗ trợ EN/ZH);
  - có thể thêm mxbai-rerank-base-v2 hoặc gte-multilingual-reranker-base. Các model này chưa được thử trên T4 và cần kiểm tra giấy phép.
- **Chi phí:** chi phí suy luận nhân 5 trên 280 ứng viên × 2 view. Model cỡ 568M ở FP16 thì rẻ (ước lượng dưới 1 giờ cho toàn bộ test trên 2 T4; chưa đo). Chi phí train là 5 lần Đ2.
- **Rủi ro:** tốn thời gian session (9 giờ); lợi ích có thể giảm dần khi thêm thành viên.
- **Đo:** T1-proxy so với model đơn; báo cáo lợi ích biên khi thêm từng thành viên.

### Đ4. Distill Qwen3-Reranker-4B vào cross-encoder — **P1**
- **Căn cứ:** Rank-DistiLLM (student ngang hoặc hơn teacher; RankNet là đủ; nhanh hơn khoảng 100 lần). Qwen3-4B đã cho +0.017 trên AR.
- **Thay đổi:** chấm Qwen3-4B trên top-100 của mỗi claim train (cả hai view). Loss = loss gold (margin/BCE) + λ·RankNet theo thứ tự của Qwen3-4B trên các cặp unjudged. Qwen3-4B đóng vai trò cung cấp nhãn mềm cho tài liệu unjudged, đồng thời giúp lọc false negative (gộp với Đ2).
- **Chi phí (ước lượng, chưa đo):** khoảng 1.5k claim × 100 × 2 view = 300k cặp. Với Qwen3-4B FP16, len 512, có thể vào khoảng 20–40 cặp/s mỗi T4, tức khoảng 1–2 giờ trên 2 T4. Kết quả cache lại để dùng chung cho Đ2, Đ3, Đ5.
- **Rủi ro:** student học theo lỗi của teacher; leakage nếu chấm teacher trên claim dev rồi dùng làm nhãn train (phải cross-fit theo fold).
- **Đo:** T1-proxy của student, có và không có loss distill. So thêm với pipeline có Qwen3-4B online.

### Đ5. Fusion có tune: CC chuẩn hóa so với RRF, trọng số theo ngôn ngữ, rồi mới thử LambdaMART — **P1**
- **Căn cứ:** Bruch et al. 2023 (CC thắng RRF, ít mẫu, RRF nhạy tham số). Kết quả hiện có: Qwen3-4B giúp AR nhưng chưa chắc giúp DE.
- **Thay đổi:**
  - Thay `w = 0.35, k = 20` cố định bằng grid search (w, k) **riêng cho AR và DE** trên điểm OOF.
  - Thử CC trên z-score theo từng claim.
  - Nếu còn thời gian: LightGBM `lambdarank` dùng các đặc trưng điểm và rank của từng ranker, hai view, P(S/R/NEI) của verifier, rank BM25/dense. Huấn luyện bằng cross-fit theo claim, cây nông (num_leaves ≤ 15), có early stopping.
- **Chi phí:** chỉ tốn CPU.
- **Rủi ro:** overfit dev (khoảng 780 claim/ngôn ngữ). Cần nested CV hoặc giữ riêng một fold "holdout cuối".
- **Đo:** T1-proxy; độ lệch giữa các fold để đánh giá độ ổn định.

### Đ6. Instruction riêng cho Qwen3-Reranker-4B và thử LoRA — **P2**
- **Căn cứ:** card Qwen3 (instruction tăng 1–5%, nên viết bằng tiếng Anh). 4B ≈ 8B trên MMTEB-R.
- **Thay đổi:**
  - (a) Instruction bằng tiếng Anh, ví dụ "Given a social-media claim about climate, retrieve scientific abstracts that provide evidence supporting or refuting the claim". Thử chấm cả view EN; hiện mới chấm claim gốc.
  - (b) LoRA r16 trên q/k/v/o, lr 1e-5, 1–2 epoch, loss BCE trên yes/no, negative như ở Đ2.
- **Chi phí (ước lượng):** (a) không tốn thêm gì. (b) 8 GB trọng số FP16 + LoRA + activation ở len 768 với batch 1–2 + gradient checkpointing, sát 16 GB. Train chậm.
- **Rủi ro:** train FP16 cho model gốc bf16 dễ ra NaN; overfit.
- **Đo:** T1-proxy theo ngôn ngữ, đo với cả trọng số fusion mới (Đ5).

### Đ7. Không đầu tư Qwen3-Reranker-8B lượng tử hóa — **P3 / bỏ qua**
- **Căn cứ:** MMTEB-R 72.94 so với 72.74; lượng tử hóa hại ngôn ngữ không dùng chữ Latin (Marchisio et al. 2024); bnb int8 chậm hơn FP16 trên T4 (blog).
- **Nếu vẫn muốn thử:** shard FP16 qua 2 GPU, chỉ trên top-30. Đo T1-proxy cho AR.

### Đ8. Verifier: nâng NLI và hiệu chỉnh cho macro-F1 — **P0 (hiệu chỉnh) / P1 (nâng model)**
- **Căn cứ:** EFC 2025 (DeBERTa-v3-large fine-tune bám sát Qwen3-14B); thẻ MoritzLaurer large (ANLI 0.702); translate-test (Artetxe et al. 2023). Macro-F1 cần lớp Refutes được nhận diện tốt.
- **Thay đổi:**
  - (a) **P0:** hiệu chỉnh xác suất DeBERTa hiện tại bằng vector bias theo lớp, tối ưu macro-F1 trên OOF. Chi phí bằng 0.
  - (b) **P1:** thay bằng `DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, fine-tune toàn bộ trên claim EN (translate-test) kèm claim gốc nếu dùng mDeBERTa. Dùng label smoothing 0.1 (như ClimateSense), chọn checkpoint theo **min per-class recall**, có class weight cho Refutes.
- **Chi phí (ước lượng):** model 435M, full FT FP16, len 512, batch 8 + gradient checkpointing, vừa 1 T4. Khoảng 6k cặp × 3 epoch, dự kiến dưới 1 giờ (chưa đo).
- **Rủi ro:** MT của tiếng Ả Rập Levantine kém thì translate-test bị hại; nên giữ mDeBERTa trên claim gốc làm thành viên ensemble.
- **Đo:** macro-F1 trên các cặp đã đánh giá (judged), T2-e2e, F1 từng lớp (nhất là Refutes).

### Đ9. LLM verifier mở (Qwen3-8B/14B) chạy cục bộ trên 2×T4 — **P1**
- **Căn cứ:** Qwen3-8B macro-F1 0.794 so với NLI 0.316 (arXiv 2611.03093); Qwen3-14B là cấu hình nộp của EFC; gpt-oss-120b thắng DeBERTa (ClimateSense).
- **Thay đổi:**
  - Prompt "strict NLI" kiểu ClimateSense cộng hai bước (evidentiary rồi S/R).
  - **Không dùng argmax trên text sinh ra.** Thay vào đó lấy logit của 3 token nhãn, sau đó hiệu chỉnh prior và ngưỡng trên dev để có tỉ lệ NEI và Refutes hợp lý (Ant Bridge: dưới 1% NEI khi đưa từng cặp).
  - Stacking xác suất LLM + DeBERTa bằng logistic regression trên OOF. Không dùng rule "đồng ý mới gán S/R", vì rule này làm giảm macro-F1 trong arXiv 2611.03093.
  - Chỉ chạy trên top-10 (khoảng 10 × số claim test).
- **Chi phí (ước lượng):** Qwen3-8B FP16 khoảng 16 GB nên phải shard qua 2 T4. Một lựa chọn khác là Qwen3-14B AWQ 4-bit (khoảng 9–10 GB) trên 1 T4, chạy bằng vLLM; hỗ trợ của vLLM cho AWQ trên Turing cần kiểm tra. Chế độ suy nghĩ (thinking) làm chi phí tăng mạnh: ahilbert 2026 báo suy luận có reasoning tốn khoảng 25 lần năng lượng.
- **Rủi ro:** tiếng Ả Rập Levantine ở model lượng tử hóa; thời gian session; thiên lệch về Supports.
- **Đo:** macro-F1 trên các cặp đã đánh giá + T2-e2e; F1 từng lớp; tỉ lệ nhãn dự đoán so với phân phối train.

### Đ10. QLoRA fine-tune LLM làm classifier — **P2**
- **Căn cứ:** Mistral-7B QLoRA với 1,008 mẫu vượt GPT-4o/GPT-5 trên SciFact/HealthVer (abstract của arXiv 2606.12854; số chi tiết chưa xác minh; có cảnh báo về artifact của SciFact).
- **Thay đổi:** QLoRA trên Qwen3-8B (4-bit nf4, LoRA r16), khoảng 6k cặp (gốc + EN), 1–2 epoch, đầu ra 3 token nhãn.
- **Chi phí (ước lượng):** khoảng 6–8 GB VRAM ở len 768; train hết vài giờ trên T4. Chưa đo.
- **Rủi ro:** FP16 không ổn định; overfit; lượng tử hóa hại tiếng Ả Rập.
- **Đo:** như Đ9. Chỉ làm khi Đ8 và Đ9 đã có số.

### Bảng tóm tắt ưu tiên

| # | Đề xuất | Ưu tiên | Chi phí GPU | Metric chính |
|---|---|---|---|---|
| Đ1 | Sắp lại top-10 theo P(evidentiary) | P0 | ~0 | Bpref, R@2, R@5 |
| Đ8a | Hiệu chỉnh verifier cho macro-F1 | P0 | ~0 | T2-e2e |
| Đ2 | Full FT bge-v2-m3 + rand/hard/NEI negative + translate-train | P0 | Thấp–vừa | T1-proxy |
| Đ3 | Ensemble 5 fold, RRF k nhỏ | P1 | Vừa | T1-proxy |
| Đ5 | Tune fusion theo ngôn ngữ / CC / LTR | P1 | CPU | T1-proxy |
| Đ4 | Distill Qwen3-4B → cross-encoder | P1 | Vừa (chấm 1 lần) | T1-proxy |
| Đ8b | DeBERTa-v3-large full FT (translate-test) | P1 | Thấp | T2-e2e |
| Đ9 | Qwen3-8B/14B verifier + hiệu chỉnh + stacking | P1 | Vừa–cao | T2-e2e |
| Đ6 | Instruction / LoRA cho Qwen3-4B | P2 | (a) 0 / (b) cao | T1-proxy AR/DE |
| Đ10 | QLoRA LLM classifier | P2 | Cao | T2-e2e |
| Đ7 | Qwen3-8B lượng tử hóa | P3 | Cao | — |

---

## 8. Tài liệu tham khảo

**ClimateCheck (trong miền)**
1. Abu Ahmad, Usmanova, Rehm (2025). *The ClimateCheck Shared Task: Scientific Fact-Checking of Social Media Claims about Climate Change*. SDP 2025. https://aclanthology.org/2025.sdp-1.24
2. Wang, Chen, Chen, He, Zheng (2025). *Winning ClimateCheck: A Multi-Stage System with BM25, BGE-Reranker Ensembles, and LLM-based Analysis for Scientific Abstract Retrieval*. SDP 2025. https://aclanthology.org/2025.sdp-1.25 (code: https://github.com/cklcklcklckl/climatecheck_1st_solution)
3. Kiepura, Lam (2025). *ClimateCheck2025: Multi-Stage Retrieval Meets LLMs for Automated Scientific Fact-Checking*. SDP 2025. https://aclanthology.org/2025.sdp-1.28
4. *ClimateCheck 2026: Scientific Fact-Checking and Disinformation Narrative Classification of Climate-related Claims* (overview). https://arxiv.org/abs/2603.26449
5. Ehrhart, Burel, Troncy (2026). *ClimateSense at ClimateCheck 2026*. NSLP 2026. https://aclanthology.org/2026.nslp-1.7/

**Reranker và benchmark**
6. Qwen3-Reranker-4B model card. https://huggingface.co/Qwen/Qwen3-Reranker-4B (technical report Qwen3 Embedding: https://arxiv.org/abs/2506.05176)
7. *jina-reranker-v3: Last but Not Late Interaction for Listwise Document Reranking* (2025). https://arxiv.org/abs/2509.25085
8. BAAI bge-reranker-v2-m3 model card. https://huggingface.co/BAAI/bge-reranker-v2-m3 ; FlagEmbedding LLM reranker: https://github.com/FlagOpen/FlagEmbedding/tree/master/research/llm_reranker
9. Mixedbread (2025). *mxbai-rerank-v2*. https://www.mixedbread.com/blog/mxbai-rerank-v2
10. Jina AI (2024). *Jina Reranker v2*. https://jina.ai/news/jina-reranker-v2-for-agentic-rag-ultra-fast-multilingual-function-calling-and-code-search/
11. gte-multilingual-reranker-base model card. https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base (mGTE: https://arxiv.org/abs/2407.19669)
12. Pradeep, Sharifymoghaddam, Lin (2023). *RankZephyr: Effective and Robust Zero-Shot Listwise Reranking is a Breeze!* https://arxiv.org/abs/2312.02724
13. Reddy et al. (2024). *FIRST: Faster Improved Listwise Reranking with Single Token Decoding*. https://arxiv.org/abs/2406.15657
14. Zhuang et al. (2024). *A Setwise Approach for Effective and Highly Efficient Zero-shot Ranking with Large Language Models*. SIGIR 2024. https://arxiv.org/abs/2310.09497
15. Sun et al. (2023). *Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents* (RankGPT). https://arxiv.org/abs/2304.09542

**Xuyên ngữ**
16. Zuo, Hong, Kraus, Plank, Litschko (2025). *Evaluating Large Language Models for Cross-Lingual Retrieval*. Findings EMNLP 2025. https://arxiv.org/abs/2509.14749
17. Adeyemi, Oladipo, Pradeep, Lin (2024). *Zero-Shot Cross-Lingual Reranking with Large Language Models for Low-Resource Languages*. ACL 2024. https://aclanthology.org/2024.acl-short.59
18. Bonifacio et al. (2021). *mMARCO: A Multilingual Version of the MS MARCO Passage Ranking Dataset*. https://arxiv.org/abs/2108.13897
19. Chen et al. (2024). *BGE M3-Embedding* (thiết lập MKQA). https://arxiv.org/abs/2402.03216

**Lượng tử hóa**
20. Marchisio et al. (2024). *How Does Quantization Affect Multilingual LLMs?* Findings EMNLP 2024. https://aclanthology.org/2024.findings-emnlp.935/
21. Zheng et al. (2025). *An Empirical Study of Qwen3 Quantization*. https://arxiv.org/abs/2505.02214
22. Dettmers et al. (2022). *LLM.int8()*. https://arxiv.org/abs/2208.07339 ; blog đo trên T4: https://earino.github.io/applied-deep-learning/site/blog/11_int8_is_slower.html (nguồn không chính thống)

**Fine-tune, hard negative, distillation**
23. Moreira et al. (2024). *NV-Retriever: Improving text embedding models with effective hard-negative mining*. https://arxiv.org/abs/2407.15831
24. Qu et al. (2021). *RocketQA: An Optimized Training Approach to Dense Passage Retrieval for Open-Domain Question Answering*. NAACL 2021. https://arxiv.org/abs/2010.08191
25. Schlatt et al. (2025). *Rank-DistiLLM: Closing the Effectiveness Gap Between Cross-Encoders and LLMs for Passage Re-Ranking*. ECIR 2025. https://arxiv.org/abs/2405.07920
26. Gao, Dai, Callan (2021). *Rethink Training of BERT Rerankers in Multi-Stage Retrieval Pipeline* (LCE). ECIR 2021. https://arxiv.org/abs/2101.08751
27. Pradeep et al. (2022). *Squeezing Water from a Stone: A Bag of Tricks for Further Improving Cross-Encoder Effectiveness for Reranking*. ECIR 2022. https://cs.uwaterloo.ca/~jimmylin/publications/978-3-030-99736-6_44.pdf
28. Aarsen (2025). *Training and Finetuning Reranker Models with Sentence Transformers v4*. https://huggingface.co/blog/train-reranker
29. ms-swift Reranker best practices (Qwen3-Reranker). https://swift.readthedocs.io/en/v4.4/BestPractices/Reranker.html

**Fusion**
30. Cormack, Clarke, Buettcher (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*. SIGIR 2009. https://dl.acm.org/doi/10.1145/1571941.1572114
31. Bruch, Gai, Ingber (2023). *An Analysis of Fusion Functions for Hybrid Retrieval*. ACM TOIS. https://arxiv.org/abs/2210.11934
32. Hsu, Wang, Tzeng (2025). *DAT: Dynamic Alpha Tuning for Hybrid Retrieval in Retrieval-Augmented Generation*. https://arxiv.org/abs/2503.23013
33. Burges (2010). *From RankNet to LambdaRank to LambdaMART: An Overview*. MSR-TR-2010-82. https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/

**Đánh giá với bộ judgment không đầy đủ**
34. Buckley, Voorhees (2004). *Retrieval Evaluation with Incomplete Information*. SIGIR 2004. https://dl.acm.org/doi/10.1145/1008992.1009000
35. TREC 16 Appendix: *Common Evaluation Measures* (định nghĩa bpref theo trec_eval 8.0). https://trec.nist.gov/pubs/trec16/appendices/measures.pdf
36. Sakai (2007). *Alternatives to Bpref*. SIGIR 2007, pp. 71–78. https://doi.org/10.1145/1277741.1277756
37. Sakai, Kando (2008). *On information retrieval metrics designed for evaluation with incomplete relevance assessments*. Information Retrieval 11(5). https://doi.org/10.1007/s10791-008-9059-7

**Claim verification**
38. Wadden et al. (2020). *Fact or Fiction: Verifying Scientific Claims* (SciFact). EMNLP 2020. https://arxiv.org/abs/2004.14974
39. Wadden et al. (2022). *MultiVerS: Improving scientific claim verification with weak supervision and full-document context*. Findings NAACL 2022. https://arxiv.org/abs/2112.01640
40. Wadden et al. (2022). *SciFact-Open: Towards open-domain scientific claim verification*. Findings EMNLP 2022. https://arxiv.org/abs/2210.13777
41. Diggelmann et al. (2020). *CLIMATE-FEVER: A Dataset for Verification of Real-World Climate Claims*. https://arxiv.org/abs/2012.00614
42. DeHaven, Scott (2023). *BEVERS: A General, Simple, and Performant Framework for Automatic Fact Verification*. FEVER Workshop @ EACL 2023 (bảng so sánh SciFact). https://arxiv.org/abs/2303.16974
43. *An Experimental Study of Hybrid Retrieval, NLI and Open-source LLMs for Scientific Claim Verification* (2026). https://arxiv.org/abs/2611.03093
44. *Small LLMs for Biomedical Claim Verification: Cost-Effective Fine-Tuning, Structural Dataset Shortcuts, and Cross-Domain Generalization* (2026). https://arxiv.org/abs/2606.12854
45. Laurer et al. DeBERTa-v3-large-mnli-fever-anli-ling-wanli. https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
46. Laurer et al. mDeBERTa-v3-base-xnli-multilingual-nli-2mil7. https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
47. Artetxe, Goswami, Bhosale, Fan, Zettlemoyer (2023). *Revisiting Machine Translation for Cross-lingual Classification*. EMNLP 2023. https://arxiv.org/abs/2305.14240
48. Wang et al. (2023). *Check-COVID: Fact-Checking COVID-19 News Claims with Scientific Evidence*. Findings ACL 2023. https://aclanthology.org/2023.findings-acl.888 (1,504 claim; hệ thống chuyên fact-checking đạt F1 76.99, GPT-3.5 đạt 69.90 — số lấy theo tóm tắt kết quả tìm kiếm, chưa đọc bảng gốc)
