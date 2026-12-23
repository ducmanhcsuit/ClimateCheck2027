# Nghiên cứu: Truy hồi giai đoạn đầu xuyên ngôn ngữ (dịch, dense, mở rộng truy vấn, fusion)

- Ngày: 2026-12-11
- Phạm vi: first-stage retrieval cho ClimateCheck 2027 Task 1 (claim DE / AR-Levantine, corpus 394.269 abstract tiếng Anh).
- Trạng thái mọi đề xuất trong tài liệu này: **đề xuất** (chưa cài đặt, chưa đo trên dev).
- Quy ước: số liệu có nguồn ghi kèm. Chỗ nào chưa kiểm chứng từ nguồn gốc thì ghi **"chưa xác minh"**. Thời gian encode và VRAM là **ước lượng thô theo FLOPs, chưa đo**.

---

## 1. Tóm tắt các điểm chính

1. **Dịch truy vấn sang tiếng Anh vẫn là xương sống, nhất là với tiếng Ả Rập.** XOR-Retrieve: DPR trên truy vấn dịch bằng Google MT đạt R@5kt trung bình 67,2 (tiếng Ả Rập 67,5), còn mDPR đa ngữ không dịch chỉ đạt 48,0 (tiếng Ả Rập 50,4). Chất lượng MT quyết định kết quả: dùng MT kém hơn ("Our MT") thì tụt xuống 50,0. Overview SemEval-2025 Task 7 (truy hồi fact-check đa ngữ) cũng kết luận: dịch sang tiếng Anh rồi dùng model tiếng Anh vẫn hiệu quả, còn model đa ngữ trên văn bản gốc "đã cho kết quả tương đương". Vì vậy nên **giữ cả hai nhánh rồi fuse**.
2. **Khoảng cách xuyên ngữ của AR lớn hơn hẳn DE, kể cả với model tốt.** Trên MLQARetrieval (MTEB, nDCG@10 test), multilingual-e5-base đạt eng-eng 0,729, deu-eng 0,655, còn ara-eng chỉ 0,542. Mức tụt là 0,19 cho AR so với 0,07 cho DE. Đây còn là tiếng Ả Rập chuẩn (MSA); với phương ngữ Levantine, mức tụt nhiều khả năng còn lớn hơn (chưa xác minh trên dữ liệu của ta).
3. **NLLB có sẵn mã phương ngữ Levantine (`apc_Arab` North Levantine, `ajp_Arab` South Levantine), và bản lớn hơn dịch tốt hơn rõ.** Theo file metrics FLORES-200 chính thức, chrF++ của apc_Arab→eng tăng từ 59,7 (distilled-600M) lên 62,8 (distilled-1.3B); ajp_Arab→eng tăng từ 62,5 lên 65,4. DE→EN chỉ tăng từ 65,3 lên 66,7. Lưu ý: FLORES ajp/apc được dịch từ tiếng Anh nên có thể lạc quan hơn thực tế. TARJAMAT cho thấy dùng mã phương ngữ của NLLB giúp với Jordan (BLEU 13,07→18,5) nhưng lại hại với Palestine (14,98→12,56). Hiện chưa biết pipeline đang dùng mã nguồn nào.
4. **LLM dịch phương ngữ tốt hơn NLLB khi đủ lớn, nhưng LLM nhỏ thì không.** TARJAMAT (10 biến thể tiếng Ả Rập →EN): BLEU trung bình của NLLB là 12,97, so với 21,77 (ChatGPT) và 23,12 (GPT-4). Jon et al. 2026 (MADAR, 16 phương ngữ): Jais-2-70B dẫn đầu chiều AR→EN; ở chiều EN→AR, Qwen3-4B và Gemma-3-4B xếp gần cuối. Trên T4, chỉ chạy được LLM khoảng 7–9B lượng tử hóa, nên cần đo trên dev trước khi tin.
5. **Về dense model, mE5-large không giúp là khớp với benchmark.** Trên ClimateFEVER (gần nhất với claim khí hậu), mE5-base đạt 23,9 và mE5-large chỉ 25,7. Ngược lại, các model đời mới tăng mạnh: Qwen3-Embedding-0.6B 42,1, Arctic-embed-l-v2 41,8, jina-v3 42,4 (giấy phép NC), Qwen3-Embedding-4B 47,4. Trên SciFact, mức chênh nhỏ hơn: khoảng 69–73, riêng Qwen3-4B đạt 78,3. **Ứng viên đáng thử nhất cho nhánh dense trên bản dịch EN là Qwen3-Embedding-0.6B và Arctic-embed-l/m-v2 (Apache-2.0).**
6. **Fusion: convex combination (CC) đã tune vượt RRF.** Bruch et al. (ACM TOIS): CC vượt RRF(η=60) trên mọi tập, ví dụ SciFact nDCG@100 0,753 so với 0,730. Chỉ cần dưới 5% dữ liệu để α hội tụ, và RRF nhạy với tham số. Với khoảng 1,5k claim có nhãn, tune trọng số theo nhánh và theo ngôn ngữ là khả thi.
7. **LLM query expansion là con dao hai lưỡi trên dữ liệu khoa học.** Query2doc làm BM25 trên SciFact tăng 66,5→68,6, nhưng làm E5-base dense **giảm** 70,4→67,5. HyDE nâng Contriever không giám sát trên SciFact 64,9→69,1, nhưng bằng mức BM25 (67,9). CSQE (dựa vào corpus) giảm hallucination. Abe et al. (SIGIR 2025) chỉ ra QE thất bại với truy vấn lạ hoặc mơ hồ. Nếu thử thì **chỉ áp dụng cho nhánh BM25** và giữ trọng số của truy vấn gốc.
8. **Fine-tune bi-encoder với ít nhãn có căn cứ, nhưng phải chú ý false negative.** Baseline ClimateCheck 2026 dùng E5-large-v2 đã fine-tune để rerank top-1500 của BM25. GPL nâng SciFact 57,1→66,4 (TSDAE+GPL 68,9), nhưng tốn khoảng 9,6 giờ V100 và xuất phát từ baseline yếu. Promptagator chỉ dùng tối đa 8 ví dụ mà vẫn vượt ColBERTv2 hơn 1,2 nDCG.
9. **Số candidate đưa vào reranker không phải càng nhiều càng tốt.** "Drowning in Documents" (Jacob et al. 2024): tăng K cho cross-encoder pointwise thường không tăng recall và hay làm giảm chất lượng. Cần đo đường cong recall@K của pool 280 hiện tại trước khi đổi quota.
10. **Mẹo phía tài liệu (doc2query, dịch corpus, chunking) có ưu tiên thấp.** Abstract ngắn, corpus là tiếng Anh nên dịch truy vấn là hướng tự nhiên, còn dịch 394k abstract sang DE/AR rất tốn. doc2query-- chỉ có số liệu trên MS MARCO-style và tốn nhiều giờ GPU.

---

## 2. Chủ đề 1: CLIR với corpus tiếng Anh và truy vấn không phải tiếng Anh

### 2.1 Dịch truy vấn và dense đa ngữ

**XOR-TyDi / XOR-Retrieve (Asai et al., NAACL 2021).** Truy vấn ở 7 ngôn ngữ, tài liệu là Wikipedia tiếng Anh. Kết quả trên tập test (Bảng 5, R@5kt; Bảng 12, R@2kt):

| Hệ thống (retriever DPR) | R@5kt TB | R@5kt Ả Rập | R@2kt TB | R@2kt Ả Rập |
|---|---|---|---|---|
| Dịch thủ công (cận trên) | 72,1 | 68,3 | 65,1 | 65,8 |
| Google MT (GMT) | 67,2 | 67,5 | 59,3 | 61,7 |
| "Our MT" (MT tự huấn luyện, yếu hơn) | 50,0 | 52,5 | 42,7 | 48,3 |
| Đa ngữ (mDPR, không dịch) | 48,0 | 50,4 | 38,8 | 41,2 |
| BM25 + dịch thủ công | 43,5 | 41,6 | 43,5 | 41,6 |

Kết luận của tác giả: các baseline dịch vượt cách tiếp cận đa ngữ, trừ tiếng Telugu, vì MT cho Telugu chỉ có 114k câu song ngữ. Bài báo cũng ghi: "even state-of-the-art translation systems struggle to translate questions precisely enough". Lỗi chủ yếu là dịch sai từ khóa như thực thể hay năm. Lưu ý: mDPR năm 2021 yếu hơn nhiều so với mE5 hay BGE-M3 hiện nay.

**MKQA xuyên ngữ (từ bài BGE-M3, Chen et al. 2024).** Truy vấn ở 25 ngôn ngữ, passage tiếng Anh (Recall@100, Recall@20):

| Model | R@100 TB | R@100 ar | R@20 TB | R@20 ar |
|---|---|---|---|---|
| BM25 (không dịch) | 39,9 | 18,9 | 28,1 | 13,4 |
| mE5-large | 70,9 | 68,7 | 63,5 | 59,7 |
| E5-mistral-7b | 70,1 | 59,6 | 62,4 | 47,6 |
| OpenAI-3 | 69,5 | 65,6 | 62,1 | 55,1 |
| BGE-M3 Dense | 75,1 | 71,1 | 67,8 | 61,9 |
| BGE-M3 Sparse | 45,3 | 23,5 | 36,3 | 19,5 |
| BGE-M3 Multi-vec | 75,3 | 71,4 | 68,4 | 62,6 |
| BGE-M3 All | 75,5 | 71,5 | 68,8 | 63,0 |

Nhận xét: phần **sparse của BGE-M3 gần như vô dụng khi truy vấn và tài liệu khác ngôn ngữ** (23,5 với ar), vì nó không chia sẻ từ vựng. NeuCLIRBench cũng ghi nhận điều tương tự. Nếu dùng sparse thì phải chạy trên bản dịch EN.

**MLQARetrieval trong MTEB (nDCG@10, split test).** Bảng này trích trực tiếp từ repo `embeddings-benchmark/results`. MLQA là tiếng Ả Rập chuẩn (MSA), không phải phương ngữ. Mã cặp `ara-eng` lấy từ cấu hình `mlqa.ar.en`. **Chiều truy vấn hay tài liệu của từng cặp chưa xác minh**, nên bảng ghi cả hai chiều.

| Model | ara-eng | eng-ara | deu-eng | eng-deu | eng-eng |
|---|---|---|---|---|---|
| multilingual-e5-base (đang dùng) | 0,542 | 0,499 | 0,655 | 0,702 | 0,729 |
| multilingual-e5-large | 0,639 | 0,596 | 0,691 | 0,735 | 0,746 |
| multilingual-e5-large-instruct | 0,675 | 0,558 | 0,715 | 0,690 | 0,726 |
| BGE-M3 (dense) | 0,603 | 0,595 | 0,688 | 0,739 | 0,707 |
| gte-multilingual-base | 0,602 | 0,514 | 0,652 | 0,701 | 0,704 |
| snowflake-arctic-embed-m-v2.0 | 0,502 | 0,330 | 0,676 | 0,709 | 0,707 |
| snowflake-arctic-embed-l-v2.0 | 0,608 | 0,528 | 0,688 | 0,724 | 0,704 |
| jina-embeddings-v3 | 0,622 | 0,561 | 0,670 | 0,693 | 0,647 |
| nomic-embed-text-v2-moe | 0,551 | 0,491 | 0,672 | 0,725 | 0,729 |
| Qwen3-Embedding-0.6B | 0,622 | 0,541 | 0,672 | 0,707 | 0,706 |
| Qwen3-Embedding-4B | 0,740 | 0,694 | 0,747 | 0,782 | 0,758 |

Hàm ý:

- Nhánh dense trên **truy vấn AR gốc** của mE5-base là mắt xích yếu nhất: thấp hơn eng-eng khoảng 0,19.
- Nhánh dense trên **truy vấn DE gốc** chỉ thua eng-eng khoảng 0,07, nên vẫn hữu ích.
- Với AR, có hai hướng có khả năng giúp nhiều hơn: chất lượng bản dịch EN (mục 2.2), hoặc model dense có `ara-eng` cao.

**TREC NeuCLIR 2023 (Lawrie et al.).** Truy vấn tiếng Anh, tài liệu tiếng Trung, Ba Tư, Nga, tức ngược chiều với ta. Số liệu nDCG@20:

| Cách tiếp cận | Tài liệu | zho | fas | rus |
|---|---|---|---|---|
| BM25, dịch truy vấn (QT) | gốc | 0,159 | 0,350 | 0,360 |
| BM25 + RM3, dịch tài liệu (DT) | MT | 0,377 | 0,385 | 0,355 |
| ColBERT-X | gốc | 0,437 | 0,495 | 0,488 |
| SPLADE | MT | 0,403 | 0,495 | 0,457 |
| Fusion lai (CIIR) | MT | 0,445 | 0,496 | 0,498 |
| GPT-4 rerank trên MT+gốc (naverloo, top) | MT+gốc | 0,585 | 0,603 | 0,598 |

Ở pilot tài liệu kỹ thuật, kết hợp bản gốc và bản dịch đạt nDCG@20 trung bình 0,456, so với 0,301 chỉ dùng bản gốc và 0,270 chỉ dùng bản dịch. Tác giả nhận định hai nguồn "complementary". Bài học chuyển giao: **luôn dịch về phía ngôn ngữ giàu tài nguyên (tiếng Anh), và fuse cả biểu diễn gốc lẫn biểu diễn dịch.** Pipeline hiện tại đã làm vậy với 4 nhánh.

**Các nghiên cứu khác.**

- **Goworek et al. 2025 ("What Drives Cross-lingual Ranking?")** dùng CLIRMatrix và mMARCO, chỉ dịch tài liệu bằng NLLB-200. Kết quả: BM25 không dịch gần bằng 0 với các cặp không phải tiếng Anh. Dịch tài liệu cho dense thì tác động không ổn định: mE5 trên CLIRMatrix có R@100 giảm 48,3→19,5, nhưng trên mMARCO tăng 77,5→94,7. Fine-tune contrastive mức query–document giúp rất mạnh.
- **"The Cross-Lingual Cost" (2025)**, RAG Ả Rập–Anh theo miền: retrieval là nút thắt khi truy vấn và tài liệu khác ngôn ngữ, và **dịch truy vấn** là một trong hai biện pháp đơn giản cho cải thiện "substantial". Phần abstract không nêu số liệu.
- **CLIRMatrix / AfriCLIRMatrix (Ogundepo et al., EMNLP 2022)**: bộ test xuyên ngữ khai thác từ liên kết Wikipedia. AfriCLIRMatrix dùng truy vấn tiếng Anh và tài liệu tiếng châu Phi, ngược chiều với ta. Tôi không trích số liệu từ hai bộ này vì không chuyển giao trực tiếp.

### 2.2 Phương ngữ Levantine: chất lượng MT và chuẩn hóa

**chrF++ trên FLORES-200 theo kích thước NLLB** (trích từ các file `metrics.csv` chính thức do Meta công bố):

| Chiều dịch | distilled-600M (đang dùng) | distilled-1.3B | dense-1.3B | dense-3.3B | MoE-54.5B |
|---|---|---|---|---|---|
| apc_Arab (North Levantine) → eng | 59,7 | **62,8** | 62,5 | 62,8 | 64,9 |
| ajp_Arab (South Levantine) → eng | 62,5 | **65,4** | 64,7 | 64,2 | 67,4 |
| arb_Arab (MSA) → eng | 62,2 | 64,6 | 64,4 | 65,8 | 66,9 |
| arz_Arab (Ai Cập) → eng | 55,6 | 58,9 | 58,4 | 58,6 | (không trích) |
| deu_Latn → eng | 65,3 | 66,7 | 66,7 | 67,4 | 67,5 |

Nhận xét:

- distilled-1.3B cho khoảng +3 chrF++ với Levantine. Mức này gần bằng dense-3.3B, trong khi chi phí chỉ bằng khoảng 40%.
- Với DE, lợi ích chỉ khoảng +1,4.
- Cảnh báo từ chính bài NLLB: dữ liệu FLORES cho ajp_Arab và arz_Arab được dịch từ tiếng Anh, nên điểm có thể lạc quan so với văn bản Levantine thực tế như claim mạng xã hội.

**Mã nguồn phương ngữ trong NLLB (TARJAMAT, Kadaoui et al. 2023, BLEU →EN).** "NLLB (SB)" dùng mã MSA, "NLLB (Dia)" dùng mã phương ngữ. Bài báo nói Jordan và Palestine đều ánh xạ sang South Levantine (`ajp_Arab`):

| Biến thể | NLLB (MSA) | NLLB (mã phương ngữ) | ChatGPT 0-shot | GPT-4 0-shot | Google Translate |
|---|---|---|---|---|---|
| JOR | 13,07 | 18,5 | 25,74 | 24,57 | 29,35 |
| PAL | 14,98 | 12,56 | 29,47 | 31,97 | 25,78 |
| TB 10 biến thể | 12,97 | 15,39 (chỉ các biến thể có mã) | 21,77 | 23,12 | 22,29 |

Kích thước NLLB dùng trong TARJAMAT: chưa xác minh. Kết luận: mã phương ngữ **không chắc chắn** tốt hơn, nên phải đo trên dev. Cách rẻ là dịch cùng một claim bằng cả 3 mã (`arb_Arab`, `apc_Arab`, `ajp_Arab`) rồi dùng như nhiều truy vấn (mục 7).

**LLM dịch phương ngữ.**

- **Jon, Bondok, Bojar (AbjadNLP 2026)**, trên MADAR với 16 phương ngữ:
  - Chiều AR→EN: "differences between models are less pronounced… most models can produce high-quality English translations"; Jais-2-70B-Chat tốt nhất trên mọi tập.
  - Chiều EN→AR, xếp hạng chrF trung bình: gpt-4.1-mini 2,1; Jais-2-70B 2,9; gemma-3-27b 5,3; aya-expanse-32b 6,7; Jais-2-8B 7,8; aya-expanse-8b 11,7; gemma-3-4b 12,7; Qwen3-4B 16,4 (cuối bảng).
  - Bài không đánh giá NLLB.
- **Yakhni & Chehab (AbjadNLP 2025)**, tiếng Lebanon: trên dữ liệu "non-native", LLM và NMT (NLLB-200, Google) ngang nhau. Trên nội dung Lebanon xác thực, LLM giữ sắc thái văn hóa tốt hơn. xCOMET tương quan tốt với người chấm.
- **Alabdullah et al. 2025** (phương ngữ→MSA, gồm Levantine): Gemma2-9B fine-tune lượng tử 4-bit đạt chrF++ 49,88, so với GPT-4o zero-shot 44,58. Few-shot tốt hơn zero-shot và chain-of-thought. Đây là bằng chứng cho hướng chuẩn hóa phương ngữ→MSA, nhưng **không có bằng chứng trực tiếp rằng chuẩn hóa sang MSA cải thiện retrieval**. Tôi không tìm được nghiên cứu nào đo điều này, nên coi là giả thuyết.
- **MADLAD-400 (3B, Apache-2.0)**: model card chỉ liệt kê `ar` chung, không có mã Levantine riêng. Dùng tag đích `<2en>` nên không cần khai báo ngôn ngữ nguồn. Chất lượng trên Levantine chưa xác minh.
- **Qwen2.5/Qwen3-7–8B, Aya Expanse 8B (CC-BY-NC-4.0), Gemma**: không tìm thấy benchmark AR-Levantine→EN trực tiếp so với NLLB-1.3B. Coi là chưa xác minh.

---

## 3. Chủ đề 2: Dense retriever vừa với T4

### 3.1 Điểm MTEB/BEIR trên các tập gần miền (nDCG@10, split test)

Nguồn: repo `embeddings-benchmark/results`, tôi tự trích ngày 2026-12-11. "ext" là kết quả do nhà phát hành model tự báo cáo (thư mục `external`). ClimateFEVER-HN là phiên bản HardNegatives (MTEB v2), số liệu không so trực tiếp được với ClimateFEVER bản đầy đủ.

| Model | Tham số | Giấy phép | SciFact | ClimateFEVER | ClimateFEVER-HN | SCIDOCS | TREC-COVID | NFCorpus |
|---|---|---|---|---|---|---|---|---|
| BM25 (BEIR paper; Query2doc tái lập) | – | – | 66,5 | 21,3 (BEIR, chưa xác minh lại) | – | 15,8 (BEIR, chưa xác minh lại) | 65,6 | 32,5 |
| multilingual-e5-base (đang dùng) | 278M | MIT | 69,7 | 23,9 (ext) | 24,2 | 17,2 | 69,5 | 32,5 |
| multilingual-e5-large | 560M | MIT | 70,2 | 25,7 | 26,0 | 17,5 | 71,2 | 34,0 |
| multilingual-e5-large-instruct | 560M | MIT | 71,6 | 29,9 (ext) | 23,8 | 19,2 | 82,5 | 36,3 |
| BGE-M3 (dense) | 568M | MIT | 64,4 | – | 29,9 | 16,3 | 54,7 | 31,4 |
| gte-multilingual-base | 305M | Apache-2.0 | 73,4 | 34,8 (ext) | 36,0 | 18,3 | 57,7 | 36,4 |
| snowflake-arctic-embed-m-v2.0 | 305M | Apache-2.0 | 72,3 | 38,1 | 38,7 | 20,3 | 80,3 | 35,9 |
| snowflake-arctic-embed-l-v2.0 | 568M | Apache-2.0 | 70,9 | 41,8 | 42,8 | 20,3 | 83,6 | 35,1 |
| jina-embeddings-v3 | 572M | **CC-BY-NC-4.0** | 72,5 | 42,4 (ext) | 43,1 | 19,9 | 77,7 | 36,6 |
| nomic-embed-text-v2-moe | 475M (305M active) | Apache-2.0 | – | – | 33,8 | 19,3 | 78,7 | – |
| KaLM-embedding-multilingual-mini-instruct-v2 | 494M | MIT | 72,0 | 25,1 | – | 20,8 | 79,3 | – |
| **Qwen3-Embedding-0.6B** | 0,6B | Apache-2.0 | 69,7 | **42,1** | 43,6 | 24,4 | 90,5 | 36,7 |
| Qwen3-Embedding-4B | 4,0B | Apache-2.0 | **78,3** | **47,4** | 48,5 | 31,4 | 92,9 | 41,1 |

Bảng tổng hợp, theo số liệu của các bài báo và model card:

| Model | MIRACL nDCG@10 (dev, TB) | MMTEB mean (task) | MMTEB Retrieval | Ghi chú |
|---|---|---|---|---|
| mE5-base | 62,3 | – | – | max 512 token; R@100 MIRACL 93,1 |
| mE5-large | 66,5 (bài mE5) / 66,6 (bài BGE-M3) | – | – | R@100 94,3 |
| mE5-large-instruct | 65,7 | 63,22 | 57,12 | |
| BGE-M3 dense / All | 69,2 / 71,5 (ar: 78,4 / 80,2) | 59,56 | 54,60 | 8192 token; trọng số All: dense 1, sparse 0,3, multi-vec 1 |
| Arctic-embed-l-v2 | 64,9 (bảng Arctic 2.0) | – | – | CLEF 0,541; MTEB-R 0,556; MRL 256 chiều giữ khoảng 98% |
| gte-multilingual-base | 62,1 (bảng Arctic 2.0) | – | – | 8192 token; có sparse output |
| nomic-embed-v2-moe | 65,8 | – | – | BEIR 52,86; max 512 token |
| Qwen3-Embedding-0.6B | – | 64,33 | 64,64 | 32k token; dim 32–1024; cần instruction cho query (bỏ instruction giảm khoảng 1–5%) |
| Qwen3-Embedding-4B | – | 69,45 | 69,60 | MTEB-Eng v2 Retrieval 68,46 |

Nhận xét cho bài toán claim khoa học:

1. **ClimateFEVER là tín hiệu gần nhất** (claim về khí hậu → bằng chứng). Ở đây có một bước nhảy lớn giữa họ mE5 (khoảng 24–30) và các model đời mới (khoảng 42–47). Việc mE5-large không giúp trên test của ta là **khớp với benchmark**: large chỉ hơn base +1,8 trên ClimateFEVER. Cảnh báo: corpus của ClimateFEVER là câu Wikipedia, không phải abstract khoa học.
2. **Trên SciFact**, phần lớn model nằm trong khoảng 69–73. Chỉ Qwen3-4B tách hẳn lên 78,3.
3. **BGE-M3 yếu trên miền khoa học tiếng Anh** (SciFact 64,4; TREC-COVID 54,7) dù mạnh trên MIRACL. Vì vậy không nên ưu tiên nó cho nhánh EN.
4. **Bộ nhớ trên T4 (fp16, chỉ inference; ước lượng):**
   - Model khoảng 0,3B: khoảng 0,6 GB weight.
   - Model khoảng 0,57B: khoảng 1,1 GB.
   - Qwen3-0.6B: khoảng 1,2 GB.
   - Qwen3-4B: khoảng 8 GB weight, vẫn vừa một T4 16 GB nhưng batch nhỏ.
   - Index FAISS phẳng 394k × 1024 × fp32 khoảng 1,6 GB; 768 chiều khoảng 1,2 GB.
   - Qwen3 không bắt buộc FlashAttention-2 (model card chỉ "khuyến nghị"), nên SDPA chạy được. Tuy vậy, chạy Qwen ở fp16 (T4 không có bf16) có rủi ro tràn số, cần kiểm tra NaN.

### 3.2 Learned sparse

- **SPLADE-v3**: BEIR trung bình 51,7, MS MARCO MRR@10 40,2. Giấy phép CC-BY-NC-SA-4.0 và có gated access. Chỉ dùng được trên bản dịch EN.
- **BGE-M3 sparse**: MIRACL 53,9, nhưng MKQA xuyên ngữ chỉ 45,3 (ar 23,5).
- Với ta đã có BM25 có title boost và nhánh rare-term, nên lợi ích biên của sparse học được chưa rõ. Ưu tiên thấp.

### 3.3 Ước lượng thời gian encode 394k abstract trên T4 (chưa đo)

Giả định: độ dài trung bình khoảng 300 token sau tokenize, sắp batch theo độ dài, fp16, thông lượng hiệu dụng khoảng 15–25 TFLOPs trên mỗi T4. Công thức: FLOPs ≈ 2 × tham số non-embedding × tổng số token.

| Model | Ước lượng 1×T4 | Ước lượng 2×T4 (chia shard) |
|---|---|---|
| mE5-base, gte-mb, arctic-m (khoảng 0,1B non-embed) | khoảng 10–20 phút | khoảng 5–10 phút |
| mE5-large, arctic-l, BGE-M3 (khoảng 0,3B non-embed) | khoảng 30–60 phút | khoảng 15–30 phút |
| Qwen3-Embedding-0.6B (khoảng 0,44B non-embed, chưa xác minh) | khoảng 1–1,5 giờ | khoảng 30–45 phút |
| Qwen3-Embedding-4B | khoảng 8–13 giờ | khoảng 4–7 giờ (vượt sát giới hạn phiên 9h, cần checkpoint) |

Cần đo thực tế bằng một shard 10k abstract trước khi chạy toàn bộ.

---

## 4. Chủ đề 3: Fine-tune bi-encoder với khoảng 1,5k claim có nhãn

| Bằng chứng | Thiết lập | Kết quả |
|---|---|---|
| GPL (Wang et al., NAACL 2022) | Sinh truy vấn giả (T5), gán nhãn giả bằng cross-encoder, nhân 250k truy vấn | SciFact: MS MARCO zero-shot 57,1 → GPL 66,4 → TSDAE+GPL 68,9 (BM25 là 66,1). TREC-COVID 66,1 → 72,6 / 74,6. Huấn luyện 100k bước mất khoảng 9,6 giờ trên một V100 |
| QGen với hard negatives (cùng bài) | | SciFact 59,6, thấp hơn QGen không có hard negatives (63,8). Hard negative ngây thơ có thể **hại** vì false negative |
| Promptagator (Dai et al., ICLR 2023) | Chỉ dùng tối đa 8 ví dụ cho mỗi task để sinh dữ liệu bằng LLM | Dual encoder vượt ColBERTv2 hơn 1,2 nDCG trung bình trên 11 tập. Thêm reranker cùng dữ liệu giúp thêm 5,0 |
| ClimateCheck 2026 baseline (overview) | BM25 lấy top-1500, E5-large-v2 **fine-tune** rerank, rồi cross-encoder MiniLM trên top-150 | Score1.1 0,431. ClimateSense (hạng nhất 2026) 0,466 dùng BM25 kết hợp ensemble 5 BGE reranker fine-tune với hard negatives, fuse bằng RRF |
| NV-Retriever (Moreira et al. 2024) | Khai thác hard negative "positive-aware": loại negative có điểm quá gần điểm positive | Được báo cáo là giúp loại false negative. Model đạt 60,9 MTEB Retrieval. Ngưỡng cụ thể chưa xác minh |
| Goworek et al. 2025 | Fine-tune contrastive mức query–document, cross-encoder có và không có hard negatives | Hard negatives tốt hơn easy negatives một cách nhất quán. Easy negatives không vượt được baseline |

Hàm ý cho ta:

- Khoảng 1.560 claim (780 × 2) với nhiều cặp dương mỗi claim là đủ để fine-tune nhẹ: 1–3 epoch, MNRL hoặc InfoNCE kèm 3–7 hard negative mined từ chính pipeline (BM25 + dense).
- **Phải lọc false negative**, vì corpus lớn và nhãn thưa: B-pref chỉ dựa trên tài liệu đã được đánh giá, nên nhiều abstract chưa gán nhãn có thể thực ra là liên quan.
- Có thể huấn luyện trên cả truy vấn gốc (DE/AR) lẫn bản dịch EN, theo tinh thần translate-train.
- GPL hay InPars toàn corpus (394k) quá đắt trên T4. Nếu cần, chỉ sinh truy vấn giả cho một tập con, ví dụ các abstract từng xuất hiện trong candidate pool.

---

## 5. Chủ đề 4: Mở rộng hoặc viết lại truy vấn bằng LLM

| Phương pháp | Số liệu (nDCG@10) | Nguồn |
|---|---|---|
| HyDE (InstructGPT, Contriever không giám sát) | SciFact 64,9→69,1; TREC-COVID 27,3→59,3; ArguAna 37,9→46,6. BM25 SciFact là 67,9. Mr.TyDi (MRR@100): Swahili 38,3→41,7, Hàn 22,3→30,6, Nhật 19,5→30,7, Bengali 35,3→41,3 | Gao et al., ACL 2023 |
| Query2doc (text-davinci-003, lặp truy vấn 5 lần cho BM25) | BM25: SciFact 66,5→68,6, TREC-COVID 65,6→72,2, NFCorpus 32,5→34,9. **E5-base+KD: SciFact 70,4→67,5 (−2,9)**; SimLM: SciFact 62,4→59,5 | Wang et al., EMNLP 2023 |
| Q2D/PRF (Jagerman et al.) trên BM25 | SciFact 71,7; TREC-COVID 73,8 | trích trong bảng CSQE |
| KEQE (sinh tri thức, N=5) | SciFact 70,5; TREC-COVID 66,6 | CSQE |
| CSQE (GPT-3.5, 2 câu sinh và 2 câu trích từ top-10 BM25) | SciFact 69,6; TREC-COVID 74,2; DL20 66,2 (KEQE 60,5) | Lei et al., EACL 2024 |
| LameR | Đưa candidate truy hồi được vào prompt để LLM sinh câu trả lời, rồi dùng BM25. Tác giả chỉ nói "very competitive"; số liệu chưa trích | Shen et al. 2023 |
| MuGI | Sinh nhiều pseudo-reference rồi cân bằng giữa truy vấn và pseudo-doc; tác giả nói model 23M có QE có thể vượt baseline 7B | Zhang et al. 2024 |

Rủi ro đã được ghi nhận:

- **Hallucination**: CSQE ghi rằng KEQE "inevitably susceptible to issues like hallucination". Trên NovelEval (truy vấn ngoài tri thức của LLM), KEQE không giúp: 62,0 so với BM25 68,4. CSQE thì đạt 82,6.
- **Truy vấn lạ hoặc mơ hồ** (Abe et al., SIGIR 2025): QE giảm chất lượng khi LLM thiếu tri thức, và thu hẹp phạm vi tìm kiếm với truy vấn mơ hồ. Mức tụt mạnh nhất ở miền tổng quát.
- **Mismatch với dense mạnh**: Query2doc làm giảm E5 trên SciFact. Tác giả quy cho "distribution mismatch".
- **Phủ định và con số**: claim khí hậu thường có số liệu (ví dụ "1.5°C", "97%") và phủ định ("not caused by"). Tôi không tìm được nghiên cứu đo trực tiếp sự trôi số liệu hay phủ định do QE. Đây là rủi ro suy luận, chưa xác minh. Cách giảm thiểu: chỉ thêm văn bản sinh như một nhánh BM25 riêng có trọng số, giữ nguyên truy vấn gốc, và không thay thế truy vấn.
- **Xuyên ngữ**: HyDE có kết quả dương trên Mr.TyDi (đơn ngữ không phải tiếng Anh). Tôi chưa tìm thấy bằng chứng trên thiết lập truy vấn Levantine → tài liệu tiếng Anh. Ở thiết lập của ta, LLM có thể đồng thời dịch và sinh pseudo-abstract tiếng Anh. Đây là giả thuyết.

---

## 6. Chủ đề 5: Fusion và số candidate

**Bruch, Gai, Ingber, "An Analysis of Fusion Functions for Hybrid Retrieval" (ACM TOIS 2023, DOI 10.1145/3596512).** BM25 kết hợp all-MiniLM-L6-v2, fuse trên hợp của các top-1000. TM2C2 là CC với chuẩn hóa theoretical-min-max, α=0,8. Đơn vị là nDCG@1000, riêng SciFact và NFCorpus là @100:

| Tập | BM25 | Dense | TM2C2 (CC) | RRF (η=60) | α oracle |
|---|---|---|---|---|---|
| SciFact (@100) | 0,698 | 0,681 | **0,753** | 0,730 | 0,796 |
| NFCorpus (@100) | 0,268 | 0,296 | **0,327** | 0,312 | 0,371 |
| FEVER | 0,689 | 0,558 | **0,744** | 0,721 | 0,814 |
| MS MARCO | 0,309 | 0,441 | **0,454** | 0,425 | 0,547 |
| FiQA | 0,315 | 0,467 | **0,496** | 0,464 | 0,561 |

Kết luận của bài:

- CC vượt RRF cả trong miền lẫn ngoài miền.
- CC "generally agnostic" với lựa chọn chuẩn hóa.
- α hội tụ khi dùng dưới 5% dữ liệu huấn luyện.
- RRF nhạy tham số. Tham số η tách riêng cho lexical và semantic, khi tune trong miền, **không tổng quát** ra ngoài miền.

Fusion thích ứng theo truy vấn:

- **DAT (Hsu et al. 2025)** dùng LLM đánh giá top-1 của từng nhánh để đặt α riêng cho mỗi truy vấn. Mức cải thiện "tới 7,5% Precision@1" trên truy vấn khó chỉ đến từ bản tóm tắt bên thứ ba, chưa xác minh.
- **Nghiên cứu thực nghiệm trên BRIGHT (arXiv 2604.03676)**: linear fusion với BM25 có ích cho dense yếu, nhưng có thể thêm nhiễu với model mạnh. Số liệu chưa xác minh.
- Với ta, một biến thể rẻ là **trọng số theo ngôn ngữ** (DE và AR khác nhau) thay vì theo từng truy vấn.

**Số candidate đưa vào reranker:**

- **Jacob et al. 2024, "Drowning in Documents"**: tăng K cho cross-encoder pointwise "does not consistently improve recall and frequently degrades performance". Có hiện tượng "phantom hits", tức tài liệu retriever chấm rất thấp nhưng reranker lại đẩy lên cao. Listwise LLM bền hơn khi tăng K.
- **NeuCLIR 2023**: R@1000 của các baseline neural khoảng 0,87–0,95. Phần lớn lợi ích đến ở reranking.
- **Baseline ClimateCheck**: 1500 candidate BM25, qua dense rerank còn 150 cho cross-encoder.
- Kết luận: **chọn K bằng cách đo**, không theo cảm tính. Với pool 280 hiện tại, cần biết recall@{50,100,150,200,280,500,1000} theo từng nhánh và sau fusion.

---

## 7. Chủ đề 6: Mẹo phía tài liệu

| Mẹo | Bằng chứng | Áp dụng cho ta |
|---|---|---|
| doc2query-- (Gospodinov et al., ECIR 2023) | Lọc truy vấn sinh kém bằng relevance model, tăng hiệu quả Doc2Query tới 16%, index nhỏ hơn 33%, truy vấn nhanh hơn 23% (abstract; datasets không nêu trong abstract) | Sinh truy vấn cho 394k abstract tốn nhiều giờ T4. Lợi ích chủ yếu cho BM25. Ưu tiên thấp |
| Dịch corpus và dịch truy vấn | NeuCLIR: dịch về tiếng Anh tốt cho BM25 (DT > QT). Goworek: dịch tài liệu cho dense không ổn định | Corpus của ta đã là tiếng Anh, nên **dịch truy vấn** là hướng đúng. Dịch 394k abstract sang DE/AR rất đắt và không có căn cứ rõ. Không khuyến nghị |
| Multi-vector (ColBERT, BGE-M3 multi-vec) | MIRACL: BGE-M3 multi-vec 70,5 so với dense 69,2. MKQA 75,3 so với 75,1. Cải thiện nhỏ so với chi phí index đa vector | Index multi-vector cho 394k × khoảng 300 token là khoảng 118M vector, quá nặng trên Kaggle. Không khuyến nghị cho first stage, cùng lắm dùng để rescore pool |
| Chunking title+abstract | MLDR (tài liệu dài) cho thấy sparse và multi-vec giúp tài liệu dài (BGE-M3 All 65,0 so với Dense 52,5). Abstract ngắn nên lợi ích dự kiến nhỏ | Kiểm tra tỷ lệ abstract bị cắt ở 320 token. Nếu đáng kể, encode title+đoạn đầu và title+đoạn sau thành 2 vector, lấy max |
| MRL / giảm chiều | Arctic 2.0: cắt còn 256 chiều giữ khoảng 98–99% MTEB-R | Có thể giảm RAM FAISS nếu thêm nhiều nhánh |

---

## 8. Đề xuất áp dụng cho hệ thống của chúng ta

Mọi đề xuất dưới đây đều chạy trên `notebooks/archive/climatecheck-2027-ablation.ipynb`, không sửa notebook mốc V2.1.0-baseline. Chọn tham số trên dev, không dùng điểm Codabench.

**Thước đo chung (dùng cho mọi đề xuất):**

- (a) **Candidate recall@K**, với K ∈ {10, 20, 35, 50, 100, 200, 280, 500, 1000}, tính theo từng nhánh, sau fusion, và tách DE/AR.
- (b) **Task-1 proxy** trên dev: trung bình của R@2, R@5, R@10 và B-pref sau reranker hiện tại, giữ reranker cố định.
- (c) Báo cáo cả số truy vấn mà recall@280 bằng 0, gọi là "mất hẳn".

### Đề xuất 1. Đo đường cong recall@K của first stage (tiền đề)

- **Căn cứ:** "Drowning in Documents"; NeuCLIR (R@1000 khoảng 0,9). Đây là phần còn thiếu trong quan sát hiện tại.
- **Thay đổi:** không đổi pipeline. Lưu toàn bộ ranking top-1000 của 4 nhánh và kết quả sau RRF trên dev, rồi tính (a) và (c).
- **Chi phí:** không đáng kể, CPU là đủ nếu đã có điểm của các nhánh.
- **Rủi ro:** không có.
- **Ưu tiên:** **P0**. Mọi đề xuất sau đều cần số này.

### Đề xuất 2. Sửa nhánh dịch AR: mã phương ngữ và NLLB-distilled-1.3B, kèm nhiều bản dịch

- **Căn cứ:**
  - FLORES-200: apc→eng 59,7 (600M) → 62,8 (distilled-1.3B); ajp→eng 62,5 → 65,4.
  - TARJAMAT: mã phương ngữ giúp JOR (+5,4 BLEU) nhưng hại PAL (−2,4).
  - XOR-Retrieve: chất lượng MT tác động lớn đến recall (GMT 67,2 so với MT yếu 50,0 R@5kt).
- **Thay đổi:**
  1. Kiểm tra mã `src_lang` đang dùng cho AR. Hiện chưa biết là `arb_Arab` hay mã khác.
  2. Thay `nllb-200-distilled-600M` bằng `nllb-200-distilled-1.3B`, giữ beam 3.
  3. Thử sinh 3 bản dịch theo `arb_Arab`, `apc_Arab`, `ajp_Arab`, rồi chọn một trong hai cách: (i) nối 3 bản cho BM25, hoặc (ii) coi mỗi bản là một truy vấn và fuse ở mức điểm.
  4. Với DE, đổi sang 1.3B chỉ là tùy chọn (+1,4 chrF++).
- **Chi phí:** khoảng 2,6 GB VRAM fp16. Dịch khoảng 1.560 claim train/dev và tập test chỉ mất vài phút trên một T4. Encode lại truy vấn không đáng kể. Không cần re-index corpus.
- **Rủi ro:** FLORES phương ngữ được dịch từ tiếng Anh nên có thể lạc quan. Nhiều bản dịch có thể thêm nhiễu cho BM25. Giấy phép NLLB là CC-BY-NC-4.0, giống bản 600M đang dùng.
- **Ưu tiên:** **P0**: chi phí thấp, nhắm đúng điểm yếu AR.
- **Đo trên dev:** recall@K nhánh BM25-EN và dense-EN, tách riêng AR, so 600M với 1.3B và từng mã. Có thể chấm chrF giữa các bản dịch nếu có bản dịch tham chiếu tiếng Anh của claim (chưa biết dữ liệu có hay không).

### Đề xuất 3. Thay RRF bằng fusion có trọng số tune trên dev, theo ngôn ngữ

- **Căn cứ:** Bruch et al. TOIS 2023, CC > RRF (SciFact 0,753 so với 0,730), α hội tụ với dưới 5% dữ liệu, RRF nhạy tham số. ClimateSense 2026 dùng RRF nhưng ở tầng reranker.
- **Thay đổi:** thử theo thứ tự:
  1. **Weighted RRF**: trọng số w_i cho mỗi nhánh, k chung, tune trên dev.
  2. **CC**: Σ w_i · norm(s_i), chuẩn hóa min-max hoặc z-score trên top-1000 mỗi nhánh. Tài liệu không có trong nhánh nhận điểm sàn.
  3. Bộ trọng số riêng cho DE và AR.
  4. Thay quota top-35 mỗi nhánh bằng cắt sau fusion.
  - Tune bằng grid nhỏ hoặc Optuna trên dev, với cross-validation 5-fold theo claim để tránh overfit.
- **Chi phí:** chỉ CPU, vài phút.
- **Rủi ro:** overfit trọng số trên khoảng 780 claim mỗi ngôn ngữ, giảm thiểu bằng CV. Điểm BM25 (FTS5 `bm25()` cho giá trị âm) cần đổi dấu và chuẩn hóa đúng.
- **Ưu tiên:** **P0**.
- **Đo trên dev:** recall@{35, 100, 280} sau fusion và Task-1 proxy, so với RRF k=40 hiện tại.

### Đề xuất 4. Thay hoặc thêm nhánh dense đời mới trên bản dịch EN

- **Căn cứ:**
  - ClimateFEVER nDCG@10: mE5-base 23,9 / mE5-large 25,7, so với Qwen3-Embedding-0.6B 42,1, Arctic-l-v2 41,8, Arctic-m-v2 38,1, gte-mb 34,8.
  - SciFact: Qwen3-0.6B 69,7, Arctic-m 72,3, gte-mb 73,4, mE5-base 69,7.
  - Kết quả mE5-large không giúp là khớp với benchmark: khoảng cách base–large rất nhỏ trên ClimateFEVER.
- **Thay đổi:**
  - Thêm nhánh thứ 5: **Qwen3-Embedding-0.6B** trên bản dịch EN, với instruction tiếng Anh, ví dụ `Instruct: Given a claim about climate change, retrieve scientific abstracts that support or refute it\nQuery:`. Tài liệu không có instruction. Dùng 1024 chiều, hoặc cắt còn 512 nếu thiếu RAM.
  - Phương án rẻ hơn: **snowflake-arctic-embed-m-v2.0** (305M).
  - Giữ mE5-base cho truy vấn gốc DE, vì MLQA cho thấy deu-eng chỉ hụt khoảng 0,07.
  - Với truy vấn gốc AR, có thể thử Qwen3-0.6B (ara-eng 0,622 so với mE5-base 0,542, chiều chưa xác minh).
- **Chi phí:** encode 394k abstract với Qwen3-0.6B mất khoảng 30–45 phút trên 2×T4, hoặc khoảng 15 phút với Arctic-m (ước lượng, chưa đo). VRAM khoảng 1–2 GB weight cộng activation. FAISS khoảng 1,6 GB ở fp32 với 1024 chiều. Lưu embedding thành dataset Kaggle để tái dùng.
- **Rủi ro:** fp16 trên T4 với Qwen3 có thể tràn số. ClimateFEVER không phải abstract khoa học. Như bài học e5-large, lợi ích benchmark có thể không chuyển thành lợi ích Task-1 nếu nhánh BM25-EN vốn đã bao phủ.
- **Ưu tiên:** **P1**, ngay sau P0. Chỉ giữ lại nếu recall@280 sau fusion tăng trên dev.
- **Đo trên dev:** recall@K riêng của nhánh mới, recall@K sau fusion, và số truy vấn "mất hẳn" được cứu.

### Đề xuất 5. Fine-tune bi-encoder với hard negatives từ pipeline

- **Căn cứ:** baseline ClimateCheck 2026 fine-tune E5-large-v2; GPL và QGen cho thấy domain adaptation giúp khoảng +7–9 nDCG từ baseline yếu; hard negative không lọc có thể hại (QGen kèm hard negatives 59,6 so với 63,8); Goworek cho thấy hard negatives tốt hơn easy.
- **Thay đổi:**
  - Fine-tune mE5-base, hoặc model thắng ở Đề xuất 4 nếu đủ nhỏ, như arctic-m hay gte-mb.
  - Mất mát MNRL, cặp (claim, abstract dương), với 4–7 hard negative lấy từ hạng 30–200 của fusion.
  - Lọc negative có điểm cross-encoder quá gần positive, theo kiểu positive-aware.
  - Dữ liệu gồm cả claim gốc DE/AR lẫn bản dịch EN. Train trên fold train, đánh giá trên fold dev.
- **Chi phí:** khoảng 1.560 claim × số positive, 1–3 epoch, mất khoảng dưới 1 giờ trên một T4 với model base ở fp16 (ước lượng). Sau đó phải **encode lại toàn corpus**, xem bảng mục 3.3.
- **Rủi ro:**
  - Overfit với ít dữ liệu.
  - False negative do nhãn thưa.
  - Phải re-index mỗi lần thử.
  - Rò rỉ nếu claim dev và train trùng nội dung, ví dụ cùng claim gốc được dịch sang DE và AR. Chưa biết dữ liệu có đặc điểm này không, cần kiểm tra để chia fold theo nhóm.
- **Ưu tiên:** **P1–P2**.
- **Đo trên dev:** recall@K của nhánh dense trước và sau fine-tune, với CV theo nhóm claim.

### Đề xuất 6. Bản dịch AR bằng LLM làm nhánh truy vấn bổ sung

- **Căn cứ:** TARJAMAT (GPT-4 23,12 so với NLLB 12,97 BLEU trung bình →EN); Yakhni & Chehab (LLM tốt hơn trên nội dung Lebanon xác thực); Jon et al. 2026 (LLM 4B kém, LLM lớn tốt).
- **Thay đổi:** dịch claim AR bằng một LLM khoảng 7–9B lượng tử 4-bit chạy được trên T4, ví dụ Qwen2.5-7B-Instruct, Aya Expanse 8B (CC-BY-NC) hoặc Gemma-2-9B. Dùng prompt few-shot gồm 3–5 cặp Levantine→EN, có thể lấy từ claim train nếu có bản EN. Đưa bản dịch này thành truy vấn thêm cho BM25-EN và dense-EN, fuse cùng bản dịch NLLB.
- **Chi phí:** khoảng 5–6 GB VRAM ở 4-bit. Khoảng 780–1.000 claim ngắn mất khoảng 10–30 phút với HF generate (ước lượng). vLLM trên T4 cần kiểm tra tương thích.
- **Rủi ro:**
  - Chưa có benchmark Levantine→EN trực tiếp so sánh các LLM khoảng 7B với NLLB-1.3B.
  - LLM có thể "sửa" hoặc diễn giải claim, làm trôi số liệu hay phủ định.
  - Giấy phép Aya là NC.
- **Ưu tiên:** **P2**. Chỉ làm sau Đề xuất 2, và nếu AR vẫn tụt sau khi sửa NLLB.
- **Đo trên dev:** recall@K tách AR, kèm kiểm tra thủ công khoảng 30 bản dịch về số liệu và phủ định.

### Đề xuất 7. Query expansion có kiểm soát cho nhánh BM25 (HyDE/Q2D/CSQE)

- **Căn cứ:** Query2doc làm BM25 trên SciFact tăng +2,1 và TREC-COVID +6,6, nhưng làm dense E5 trên SciFact giảm −2,9. CSQE giảm hallucination nhờ trích câu từ top-k. Abe et al. 2025 cảnh báo QE hại với truy vấn lạ hoặc mơ hồ.
- **Thay đổi:** với mỗi claim (bản dịch EN), LLM khoảng 7B sinh một pseudo-abstract ngắn khoảng 80–120 từ (kiểu HyDE/Q2D), hoặc trích 2 câu then chốt từ top-10 BM25 (kiểu CSQE). Tạo nhánh BM25 thứ 5 theo dạng truy vấn lặp 5 lần nối với văn bản sinh. **Không** đưa văn bản sinh vào nhánh dense.
- **Chi phí:** khoảng 1.560 + n_test lần sinh ngắn, mất khoảng 20–60 phút trên T4 với 4-bit (ước lượng).
- **Rủi ro:** hallucination, trôi số liệu hay phủ định, và nhiễu với claim mơ hồ. Lợi ích có thể trùng với nhánh rare-term đã có.
- **Ưu tiên:** **P2**.
- **Đo trên dev:** recall@K của nhánh mới, phần đóng góp biên sau fusion, và phân tích riêng các claim có số hoặc phủ định.

### Đề xuất 8. Rescore candidate pool bằng embedding lớn (Qwen3-Embedding-4B)

- **Căn cứ:** Qwen3-4B đạt SciFact 78,3, ClimateFEVER 47,4, MLQA ara-eng 0,740, cao nhất trong nhóm vừa T4.
- **Thay đổi:** không index toàn corpus. Chỉ encode các abstract duy nhất xuất hiện trong pool top-K của dev và test, rồi dùng cosine như một tín hiệu bổ sung trong fusion, hoặc làm tầng trước reranker.
- **Chi phí:** khoảng 8 GB weight fp16 trên một T4. Số abstract duy nhất trong pool chưa biết. Với 50–150k abstract, ước lượng khoảng 1–3 giờ trên một T4 (chưa đo).
- **Rủi ro:** fp16 tràn số. Không tăng recall của pool, chỉ sắp xếp lại. Có thể trùng vai trò với cross-encoder.
- **Ưu tiên:** **P2–P3**.
- **Đo trên dev:** recall@{35, 50, 100} trong pool sau rescore và Task-1 proxy.

### Đề xuất 9 (không khuyến nghị lúc này)

- BGE-M3 sparse hoặc multi-vector cho first stage: sparse yếu khi xuyên ngữ, và BGE-M3 yếu trên miền khoa học tiếng Anh.
- Dịch corpus sang DE/AR.
- doc2query cho 394k abstract.
- jina-v3: giấy phép NC, lại không hơn Arctic hay Qwen3-0.6B trên các tập liên quan.
- GPL toàn corpus.

**Thứ tự thực hiện gợi ý:** 1 → 3 → 2 → 4 → 5 → (6, 7, 8 tùy kết quả). Mỗi bước ghi vào `PROGRESS.md` với trạng thái "đã cài đặt" hoặc "đã kiểm chứng trên dev".

---

## 9. Tài liệu tham khảo

**CLIR và benchmark xuyên ngữ**

- Asai et al. 2021. *XOR QA: Cross-lingual Open-Retrieval Question Answering.* NAACL. https://arxiv.org/abs/2010.11856
- Lawrie et al. 2024. *Overview of the TREC 2023 NeuCLIR Track.* https://arxiv.org/abs/2404.08071 (HTML: https://arxiv.org/html/2404.08071v1)
- Ogundepo et al. 2022. *AfriCLIRMatrix.* EMNLP. https://aclanthology.org/2022.emnlp-main.597/
- Goworek et al. 2025. *What Drives Cross-lingual Ranking? Retrieval Approaches with Multilingual Language Models.* https://arxiv.org/abs/2511.19324
- *The Cross-Lingual Cost: Retrieval Biases in RAG over Arabic-English Corpora.* 2025. https://arxiv.org/abs/2507.07543
- *NeuCLIRBench.* 2025. https://arxiv.org/abs/2511.14758
- (Ban tổ chức) 2025. *SemEval-2025 Task 7: Multilingual and Crosslingual Fact-Checked Claim Retrieval.* https://arxiv.org/abs/2505.10740
- Lewis et al. 2020. *MLQA.* ACL. https://aclanthology.org/2020.acl-main.653/ ; MTEB task `MLQARetrieval`: https://github.com/embeddings-benchmark/mteb

**ClimateCheck**

- Abu Ahmad, Usmanova, Rehm. 2025. *The ClimateCheck Shared Task.* SDP 2025. https://aclanthology.org/2025.sdp-1.24
- *ClimateCheck 2026 overview.* https://arxiv.org/abs/2603.26449

**Dịch máy và phương ngữ Ả Rập**

- NLLB Team 2022. *No Language Left Behind.* https://arxiv.org/abs/2207.04672 ; checkpoint và metrics: https://github.com/facebookresearch/fairseq/tree/nllb ; metrics CSV: https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_dense_distill_600m/metrics.csv (tương tự cho `nllb_200_dense_distill_1b`, `nllb_200_dense_1b`, `nllb_200_dense_3b`, `nllb_200_moe_54b`)
- Kadaoui et al. 2023. *TARJAMAT: Evaluation of Bard and ChatGPT on Machine Translation of Ten Arabic Varieties.* https://arxiv.org/abs/2308.03051
- Jon, Bondok, Bojar. 2026. *Current state of LLMs for Arabic dialectal machine translation.* AbjadNLP 2026. https://aclanthology.org/2026.abjadnlp-1.41/ ; https://arxiv.org/abs/2611.02271
- Yakhni & Chehab. 2025. *Can LLMs Translate Cultural Nuance in Dialects? A Case Study on Lebanese Arabic.* AbjadNLP 2025. https://aclanthology.org/2025.abjadnlp-1.13/
- Alabdullah, Han, Lin. 2025. *Advancing Dialectal Arabic to Modern Standard Arabic Machine Translation.* https://arxiv.org/abs/2507.20301
- MADLAD-400 3B MT model card. https://huggingface.co/google/madlad400-3b-mt

**Dense, sparse và embedding**

- Wang et al. 2024. *Multilingual E5 Text Embeddings: A Technical Report.* https://arxiv.org/abs/2402.05672
- Chen et al. 2024. *M3-Embedding (BGE-M3).* https://arxiv.org/abs/2402.03216 (HTML v4: https://arxiv.org/html/2402.03216v4)
- Qwen3-Embedding model card. https://huggingface.co/Qwen/Qwen3-Embedding-0.6B ; https://huggingface.co/Qwen/Qwen3-Embedding-4B
- Snowflake 2024. *Arctic-Embed 2.0* (arXiv 2412.04506). https://arxiv.org/abs/2412.04506 ; https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0
- gte-multilingual-base. https://huggingface.co/Alibaba-NLP/gte-multilingual-base
- nomic-embed-text-v2-moe. https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe
- jina-embeddings-v3 (CC-BY-NC-4.0). https://huggingface.co/jinaai/jina-embeddings-v3
- KaLM-embedding-multilingual-mini-instruct-v2. https://huggingface.co/HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v2
- SPLADE-v3. https://huggingface.co/naver/splade-v3
- MTEB results repository (nguồn của bảng mục 3.1 và MLQA). https://github.com/embeddings-benchmark/results
- Thakur et al. 2021. *BEIR.* https://arxiv.org/abs/2104.08663

**Fine-tune và dữ liệu giả**

- Wang et al. 2022. *GPL: Generative Pseudo Labeling.* NAACL. https://arxiv.org/abs/2112.07577
- Dai et al. 2022/2023. *Promptagator: Few-shot Dense Retrieval From 8 Examples.* https://arxiv.org/abs/2209.11755
- Moreira et al. 2024. *NV-Retriever: Improving text embedding models with effective hard-negative mining.* https://arxiv.org/abs/2407.15831

**Mở rộng truy vấn**

- Gao et al. 2023. *Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE).* ACL. https://arxiv.org/abs/2212.10496
- Wang, Yang, Wei. 2023. *Query2doc.* EMNLP. https://arxiv.org/abs/2303.07678
- Lei et al. 2024. *Corpus-Steered Query Expansion with Large Language Models (CSQE).* EACL. https://aclanthology.org/2024.eacl-short.34 ; https://arxiv.org/abs/2402.18031
- Shen et al. 2023. *Large Language Models are Strong Zero-Shot Retriever (LameR).* https://arxiv.org/abs/2304.14233
- Zhang et al. 2024. *Exploring the Best Practices of Query Expansion with LLMs (MuGI).* https://arxiv.org/abs/2401.06311
- Jagerman et al. 2023. *Query Expansion by Prompting Large Language Models.* https://arxiv.org/abs/2305.03653
- Abe et al. 2025. *LLM-based Query Expansion Fails for Unfamiliar and Ambiguous Queries.* SIGIR. https://arxiv.org/abs/2505.12694

**Fusion và độ sâu rerank**

- Bruch, Gai, Ingber. 2023. *An Analysis of Fusion Functions for Hybrid Retrieval.* ACM TOIS, DOI 10.1145/3596512. https://arxiv.org/abs/2210.11934
- Cormack, Clarke, Büttcher. 2009. *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR. https://dl.acm.org/doi/10.1145/1571941.1572114 (DOI chưa xác minh lại)
- Hsu et al. 2025. *DAT: Dynamic Alpha Tuning for Hybrid Retrieval in RAG.* https://arxiv.org/abs/2503.23013
- Jacob et al. 2024. *Drowning in Documents: Consequences of Scaling Reranker Inference.* https://arxiv.org/abs/2411.11767

**Mẹo phía tài liệu**

- Gospodinov, MacAvaney, Macdonald. 2023. *Doc2Query--: When Less is More.* ECIR. https://arxiv.org/abs/2301.03266
