# Chất lượng dịch máy × BM25, dense retrieval, cross-encoder trong truy hồi đa ngữ, và cách dùng nhiều bản dịch của cùng một truy vấn

Ghi ngày 2026-12-27. Quy ước: mọi con số ở mục "Cited Findings" lấy từ nguồn được gắn link; suy luận về dự án chỉ nằm ở "Inferences". Mức đọc của từng nguồn (toàn văn / một phần / chỉ abstract / chỉ snippet) ở bảng cuối mục 8. "Đã kiểm ảnh" nghĩa là bảng số được đọc trên ảnh trang PDF, không chỉ qua pdftotext. Các bài đã có trong `docs/research/*` trước đây không nhắc lại, trừ khi đọc sâu hơn.

## 1. Chất lượng dịch máy lan truyền thế nào tới BM25, learned sparse, bi-encoder và cross-encoder?

### Takeaway

Lỗi dịch làm hại mọi loại mô hình; mức mất tương đối của BM25 bằng hoặc lớn hơn cross-encoder một chút, còn dense đa ngữ đọc thẳng truy vấn gốc thì ít phụ thuộc MT nhất. Ba bài tách được riêng tầng rerank (Penha, NeuralMind, Adeyemi) đều cho thấy cross-encoder tự nó nhạy với cách diễn đạt truy vấn, tức ủng hộ một nửa L29; không bài nào ủng hộ mệnh đề mạnh "cross-encoder hưởng lợi nhiều nhất", và không bài nào đo việc *thêm* bản dịch thứ hai.

### Cited Findings

**Tách riêng cross-encoder / reranker trên pool cố định**

- Penha, Câmara & Hauff, ECIR 2022 là bài tách bạch rõ nhất. TREC-DL-2019 (43 truy vấn) và ANTIQUE (200 truy vấn), BM25 lấy 100 tài liệu rồi rerank, paired t-test hai phía. Khi cả pipeline dùng biến thể truy vấn (lỗi chính tả, paraphrase, dịch vòng, đổi thứ tự từ), nDCG@10 giảm trung bình khoảng 20%; khi tầng đầu giữ truy vấn gốc và *chỉ reranker* dùng biến thể, vẫn giảm 9%, có ý nghĩa thống kê. [arXiv 2111.13057](https://arxiv.org/abs/2111.13057)
- Cùng bài, riêng biến thể dịch vòng Anh→Đức→Anh bằng M2M100-418M (chỉ 23 và 93 biến thể hợp lệ, còn lại thay bằng truy vấn gốc; đã kiểm ảnh Table 5; phần trăm do tôi tính), nDCG@10: [arXiv 2111.13057](https://arxiv.org/abs/2111.13057)

| Mô hình | TREC-DL-2019 gốc → dịch vòng | ANTIQUE gốc → dịch vòng |
|---|---|---|
| BM25 | 0,4795 → 0,3964 (−17,3%) | 0,2286 → 0,1618 (−29,2%) |
| BM25+RM3 | 0,5156 → 0,4195 (−18,6%) | |
| EPIC (sparse học được) | 0,6240 → 0,5301 (−15,0%) | |
| BERT cross-encoder | 0,6449 → 0,5467 (−15,2%) | 0,4212 → 0,3045 (−27,7%) |
| T5 reranker | 0,6997 → 0,6058 (−13,4%) | 0,3338 → 0,2584 (−22,6%) |

- NeuralMind tại NeuCLIR 2022 (HC4 test, reranker mT5-XXL, nDCG@20; đã kiểm ảnh Table 1–3): tiếng Trung, cùng một pool BM25 (Youdao) 0,2679, rerank bằng truy vấn dịch Youdao được 0,5516, bằng truy vấn tiếng Anh gốc 0,5533, còn dòng mang nhãn "-mt" chỉ 0,4667 (−0,085; bài không giải thích nhãn "-mt" là hệ dịch nào). [arXiv 2303.16145](https://arxiv.org/abs/2303.16145)
- Cùng bài: tiếng Ba Tư, pool BM25 Bing 0,3984: rerank bằng truy vấn tiếng Anh 0,5558; Bing title+desc 0,5639; Bing chỉ desc 0,5813. Tiếng Nga, pool 0,3078: tiếng Anh 0,4369; Bing desc 0,4513. Trong khi đó BM25 theo hệ dịch gần như phẳng ở tiếng Trung (0,268–0,276 với bốn hệ MT, người dịch 0,260) nhưng dao động ở tiếng Ba Tư (Bing 0,398, Facebook 0,381, Huawei 0,336, người dịch 0,449). Không có kiểm định, bài không ghi số truy vấn cạnh bảng. [arXiv 2303.16145](https://arxiv.org/abs/2303.16145)
- Adeyemi et al. (CIRAL, 80–100 truy vấn mỗi ngôn ngữ, Hausa/Somali/Swahili/Yoruba, pool cố định BM25-DT top 100, nDCG@20): RankGPT4 đa ngữ 0,3577/0,3268/0,2991/0,4738; khi đổi đoạn văn sang tiếng Anh bằng NLLB-1.3B 0,3967/0,3812/0,3694/0,5355. Không có kiểm định ý nghĩa. [arXiv 2312.16159](https://arxiv.org/abs/2312.16159)
- Cùng bài, BLEU không dự đoán được lợi ích cho rerank: truy vấn do chính GPT-4 dịch (BLEU trung bình 22,3) cho 0,3458/0,3487/0,3559/0,4834, còn Google Translate (BLEU 46,5) cho 0,3523/0,3159/0,3012/0,4386. Lưu ý nhiễu: bản GPT-4 là RRF trên 3 mẫu dịch, nên lợi ích có thể đến từ việc gộp mẫu. [arXiv 2312.16159](https://arxiv.org/abs/2312.16159)

**Sparse so với dense, có kiểm soát chất lượng dịch**

- CLIRudit (357.710 truy vấn từ khoá tiếng Anh → 16.389 abstract tiếng Pháp; bootstrap 1000 lần, không CI nào rộng quá 0,003; đã kiểm ảnh Table 1). MAP theo cột không dịch / dịch truy vấn (GPT-4o-mini) / dịch tài liệu Opus / Llama-3.2 / GPT-4o-mini / bản gốc tiếng Anh. [arXiv 2504.16264](https://arxiv.org/abs/2504.16264)

| Bộ truy hồi | Không dịch | Dịch truy vấn | DT Opus | DT Llama | DT GPT-4o-mini | Gold |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0,181 | 0,390 | 0,488 | 0,513 | 0,549 | 0,611 |
| SPLADE++ | 0,284 | 0,426 | 0,530 | 0,548 | 0,572 | 0,609 |
| BGE-M3-sparse | 0,177 | 0,458 | 0,413 | 0,434 | 0,460 | 0,511 |
| mE5 | 0,434 | 0,412 | 0,448 | 0,480 | 0,490 | 0,526 |
| NV-Embed-v2 | 0,580 | 0,575 | 0,541 | 0,569 | 0,586 | 0,600 |
| BGE-m-gemma2 | 0,571 | 0,543 | 0,533 | 0,548 | 0,560 | 0,571 |
| PLAID-X | 0,578 | 0,548 | 0,539 | 0,572 | 0,586 | 0,605 |

- Từ bảng trên: đi từ bản dịch tài liệu tệ nhất (Opus, BLEU 10,77) tới tốt nhất (GPT-4o-mini, BLEU 34,41), BM25 tăng 0,061 MAP, SPLADE++ 0,042, mE5 0,042, PLAID-X 0,047, NV-Embed-v2 0,045, BGE-m-gemma2 0,027. Thứ tự BLEU trùng thứ tự MAP. Dịch truy vấn làm hại mọi dense đa ngữ lớn (NV-Embed −0,005, BGE-m-gemma2 −0,028, PLAID-X −0,030). Không có reranker trong bài. [arXiv 2504.16264](https://arxiv.org/abs/2504.16264)
- ColBERT-X (truy vấn title tiếng Anh, tài liệu 7 ngôn ngữ, MAP, paired t-test hiệu chỉnh Holm; đã kiểm ảnh Table 2 và 4), người dịch truy vấn → máy dịch truy vấn: BM25 Trung 0,301→0,237, Ba Tư 0,276→0,211, Pháp 0,403→0,387, Đức 0,304→0,263, Ý 0,350→0,275, Nga 0,452→0,377, Tây Ban Nha 0,452→0,405; ColBERT-X zero-shot 0,510→0,450, 0,343→0,297, 0,401→0,382, 0,360→0,328, 0,328→0,272, 0,479→0,418, 0,418→0,379. Trung bình tương đối (tôi tính): BM25 −15,8%, ColBERT-X −11,1%. [arXiv 2201.08471](https://arxiv.org/abs/2201.08471)
- Cùng bài, ba hệ MT tăng dần chất lượng (OpusMT / Sockeye 1 / Sockeye 2), ColBERT-X dịch truy vấn: Nga 0,418/0,442/0,461 (BLEU 26,3/32,1/35,9), Trung 0,411/0,391/0,450 (BLEU 14,6/25,8/38,6), Ba Tư –/0,230/0,297 (BLEU –/4,4/20,2). Quan hệ tăng nhưng không đơn điệu ở tiếng Trung. Reranker mT5 trên BM25 dịch truy vấn: Đức 0,263→0,297, nhưng Pháp 0,387→0,333, tức rerank có thể làm hại. [arXiv 2201.08471](https://arxiv.org/abs/2201.08471)
- Tìm kiếm thương mại điện tử của Amazon (12 cặp ngôn ngữ, 4000 truy vấn mỗi cửa hàng, nDCG@16 ×100, không có kiểm định): mỗi điểm BLEU đổi được từ 0,11 điểm nDCG (Bồ→Tây Ban Nha) đến 1,04 (Malayalam→Anh). Đức→Anh: để nguyên 17,78; MT chung 46,91 (BLEU 46,74); MT chỉnh theo miền 51,54 (BLEU 60,93); người dịch 60,27. Phần lớn lợi ích đến từ "có dịch", mỗi điểm BLEU tăng thêm chỉ còn khoảng 0,33. [arXiv 2302.00119](https://arxiv.org/abs/2302.00119)
- NAVER tại NeuCLIR 2022: rerank trên tài liệu dịch về tiếng Anh luôn hơn rerank đơn ngữ; ở một chủ đề, chỉ khác cách chép tên (Zelenskiy/Zelensky) đã đưa recall của SPLADE từ 21,05% (dịch tài liệu) xuống 15,79% (máy dịch truy vấn) và 7,89% (người dịch truy vấn). [arXiv 2303.11171](https://arxiv.org/abs/2303.11171)
- Tweet tiếng Hindi → bài fact-check tiếng Anh, MAP@1: BM25 với truy vấn Google dịch 47,95%, LaBSE đọc thẳng tiếng Hindi 55,48%, multilingual MPNet 43,15%; tác giả đổ cho lỗi dịch nhưng không tách được. Ở tập đơn ngữ thì BM25 ngang hoặc hơn embedding. [arXiv 2202.07094](https://arxiv.org/abs/2202.07094)
- X-IBIS, CheckThat! 2026 (dev tiếng Đức, MRR@5): RRF giữa E5 và BM25 tăng từ 0,230 (truy vấn gốc) lên 0,366 (GPT-4o-mini dịch). [CEUR Vol-4283 paper 62](https://ceur-ws.org/Vol-4283/paper62.pdf)
- Zhu & Wang 2006 (EN→ZH, chủ đề TREC, làm hỏng hệ dịch có kiểm soát): tương quan NIST–MAP 0,95–0,97. Với truy vấn title, hỏng luật cú pháp làm NIST −19,57% nhưng MAP chỉ −10,11%; hỏng từ điển làm NIST −18,33% và MAP −39,41%. Với truy vấn description, tương ứng −3,58%→−4,10% và −10,77%→−14,11%. Lỗi chọn từ hại truy hồi hơn lỗi cú pháp nhiều lần. [ACL P06-1075](https://aclanthology.org/P06-1075/)
- Dolamic & Savoy 2010 (284 truy vấn title, báo chí tiếng Anh CLEF): từ tiếng Đức, MAP giảm trung bình 9,3% với Google và 26,7% với Yahoo so với đơn ngữ; từ tiếng Trung 18,2% và 45,1%; khác biệt Google–Yahoo luôn có ý nghĩa. Mức giảm gần như nhau giữa các mô hình IR (DFR, Okapi, LM). Lỗi điển hình: tên riêng bị dịch nghĩa ("Schneider"→"cutter"), từ đa nghĩa, từ ghép tiếng Đức để nguyên. [Libra UniNE](https://libra.unine.ch/bitstreams/48f6d11f-31f3-4c24-aa95-26287a022374/download)
- BEIR-NL (dịch EN→NL→EN cả truy vấn lẫn tài liệu, 5 bộ BEIR, nDCG@10): BM25 38,5→36,6, gte-multilingual-base 46,3→43,7. Trên SciFact: BM25 69,1→68,2, dense 73,4→71,7. Ở đây dense mất nhiều hơn BM25; không có kiểm định. [arXiv 2412.08329](https://arxiv.org/abs/2412.08329)
- Tetun CLIR (2026): BLEU cao hơn không luôn cho truy hồi tốt hơn (Google có BLEU tốt nhất chiều Bồ→Tetun nhưng Claude 3.7 truy hồi tốt hơn; GPT-4.5 có BLEU tốt nhất chiều Anh nhưng thua Google khi truy hồi); thấp hơn đơn ngữ tới 26,95 điểm. Chỉ dùng phát biểu của tác giả vì Table 2 bị lệch hàng khi trích văn bản. [arXiv 2610.34362](https://arxiv.org/abs/2610.34362)

### Inferences

- **Phần của L29 được ủng hộ:** cross-encoder nhạy với cách diễn đạt truy vấn ngay cả khi pool không đổi (Penha −9%, NeuralMind tiếng Trung −0,085, Adeyemi). Điều này khớp với kết quả nội bộ là MiniLM bị giới hạn trong các cặp BGE đã chấm vẫn giữ +0,0138.
- **Phần của L29 không được ủng hộ:** tài liệu không cho thấy cross-encoder nhạy *hơn* BM25. Ở Penha và ColBERT-X, BM25 mất tương đối bằng hoặc nhiều hơn mô hình neural. Vì vậy câu "cross-encoder tiếng Anh hưởng lợi nhiều nhất" nên viết là kết quả của *hệ này*, không phải quy luật chung.
- Ba cách giải thích riêng cho hệ này, cần nêu cạnh L29: (a) MiniLM không được đọc claim gốc, còn BGE và dense thì có, trong khi điểm đứng riêng của nó thuộc nhóm cao nhất (0,3389 TB với NLLB); (b) BM25 chỉ góp ít cột trong LTR nên lợi ích của nó bị pha loãng; (c) L32 cho thấy MiniLM còn mang thông tin "cặp nào đã được chấm nhãn".
- Khác biệt giữa thí nghiệm của dự án và tài liệu: tài liệu đo *thay* bản dịch, dự án đo *thêm* bản dịch vào một hệ đã có BGE đọc claim gốc. Vì vậy có thể viết trong paper rằng "chưa thấy công trình nào đo riêng phần đóng góp này", kèm giới hạn là chỉ tìm qua arXiv API và WebSearch.
- Số của Amazon và ColBERT-X cùng gợi ý lợi ích giảm dần: từ "không dịch/dịch kém" lên "dịch khá" rất lớn, từ "khá" lên "tốt" nhỏ. Bản dịch mở đạt mức khá có thể đủ, nhưng kết quả nội bộ với Qwen3.5-9B (−0,0101 so với Claude) cho thấy với hệ này mức "khá" đó chưa tới.
- Việc BLEU không dự đoán lợi ích rerank (Adeyemi, Tetun) là lý do để chọn bản dịch mở bằng chỉ số truy hồi trên dev, không bằng bảng xếp hạng MT.

### Gaps

- Chưa tìm thấy bài nào đo cả BM25, dense và cross-encoder trên cùng dữ liệu với nhiều mức chất lượng dịch truy vấn. Gần nhất là Penha (truy vấn tiếng Anh bị làm hỏng, không phải CLIR) và ColBERT-X (ba mức MT, không có cross-encoder tách riêng).
- Penha thay biến thể không hợp lệ bằng truy vấn gốc, nên mức giảm trong bảng có thể thấp hơn mức thật.
- Nhãn "-mt" trong Table 3 của NeuralMind không được giải thích.

## 2. Dùng nhiều bản dịch cùng lúc: PSQ, n-best, nhiều hệ dịch, MBR, trung bình điểm, rank fusion, tăng cường lúc huấn luyện

### Takeaway

Với truy hồi từ vựng, gộp nhiều bản dịch giúp ổn định từ năm 2004 đến nay và khoảng trống theo từng truy vấn (oracle) gần bằng bản dịch của người. Với dense và reranker, bằng chứng yếu, trung tính hoặc âm (Penha: rank fusion các biến thể thua truy vấn gốc), và chưa thấy bài nào gộp nhiều hệ MT trước một cross-encoder.

### Cited Findings

- Savoy 2004 (CLEF 2002, khoảng 50 truy vấn mỗi ngôn ngữ, AP của Okapi; đã kiểm ảnh Table 7 và 9). Thứ tự Pháp/Ý/Tây Ban Nha/Đức: người dịch 48,41/41,05/51,71/39,83; công cụ dịch đơn tốt nhất 43,24/32,71/43,28/28,71; oracle chọn công cụ theo từng truy vấn 51,29/40,47/51,11/39,33. Công cụ tốt nhất chỉ thắng ở 11–14 trên 50 truy vấn. [Libra UniNE](https://libra.unine.ch/server/api/core/bitstreams/08bd7c1d-68f4-4b02-b3bc-cf6a1674a5ad/content)
- Cùng bài: nối 2 bản dịch tăng 7,8%/18,2%/11,0%/13,4% so với Babylon1 (có ý nghĩa); nối 3–4 bản đạt 48,56/35,82/45,63/33,34, tức hơn công cụ đơn tốt nhất khoảng 5,3/3,1/2,4/4,6 điểm AP (phép trừ của tôi, tác giả không kiểm định cặp này). [Libra UniNE](https://libra.unine.ch/server/api/core/bitstreams/08bd7c1d-68f4-4b02-b3bc-cf6a1674a5ad/content)
- PSQ-HMM (456 chủ đề, 8 bộ): R@100 dịch truy vấn BM25 (Google) 0,477, dịch tài liệu BM25 (Sockeye) 0,546, PSQ-HMM 0,585; MAP 0,267/0,302/0,332. PSQ hơn cả hai có ý nghĩa khi lấy trung bình (paired t-test, p<0,05). CLEF tiếng Đức: R@100 0,438/0,629/0,677. Ngoại lệ: NeuCLIR tiếng Trung MAP 0,242/0,264/0,238. Tác giả cho rằng giữ nhiều phương án dịch bù được cho hệ dịch thống kê yếu. [arXiv 2404.18797](https://arxiv.org/abs/2404.18797)
- Nikoulina et al. 2012 (CLEF AdHoc-TEL 2009, 50 truy vấn, Moses; đã kiểm ảnh): MAP 1-best → nối 5-best: Fr-En 0,1828→0,2186; De-En 0,0941→0,0942; En-Fr 0,1504→0,1543; En-De 0,1009→0,1157. Xếp lại 1000-best theo mục tiêu MAP thêm 1–2,5 điểm MAP. Tối ưu theo thể loại truy vấn tăng MAP trong khi BLEU giảm ở 3 cặp. [ACL E12-1012](https://aclanthology.org/E12-1012/)
- Adeyemi et al.: RRF trên 3 mẫu dịch của chính LLM cho kết quả ngang hoặc hơn Google Translate ở 3/4 ngôn ngữ dù BLEU chỉ bằng nửa (số ở mục 1). [arXiv 2312.16159](https://arxiv.org/abs/2312.16159)
- **Kết quả âm cho rank fusion:** gộp các biến thể truy vấn bằng RRF không hơn truy vấn gốc (đã kiểm ảnh Table 7). TREC-DL-2019: BM25 0,4746 so với 0,4795; BERT 0,6031 so với 0,6449; T5 0,6453 so với 0,6997. ANTIQUE: BERT 0,3179 so với 0,4212; T5 0,2729 so với 0,3338. Trong khi đó oracle chọn biến thể tốt nhất cho từng truy vấn đạt BM25 0,5401, BERT 0,7194, T5 0,7595 (DL19). Giới hạn: đơn ngữ tiếng Anh, và nhiều biến thể là bản bị làm hỏng. [arXiv 2111.13057](https://arxiv.org/abs/2111.13057)
- Thêm một "góc nhìn" theo ngôn ngữ gốc bên cạnh góc nhìn tiếng Anh trong mô hình sparse MILCO (MIRACL, nDCG@10): trung bình 70,02→72,66, Ả Rập 77,77→80,79, Đức 60,55→62,83; chỉ dùng góc nhìn gốc thì còn 5,61. Đây là truy hồi đơn ngữ, tài liệu cùng ngôn ngữ với truy vấn. [arXiv 2510.00671](https://arxiv.org/abs/2510.00671)
- Nội suy embedding của truy vấn ở hai ngôn ngữ (BGE-M3, mMARCO, 105 cấu hình): giúp 88/105 cấu hình, trung bình +0,70 điểm nDCG@10; nhưng khi chỉ mục là tiếng Anh thì trung bình −0,04. Với chỉ mục tiếng Anh: E5 EN–AR −0,042, EN–DE +0,076; Jina +0,010 và +0,103. Tác giả khuyên chỉ dùng truy vấn tiếng Anh khi chỉ mục tiếng Anh. Lưu ý: truy vấn tiếng Anh ở đây là bản gốc, không phải MT. [arXiv 2606.13537](https://arxiv.org/abs/2606.13537)
- MBR trong MT (không đo truy hồi), IWSLT24 Levantine→Anh, Command-R fine-tuned: 34,4→34,5 BLEU và 0,805→0,812 COMET trên transcript người; trên đầu vào ASR 30,0→31,1 BLEU. [ACL 2024.iwslt-1.25](https://aclanthology.org/2024.iwslt-1.25/)
- Huấn luyện cross-encoder trên dữ liệu bản ngữ so với dữ liệu MT cùng công thức (Nostrano): NanoBEIR −0,002, luật EU +0,029, JuriFindIT −0,016, MLDR +0,032; phần lớn lợi thế đến từ negative được tuyển chọn và điểm teacher. Mỗi cấu hình một lần chạy; không thử trộn hai nguồn. [arXiv 2612.08384](https://arxiv.org/abs/2612.08384)

### Inferences

- Kết quả nội bộ khớp với xu hướng này: bản dịch thứ hai giúp BM25 rõ, dense gần như không; bản dịch thứ ba gần giống bản thứ hai không thêm gì (`add3` −0,0010).
- Penha phù hợp với kết quả âm nội bộ: thêm bản dịch kém hơn hoặc gần trùng không giúp. Nó cũng cảnh báo không nên trung bình đều các bản dịch có chất lượng rất khác nhau.
- Oracle của Savoy và Penha cho thấy khoảng trống nằm ở việc *chọn theo truy vấn*, nhưng bộ chọn thực tế khó học (mục 3), nên cột riêng cho từng bản dịch trong LTR là cách rẻ hơn bộ định tuyến.

### Gaps

- Không tìm thấy bài 2024–2026 nào gộp nhiều hệ MT trước một reranker neural, hoặc huấn luyện reranker với nhiều bản dịch cho cùng truy vấn. Đây là kết luận từ tìm kiếm, không phải chứng minh.
- Saleh & Pecina 2016 (n-best reranking cho CLIR y tế, DOI 10.1007/978-3-319-44564-9_5) chỉ thấy qua snippet, không lấy được số.

## 3. Ước lượng chất lượng dịch lúc truy vấn (QE) và dùng để định tuyến, gán trọng số hoặc làm đặc trưng LTR

### Takeaway

Không tìm thấy nghiên cứu nào chứng minh CometKiwi hay MetricX-QE dự đoán được hiệu quả truy hồi. Bằng chứng từ tác vụ hạ nguồn khác và từ định tuyến MT đều cho thấy QE cấp câu quá yếu để làm cổng; riêng dịch vòng còn tương quan âm ở cấp câu cho chiều Đức→Anh.

### Cited Findings

- Moghe et al. (9 metric MT, 3 tác vụ hạ nguồn: semantic parsing, QA có tiếng Ả Rập và Đức, theo dõi trạng thái hội thoại): tương quan MCC cấp câu giữa metric và thành công hạ nguồn đều ở mức không đáng kể (<0,3), ngưỡng tốt nhất không ổn định giữa ngôn ngữ và tác vụ; biến thể back-translation (round-trip) không tốt hơn. Truy hồi không được thử. [arXiv 2212.10297](https://arxiv.org/abs/2212.10297)
- RouteLMT (định tuyến câu từ mô hình nhỏ sang lớn): ngay cả oracle chất lượng của mô hình nhỏ chỉ tương quan 0,67 với mức lợi thật; Spearman với mức lợi: độ dài 0,24, độ hiếm từ 0,14, entropy 0,09, sentinel-src 0,31–0,34, RouteLMT 0,40. Mức lợi trung bình ở ngân sách 30%: ngẫu nhiên 5,83, độ dài 9,35, RouteLMT 12,13, oracle 19,48. Chỉ đo metric MT. [arXiv 2604.22520](https://arxiv.org/abs/2604.22520)
- Dịch vòng làm QE (WMT19; đã kiểm ảnh Table 3–4). Cấp câu, Kendall τ cho Đức→Anh (85 nghìn cặp): RTT-SentBLEU −0,169, RTT-chrF −0,114, RTT-BERTScore −0,085, RTT-SBERT −0,066; metric có tham chiếu chrF cũng chỉ 0,122. Cấp hệ thống, Pearson Đức→Anh: RTT-SBERT 0,761, RTT-BERTScore 0,654. Dịch vòng xếp hạng được *hệ dịch*, không xếp hạng được *câu*. [arXiv 2004.13937](https://arxiv.org/abs/2004.13937)
- Một bài khác nêu điểm dịch vòng dự đoán được điểm chiều xuôi ở nhiều cặp ngôn ngữ (mới đọc abstract và phần mở đầu, chưa đối chiếu số). [arXiv 2209.07351](https://arxiv.org/abs/2209.07351)
- WMT26 đánh giá chất lượng tự động, Task 2 (tương quan trung bình): Gemini-3.6-Flash 0,830 (hạng 1), Gemma 4 31B không tham chiếu 0,800 (hạng 10), Qwen3.6-35B-A3B 0,786, chrF 0,746, COMETKiwi22 0,575 (hạng 39/40). LLM được prompt hơn QE có giám sát. [ACL 2026.wmt-main.49](https://aclanthology.org/2026.wmt-main.49/)
- Một nghiên cứu 2026 kết luận QE cấp câu không nên là cơ sở duy nhất để định tuyến, và không có ngưỡng nào tách được lỗi nghiêm trọng (đọc abstract và một phần). [arXiv 2608.03577](https://arxiv.org/abs/2608.03577)
- QTT-RAG gắn nhãn chất lượng (do LLM chấm) vào tài liệu dịch trong RAG đa ngữ: gắn nhãn mềm so với lọc cứng cho kết quả lẫn lộn (ví dụ 41,3 so với 40,3; tiếng Trung 25,8 so với 26,8). Đo sinh văn bản, không đo xếp hạng. [ACL 2025.mrl-main.12](https://aclanthology.org/2025.mrl-main.12/)
- Lee et al., SIGIR 2010: học quyết định dịch hay giữ từng thuật ngữ, cải thiện có ý nghĩa CLIR Anh–Trung trên NTCIR-4/5 (chỉ đọc abstract). [DOI 10.1145/1835449.1835558](https://doi.org/10.1145/1835449.1835558)

### Inferences

- Kết quả âm trước đây của dự án với QPP và trọng số theo truy vấn cùng hướng với các bài này. Nếu vẫn thử, nên dùng độ bất đồng giữa hai bản dịch làm *đặc trưng* chứ không làm cổng, và đặt kỳ vọng thấp.

### Gaps

- Chưa thấy công trình nào tính tương quan CometKiwi/MetricX-QE với nDCG hay recall trong CLIR.

## 4. MT mở cho Levantine Arabic và Đức → Anh chạy được trên T4 16 GB

### Takeaway

Ứng viên mở đáng thử nhất là Index-Translate-9B (Apache 2.0, cùng nền Qwen3.5-9B mà dự án đã thử, có liệt kê `apc_Arab`) và TranslateGemma-12B (có dữ liệu North Levantine và Đức, giấy phép Gemma); Jais-2-8B (Apache 2.0) là phương án riêng cho AR. Chưa có số Levantine→Anh nào cho hai mô hình đầu, nên phải tự đo. NLLB-3.3B và MADLAD-10B không hơn NLLB-1.3B trên Levantine, nên bỏ.

### Cited Findings

- Giấy phép và kích thước, lấy từ siêu dữ liệu và model card chính thức trên Hugging Face ngày 2026-12-27. Dung lượng là của tệp GGUF, chưa tính bộ nhớ ngữ cảnh.

| Mô hình | Tham số | Giấy phép | Q4_K_M | Ả Rập / Đức |
|---|---:|---|---:|---|
| [Index-Translate-9B](https://huggingface.co/IndexTeam/Index-Translate-9B) | 9B | Apache 2.0 | 5,78 GB (chính thức) | ar, `apc_Arab`, de |
| [TranslateGemma-12B](https://huggingface.co/google/translategemma-12b-it) | 12,2B | Gemma, phải xin quyền | 7,30 GB (cộng đồng) | apc, arz, de trong dữ liệu SFT |
| [TranslateGemma-4B](https://huggingface.co/google/translategemma-4b-it) | 4,3B | Gemma, phải xin quyền | chưa tra | như trên |
| [Hy-MT3-7B](https://huggingface.co/tencent/Hy-MT3-7B) | 7,5B | Apache 2.0 | 5,15 GB (chính thức) | ar, de; không nêu phương ngữ |
| [Hy-MT2-7B](https://huggingface.co/tencent/Hy-MT2-7B) | 8,0B | Apache 2.0 | chưa tra | ar, de |
| [Jais-2-8B-Chat](https://huggingface.co/inception42/Jais-2-8B-Chat) | 8,1B | Apache 2.0, phải xin quyền tự động | 5,10 GB (chính thức) | ar; không có de |
| [Seed-X-PPO-7B](https://huggingface.co/ByteDance-Seed/Seed-X-PPO-7B) | 7,5B | OpenMDW | chưa tra | ar, de |
| [Fanar-1-9B](https://huggingface.co/QCRI/Fanar-1-9B-Instruct) | 8,8B | Apache 2.0 | chưa tra | ar; không có de |
| [ALLaM-7B-preview](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview) | 7,0B | Apache 2.0 | chưa tra | ar; không có de |
| [aya-expanse-8b](https://huggingface.co/CohereLabs/aya-expanse-8b), [command-r7b-arabic](https://huggingface.co/CohereLabs/c4ai-command-r7b-arabic-02-2025) | 8,0B | CC BY-NC 4.0 | chưa tra | ar, de |
| [command-a-translate](https://huggingface.co/CohereLabs/command-a-translate-08-2025) | 111B | CC BY-NC 4.0 | quá lớn cho T4 | ar, de |
| [Tower-Plus-9B](https://huggingface.co/Unbabel/Tower-Plus-9B) | 9,2B | CC BY-NC-SA 4.0 | chưa tra | de; **không có Ả Rập** |
| [NLLB-200-3.3B](https://huggingface.co/facebook/nllb-200-3.3B) | 3,3B | CC BY-NC 4.0 | – | apc, ajp, de |
| [MADLAD-400-10B](https://huggingface.co/google/madlad400-10b-mt) | 10,7B | Apache 2.0 | – | ar, de |

- Index-Translate (09/2026; đã kiểm ảnh Table 4) là bảng duy nhất tìm thấy đặt các ứng viên cạnh nhau. Do chính nhóm Index báo cáo, không có số riêng cho tiếng Ả Rập hay chiều →Anh; WMT24++ chỉ có chiều từ tiếng Anh. "FLORES phụ" là 1.040 hướng của 62 ngôn ngữ. [arXiv 2609.40181](https://arxiv.org/abs/2609.40181)

| Mô hình | FLORES COMET-22 | WMT26 (GPT-5.6-Sol chấm) | FLORES phụ COMET-22 | Sai ngôn ngữ đích | Tuân chỉ dẫn (IFMTBench) |
|---|---:|---:|---:|---:|---:|
| Index-Translate-9B | 0,8789 | 75,35 | 0,7992 | 4,0% | 0,8760 |
| TranslateGemma-12B | 0,8732 | 71,19 | 0,8021 | 1,7% | 0,2892 |
| Hy-MT2-7B | 0,8747 | 60,51 | 0,4626 | 35,7% | 0,8741 |
| Qwen3.5-9B | 0,8316 | 60,31 | 0,6774 | 11,2% | 0,5980 |
| GPT-5.6-Sol | 0,8650 | 89,10 | 0,7669 | 10,4% | 0,9367 |

- Index-Translate học trên nền Qwen3.5 thêm 167,77 tỷ token song ngữ và đơn ngữ của 150 ngôn ngữ, rồi SFT trên bản dịch do mô hình lớn sinh lại; danh sách ngôn ngữ có Levantine, Ai Cập, Najdi và Maroc. [arXiv 2609.40181](https://arxiv.org/abs/2609.40181)
- Hy-MT3-7B (11/2026; đã kiểm ảnh Table 2), điểm TransRubric của chính nhóm: Anh⇔XX 93,64, WMT26 81,74, so với Gemma4-E4B 88,29 và 65,36, Index-Translate-9B 92,49 và 79,86. Bảng không có TranslateGemma và không tách tiếng Ả Rập. [arXiv 2611.27673](https://arxiv.org/abs/2611.27673)
- **Cảnh báo về điểm FLORES:** Cultivar thay thực thể trong FLORES bằng thực thể địa phương (32 mô hình mở, 200 câu, 27 vùng, dịch về tiếng Anh; đã kiểm ảnh Table 3). BLEU trung bình thay đổi: Seed-X-PPO-7B −9,68, aya-expanse-8b −8,87, Hy-MT2-7B −2,16, NLLB-1.3B −0,79, MADLAD-7B −0,53, Qwen3.5-9B +0,61, Gemma-3-4B +0,96. Vùng Levantine Syria giảm trung bình 2,77 BLEU (khó thứ hai), Đức +0,02. Không có TranslateGemma hay Index-Translate. [arXiv 2608.09766](https://arxiv.org/abs/2608.09766)
- **Bằng chứng truy hồi trực tiếp cho TranslateGemma:** Varytrieval, CheckThat! 2026, dev tiếng Đức 386 bài đăng, MRR@5 của Qwen3-Embedding-0.6B tinh chỉnh: không dịch 0,5258, Llama-3.2-3B dịch 0,5263, TranslateGemma-4B dịch 0,5559; không tinh chỉnh: 0,4541/0,4257/0,4543. Không có CI. Họ loại đầu ra rỗng, nhiều dòng, từ chối hoặc có câu dẫn, và thử lại tối đa hai lần. [CEUR Vol-4283 paper 66](https://ceur-ws.org/Vol-4283/paper66.pdf)
- Infraglyph, CheckThat! 2026 (dev, MRR@5, cả pipeline BM25 + dense + cross-encoder): MarianMT so với NLLB-600M cho tiếng Đức 0,4032 và 0,3744, tiếng Pháp 0,5449 và 0,5455. Mô hình đa ngữ lớn hơn không tự động tốt hơn. [CEUR Vol-4283 paper 76](https://ceur-ws.org/Vol-4283/paper76.pdf)
- Alexandria (hội thoại phương ngữ → Anh, spBLEU, Figure 5; đã kiểm ảnh; cột cuối là trung bình do tôi tính). [arXiv 2601.13099](https://arxiv.org/abs/2601.13099)

| Mô hình | Syria | Lebanon | Jordan | Palestine | TB 4 |
|---|---:|---:|---:|---:|---:|
| gemini-2.5-pro | 57,3 | 50,8 | 48,7 | 46,7 | 50,9 |
| command-a-reasoning | 53,7 | 47,9 | 43,6 | 45,1 | 47,6 |
| gemma-3-27b | 52,7 | 47,0 | 45,3 | 44,6 | 47,4 |
| aya-expanse-32b | 52,4 | 47,4 | 43,7 | 44,1 | 46,9 |
| **gemma-3-12b** | 50,5 | 45,3 | 43,1 | 42,5 | 45,4 |
| Fanar-1-9B | 49,8 | 45,5 | 41,8 | 42,1 | 44,8 |
| command-a-translate | 50,8 | 44,0 | 42,0 | 42,4 | 44,8 |
| gpt-oss-120b | 49,6 | 43,4 | 40,9 | 41,2 | 43,8 |
| aya-expanse-8b | 46,9 | 41,6 | 39,3 | 39,1 | 41,7 |
| command-r7b-arabic | 46,0 | 39,5 | 37,1 | 38,0 | 40,2 |
| gemma-3-4b | 43,9 | 38,6 | 38,4 | 36,6 | 39,4 |
| ALLaM-7B-preview | 40,3 | 34,8 | 32,8 | 34,2 | 35,5 |
| Qwen3-8B | 39,5 | 33,7 | 34,0 | 33,4 | 35,2 |

- Bài đó không có NLLB, TranslateGemma hay Hy-MT; tác giả tránh dùng COMET cho phương ngữ; tương quan spBLEU–chrF++ r = 0,9079. [arXiv 2601.13099](https://arxiv.org/abs/2601.13099)
- Jais 2 (Apache 2.0, 8B và 70B; đã kiểm ảnh Table 12, 13, 15). BLEU apc→en theo SADID / MADAR / FLORES bắc / FLORES nam: Jais-2-8B 37,00/40,00/36,68/40,98; command-r7b-arabic 37,15/26,65/36,59/39,39; Yehia-7B 35,51/26,52/35,14/38,62; SILMA-9B 34,69/25,48/32,73/36,93; ALLaM-7B 23,21/13,80/38,25/40,86; aya-expanse-8b 11,43/4,36/34,86/37,65; Qwen3-8B 28,65/13,37/30,63/34,51; gemma-3-12b 3,40/1,90/31,14/33,64; Gemini-2.5-pro 44,37/46,31/44,75/48,70; GPT-5 40,16/39,73/40,27/43,40. Dữ liệu instruction của Jais 2 có MADAR, SADID và UFAL North Levantine, nên điểm SADID/MADAR có thể được lợi. [arXiv 2608.13580](https://arxiv.org/abs/2608.13580)
- Hai nguồn trên mâu thuẫn ở Gemma và Fanar: Alexandria xếp gemma-3-12b và Fanar-1-9B cao, còn bảng Jais 2 cho hai mô hình này 1,9–9,6 BLEU trên SADID/MADAR trong khi FLORES vẫn 31–36. [arXiv 2601.13099](https://arxiv.org/abs/2601.13099), [arXiv 2608.13580](https://arxiv.org/abs/2608.13580)
- ALADAN IWSLT24, apc→en trên transcript người (BLEU/chrF/COMET; đã kiểm ảnh): NLLB-1.3B 21,1/47,5/0,739; NLLB-600M 20,7/47,2/0,745; NLLB-3.3B 21,1/47,4/0,728; MADLAD-10B 18,4/42,4/0,711; Google 29,9/55,7/0,780; Command-R 4-bit 24,3/49,8/0,778; Command-R fine-tuned 4-bit 34,4/58,1/0,805; NLLB fine-tuned 30,6/56,2/0,780. [ACL 2024.iwslt-1.25](https://aclanthology.org/2024.iwslt-1.25/)
- ALADAN IWSLT25, apc→en (đã kiểm ảnh Table 5), BLEU trước → sau fine-tune: NLLB-1.3B 15,4→29,5; Command-R 4-bit 20,1→35,4; EuroLLM-9B 16,0→31,8; aya-expanse-8b 21,8→33,0. [ACL 2025.iwslt-1.24](https://aclanthology.org/2025.iwslt-1.24/)
- TranslateGemma (4B/12B/27B trên nền Gemma 3): danh sách ngôn ngữ ghép với tiếng Anh cả hai chiều trong dữ liệu SFT có North Levantine Arabic (apc), Ai Cập, MSA và Đức. WMT24++ trung bình MetricX↓/COMET22: 12B 3,60/83,5 so với Gemma-3-12B 4,86/81,6 và Gemma-3-27B 4,04/83,1. Mọi kết quả tự động đều dịch *từ* tiếng Anh; không có số Levantine→Anh hay Đức→Anh. Đánh giá người chiều Nhật→Anh kém đi vì lỗi tên riêng. Huấn luyện với đầu vào tới 512 token. [arXiv 2601.09012](https://arxiv.org/abs/2601.09012)
- Jon et al. 2026 (đọc sâu hơn lần 12-11): 16 phương ngữ, 16–17 LLM; chiều Ả Rập→Anh các hệ khác nhau ít hơn chiều ngược; Jais-2-70B-Chat tốt nhất trên mọi tập AR→EN (chỉ có hình, không có số); tác giả cho rằng COMET không phù hợp với phương ngữ. [arXiv 2611.02271](https://arxiv.org/abs/2611.02271)
- AbjadNLP 2026, MADAR-26 phương ngữ→Anh: Qwen-2.5-7B gốc 7,6 BLEU, SFT 17,37; GRPO 3B với reward BLEU 34,88. [ACL 2026.abjadnlp-1.11](https://aclanthology.org/2026.abjadnlp-1.11/)
- AlexandriaX 2026 chỉ có chiều Anh→phương ngữ và phương ngữ→phương ngữ, không có phương ngữ→Anh. [arXiv 2609.22796](https://arxiv.org/abs/2609.22796)
- Không thấy số Levantine→Anh trong báo cáo của Hy-MT2 ([arXiv 2605.22064](https://arxiv.org/abs/2605.22064)), HY-MT1.5 ([arXiv 2512.24092](https://arxiv.org/abs/2512.24092)), Hunyuan-MT ([arXiv 2509.05209](https://arxiv.org/abs/2509.05209)), Seed-X ([arXiv 2507.13618](https://arxiv.org/abs/2507.13618)), Tower+ ([arXiv 2506.17080](https://arxiv.org/abs/2506.17080)), Hy-MT3 ([arXiv 2611.27673](https://arxiv.org/abs/2611.27673)); tiếng Ả Rập chỉ được liệt kê là ngôn ngữ hỗ trợ.

### Inferences

- Index-Translate-9B là phép so sạch nhất với kết quả âm đã có: cùng nền Qwen3.5-9B, cùng cỡ, cùng cách chạy GGUF, chỉ khác phần huấn luyện dịch. Nếu nó vẫn không đạt, kết luận "mô hình mở cỡ 9B chưa thay được Claude ở hệ này" sẽ vững hơn nhiều.
- Chênh khoảng 10 spBLEU giữa gemma-3-12b và Qwen3-8B trên Alexandria, cộng với dữ liệu apc trong TranslateGemma, khiến TranslateGemma-12B là ứng viên thứ hai hợp lý. Mô hình này tuân chỉ dẫn kém (0,2892), nên phải dùng đúng prompt gốc và xử lý hashtag, emoji ngoài mô hình.
- Hy-MT2/3, Seed-X và Aya Expanse xếp sau: hoặc không nêu phương ngữ và hay sai với ngôn ngữ hiếm, hoặc điểm FLORES có dấu hiệu bị thổi lên, hoặc giấy phép phi thương mại.
- Điểm rất thấp của Gemma/Fanar trên SADID/MADAR nhiều khả năng do định dạng đầu ra (trả lời dài dòng), không phải do dịch sai. Dự án đã gặp lỗi cùng loại với Qwen3.5-9B (tự thêm hashtag), nên cần bước làm sạch và kiểm định dạng.

### Gaps

- Không có số Levantine→Anh cho Index-Translate, TranslateGemma, Hy-MT2 và Hy-MT3; chỉ biết ngôn ngữ được liệt kê. Tìm arXiv ngày 2026-12-27 không thấy đánh giá độc lập.
- Nội dung model card của TranslateGemma, Jais 2, Aya Expanse và Command R7B Arabic bị khóa sau bước xin quyền; giấy phép và số tham số lấy từ siêu dữ liệu công khai, chưa đọc toàn văn điều khoản.
- Tốc độ dịch trên T4 của từng mô hình: không có nguồn.

## 5. Dịch truy vấn hay dịch tài liệu cho BM25 và dense trên văn bản khoa học, kỹ thuật

### Takeaway

Bằng chứng mâu thuẫn: dịch tài liệu thắng với sparse trên abstract tiếng Pháp và trên NeuCLIR 2024 Technical Documents, nhưng dịch truy vấn thắng trên CLEF eHealth (7/7 ngôn ngữ) và NeuCLIRTech. Với chỉ mục tiếng Anh như dự án, dịch truy vấn là lựa chọn mặc định hợp lý.

### Cited Findings

- CLIRudit: với BM25 và SPLADE++, dịch tài liệu hơn dịch truy vấn (0,549 so với 0,390 và 0,572 so với 0,426 MAP, cùng GPT-4o-mini); nhưng với sparse đa ngữ thì ngang nhau hoặc ngược lại (mGTE-sparse 0,428 so với 0,434; BGE-M3-sparse 0,460 so với 0,458). Truy vấn chỉ là 3 từ khoá, thiếu ngữ cảnh ("Goose Bay"→"Baie aux Oies"). [arXiv 2504.16264](https://arxiv.org/abs/2504.16264)
- Saleh & Pecina 2020 (CLEF eHealth 2013–2015, 166 truy vấn, khoảng 1 triệu trang y tế tiếng Anh, 7 ngôn ngữ; P@10): dịch truy vấn NMT / SMT / dịch tài liệu NMT / SMT cho tiếng Đức 50,3/44,2/36,6/40,4; Pháp 51,5/48,0/46,0/42,1; Séc 57,2/47,2/42,1/39,0; đơn ngữ 53,0. Dịch truy vấn hơn dịch tài liệu ở cả 7 ngôn ngữ; checkpoint BLEU tốt nhất không trùng checkpoint P@10 tốt nhất. [ACL 2020.acl-main.613](https://aclanthology.org/2020.acl-main.613/)
- TREC NeuCLIR 2024, Technical Documents (71 chủ đề tiếng Anh → abstract học thuật tiếng Trung, nDCG@20): BM25 title+desc với truy vấn người dịch 0,309, dịch tài liệu 0,266, dịch truy vấn Google 0,257; chỉ title 0,277/0,275/0,230; PSQ 0,272–0,280; R@100 0,418/0,397/0,380. Không có kiểm định. [arXiv 2509.14355](https://arxiv.org/abs/2509.14355)
- NeuCLIRTech (110 truy vấn Anh → abstract kỹ thuật tiếng Trung, nDCG@20; đã kiểm ảnh Table 1): BM25 dịch truy vấn 0,274, dịch tài liệu 0,237, đơn ngữ 0,290. Kết quả ngược chiều với bản chỉ có năm 2024 ở trên. Không có kiểm định cho cặp này. [arXiv 2602.05334](https://arxiv.org/abs/2602.05334)
- lit-acquisition (12/2026, 43 biến thể di truyền): dịch truy vấn Anh sang ngôn ngữ khác bằng LLM trung tính với recall tổng, nhưng định tuyến theo ngôn ngữ tìm được 34/38 bài tiếng Đức và Pháp mà nguồn chỉ tiếng Anh gần như bỏ sót. Chiều dịch ngược với dự án. [arXiv 2612.36477](https://arxiv.org/abs/2612.36477)
- ChemCLIR-Bench (bằng sáng chế hoá học): R@10 tốt nhất của embedding giảm từ 0,72 đơn ngữ xuống 0,53 đa ngữ; không so sánh với MT. [arXiv 2609.23231](https://arxiv.org/abs/2609.23231)

### Inferences

- Dịch tài liệu của dự án (`docmt`) giúp BGE đứng riêng nhưng không giúp ensemble; tài liệu không cho lý do mạnh để thử lại.

### Gaps

- Không bài nào giải thích được vì sao chiều thắng thua giữa dịch truy vấn và dịch tài liệu đổi theo bộ dữ liệu; hệ MT, độ dài truy vấn và chiều ngôn ngữ đều khác nhau.

## 6. Phía BM25: trọng số trường, analyzer, giữ thuật ngữ gốc, rút gọn truy vấn dạng tweet

### Takeaway

Trên tweet, làm sạch truy vấn (tách hashtag, đổi emoji thành chữ) là cải thiện phía BM25 duy nhất tôi thấy có ý nghĩa thống kê; trọng số trường, stemmer và stoplist cho khác biệt nhỏ hoặc không ý nghĩa. Rút claim thành vài từ khoá bằng LLM và PRF đều làm hại rõ.

### Cited Findings

- **Làm sạch truy vấn.** SEUPD Cobalt, CheckThat! 2026, test tweet → bài khoa học, MRR@5 Anh/Đức/Pháp (6.076/876/1.220 truy vấn): BM25 một trường 0,437/0,083/0,071; thêm trọng số trường (title 2,0, abstract 1,8, tác giả 1,5, nơi đăng 1,0) 0,450/0,085/0,075; thêm làm sạch (tách hashtag PascalCase, emoji→chữ, bỏ URL và mention) 0,487/0,091/0,076; thêm từ đồng nghĩa 0,489/0,089/0,076; thêm MarianMT 0,489/0,358/0,471. Tukey HSD trên truy vấn gộp: bước làm sạch có ý nghĩa (0,354→0,383), trọng số trường và từ đồng nghĩa thì không. [CEUR Vol-4283 paper 58](https://ceur-ws.org/Vol-4283/paper58.pdf)
- Cùng bài: thêm PRF (5 tài liệu, 10 từ) kéo xuống 0,308/0,203/0,269. Tác giả nhận thấy bài đăng Đức và Pháp trích nguyên văn title tiếng Anh bị hại khi dịch, và khuyên giữ văn bản gốc cạnh bản dịch, nhưng chưa thử. [CEUR Vol-4283 paper 58](https://ceur-ws.org/Vol-4283/paper58.pdf)
- **Analyzer.** SAGASU, cùng tác vụ, BM25 test tiếng Anh MRR@5: không stem 0,4769, stoplist 0,4809, Krovetz/Porter/Snowball/EnglishMinimal 0,4845/0,4820/0,4829/0,4831; ANOVA và Tukey không thấy khác biệt có ý nghĩa giữa các stemmer. Trọng số trường 0,4880. Tiếng Đức (Opus MT): không stem 0,2947, có stem 0,324–0,326. [CEUR Vol-4283 paper 60](https://ceur-ws.org/Vol-4283/paper60.pdf)
- **Rút gọn truy vấn bằng LLM.** Cùng bài: Llama-3.2-1B rút còn 5–8 từ khoá cho 0,3197, kém có ý nghĩa so với mọi lượt khác. [CEUR Vol-4283 paper 60](https://ceur-ws.org/Vol-4283/paper60.pdf)
- **Rút gọn có học thì giúp.** Học chuỗi sửa claim FEVER bằng Decision Transformer: mAP@50 của BM25 26,83→33,14; sửa ngẫu nhiên còn 21,44; bộ phân loại chọn một thao tác 31,95. Mức đổi trung bình theo thao tác: bỏ từ +1,83, thay đồng nghĩa +0,88, thêm đồng nghĩa −0,34, đổi thì động từ −0,98. Mức "42%" trong abstract là recall của kNN (25,93→36,95), không phải BM25. [arXiv 2210.07467](https://arxiv.org/abs/2210.07467)
- FELLA (dev): bỏ mention và hashtag cùng lúc với thêm trường nội dung nâng tiếng Anh 0,4685→0,5145, nên không tách được tác dụng; BM25 tiếng Đức với analyzer bản ngữ 0,1733, dịch bằng LibreTranslate 0,3556. [CEUR Vol-4283 paper 61](https://ceur-ws.org/Vol-4283/paper61.pdf)
- **Title và abstract.** BEIR, nDCG@10 BM25 hai trường trọng số bằng nhau / một trường gộp (đã kiểm ảnh Table 3): TREC-COVID 0,656/0,595, SCIDOCS 0,158/0,149, Climate-FEVER 0,213/0,165, SciFact 0,665/0,679, BioASQ 0,465/0,523, trung bình 0,429/0,424. Tác giả nói khác biệt nhỏ, khó kết luận. [arXiv 2306.07471](https://arxiv.org/abs/2306.07471)
- **Giữ thuật ngữ gốc.** MILCO nêu thực thể hiếm thường bị mất khi chiếu sang tiếng Anh; số ở mục 2. [arXiv 2510.00671](https://arxiv.org/abs/2510.00671)
- Dolamic & Savoy 2010: lỗi tên riêng và từ ghép tiếng Đức để nguyên là hai nguồn lỗi chính khi dịch truy vấn Đức→Anh cho truy hồi từ vựng. [Libra UniNE](https://libra.unine.ch/bitstreams/48f6d11f-31f3-4c24-aa95-26287a022374/download)

### Inferences

- **Hai ý tưởng BM25 trong bản nháp gần như hết chỗ để cải thiện.** Tôi đếm trên 780 claim train mỗi ngôn ngữ (chỉ đọc, không tính T1): hashtag có ở 284 claim AR và 288 claim DE. Bản dịch thứ hai đã viết hashtag bằng dấu gạch dưới (260 và 257 claim có dấu này), và tokenizer `[a-z0-9]+` tự tách ở đó; chỉ 7 claim DE còn dạng CamelCase. Chữ Latin có trong 24 claim AR, và cả 24 đều được giữ đủ trong bản dịch thứ hai.
- Trọng số title, k1, b chưa từng được chỉnh trong dự án, nhưng tài liệu cho thấy tác dụng nhỏ, và L7/L17 cho thấy tăng recall không kéo theo T1. Không đáng một lượt Kaggle.
- Không rút claim thành từ khoá bằng LLM, và không thêm PRF; dự án vốn đã có PRF ở một nhánh, `src_*` sẽ đo cả nhóm từ vựng.

### Gaps

- Không tìm thấy nghiên cứu nào chỉnh trọng số BM25F giữa title và abstract trên kho abstract khoa học với tập dev tách riêng.
- Phép đếm ở trên không cho biết bản NLLB (bản dịch thứ nhất) mất bao nhiêu thuật ngữ.

## 7. Nhiễm bẩn: LLM dịch có thể đã nhớ văn bản nguồn của benchmark

### Takeaway

Nhiễm bẩn làm tăng điểm dịch nhiều nhất khi mô hình từng thấy *cả cặp* nguồn–đích; chỉ thấy một phía thì tác dụng nhỏ và không nhất quán ở cỡ 1B–8B. Cách kiểm tra được dùng là sửa thực thể trong câu nguồn và so với một mô hình đối chứng sạch.

### Cited Findings

- **Cách kiểm bằng cách sửa nguồn.** Tan et al. (EACL 2026) so Bloomz (có học FLORES) với Llama-3.1-8B (đối chứng). Diễn đạt lại câu nguồn vẫn gọi được bản đích đã nhớ (trên 60 BLEU ngay cả khi bản dịch vòng chỉ còn 20–50 BLEU). Thay một thực thể làm Bloomz giảm 5–10 BLEU, thay tất cả giảm 10–20; nhưng Llama sạch cũng giảm khoảng 5 và 10, nên **thiếu đối chứng thì không kết luận được**. [arXiv 2601.20858](https://arxiv.org/abs/2601.20858)
- **Một phía hay cả cặp.** Kocyigit et al. cố ý làm bẩn dữ liệu tiền huấn luyện (1B và 8B, 42 điều kiện, WMT23): có cả cặp thì BLEU tăng tới 30 điểm (8B) và khoảng 9 (1B); chỉ có nguồn hoặc chỉ có đích thì thay đổi nhỏ, không nhất quán. Mô hình lớn nhạy hơn. [arXiv 2501.18771](https://arxiv.org/abs/2501.18771)
- **Nhiễm bẩn xuyên ngôn ngữ khó phát hiện.** Học trên bản dịch của benchmark làm tăng điểm tiếng Anh mà cách so trùng văn bản không thấy (đọc abstract và một phần). [arXiv 2406.13236](https://arxiv.org/abs/2406.13236)
- Tinh chỉnh trên bản dịch tiếng Ả Rập nâng MMLU tiếng Anh ở cả bốn mô hình (ví dụ Mistral 0,577→0,690, LLaMA 0,332→0,431), trong khi các phép dò bằng tiếng Anh thấy rất ít. [arXiv 2601.14994](https://arxiv.org/abs/2601.14994)
- Jon et al. 2026 công khai rằng tập MADAR có thể nằm trong dữ liệu huấn luyện của các LLM được đánh giá. [arXiv 2611.02271](https://arxiv.org/abs/2611.02271)
- ALADAN IWSLT25 nêu giả thuyết điểm cao nhất của NLLB trên MADAR là do tập test có trong dữ liệu huấn luyện NLLB hoặc do lệch miền. [ACL 2025.iwslt-1.24](https://aclanthology.org/2025.iwslt-1.24/)

### Inferences

- Rủi ro của dự án thuộc loại "chỉ thấy phía đích": Claude có thể từng thấy claim tiếng Anh gốc, còn bản AR/DE mới được tạo cho cuộc thi. Kocyigit gợi ý loại này thổi điểm ít, nhưng chỉ ở 1B–8B; **không suy ra được cho mô hình lớn**, và chính bài đó thấy mô hình lớn nhạy hơn.
- Câu công khai đề nghị cho paper: "Bản dịch thứ hai do một LLM đóng tạo ra từ câu AR/DE; chúng tôi không loại trừ được việc mô hình từng thấy claim tiếng Anh gốc. Chúng tôi công bố toàn bộ tệp bản dịch và báo cáo cấu hình chỉ dùng mô hình mở."
- Mô hình mở cũng có thể bị nhiễm (Index-Translate học trên bản dịch do mô hình lớn sinh lại), nên thay Claude bằng mô hình mở giải quyết tính tái lập, không giải quyết nhiễm bẩn.

### Gaps

- Không tìm thấy bài nào đo nhiễm bẩn của LLM dịch lên chỉ số *truy hồi*.
- Không có số về nhiễm bẩn một phía cho mô hình trên 8B.

## 8. Thí nghiệm đề xuất cho dự án

### Takeaway

Đáng chạy nhất trước 04-01 là một lượt đo bản dịch mở tốt hơn (Index-Translate-9B, rồi TranslateGemma-12B) chỉ với 4 cột MiniLM trên `E4`. Hai việc rẻ kèm theo là đường liều–đáp ứng và phép dò nhiễm bẩn. Ba ý tưởng còn lại có xác suất thấp, chỉ nên làm bằng CPU hoặc bỏ.

### Cited Findings

- Cơ sở của từng đề xuất nằm ở các mục 1–7; số nội bộ lấy từ `PROGRESS.md` và `docs/paper/evidence.md` ngày 2026-12-27.

### Inferences

Không đề xuất nào trùng `ab_*` (nb 13), `full_seed` (nb 14) hay `src_*` (nb 15). Mọi chi phí là ước lượng của tôi, neo vào lượt đã chạy (nb 12: 2,4 giờ; nb 11: 4,5 giờ T4 x2). Mức khác biệt dự án phát hiện được khoảng 0,008–0,011 T1 TB.

**A. `open_mt`: thay bản dịch Claude bằng bản dịch mở (ưu tiên 1)**

- *Thay đổi:* dịch 956 claim mỗi ngôn ngữ bằng Index-Translate-9B Q4_K_M và TranslateGemma-12B Q4_K_M, giải mã tham lam, prompt gốc của từng mô hình. Chấm MiniLM gốc trên pool `E4`, thêm đúng 4 cột vào `br_s10`, tức cùng thiết kế với `ml_only`.
- *Dùng lại:* `scripts/rerank_trial/mt_open.py` (đổi mô hình và prompt), mã notebook 12, cache `E4`. Bước lọc đầu ra (rỗng, nhiều dòng, câu dẫn, hashtag tự thêm, lệch tập số) chốt trước khi xem T1.
- *Kỳ vọng:* tăng so với `br_s10`, nhưng nhỏ hơn mức +0,0108 của Claude. Lý do: hai mô hình hơn Qwen3.5-9B 11–15 điểm trên WMT26, nhưng chưa có số Levantine→Anh.
- *Phép so:* chính là bản mở − `br_s10`, CI 97,5% (chia 2). Bản mở − `ml_only` chỉ mô tả, vì cỡ mẫu không đủ để kết luận "tương đương".
- *Bác bỏ khi:* cả hai CI chứa 0. Khi đó viết "ba mô hình mở cỡ 9–12B chưa cho thấy mức tăng".
- *Chi phí:* dịch khoảng 1–2 giờ, phần còn lại như notebook 12; tổng khoảng 4–6 giờ T4 x2.
- *Phục vụ:* L26, L29, mục 7 của "Phải công khai", V4.

**B. `mt_dose`: đường liều–đáp ứng theo loại scorer (ưu tiên 2)**

- *Thay đổi:* không đổi hệ. Tính T1 đứng riêng của BM25, e5, MiniLM, BGE trên cùng pool A với từng bản dịch: Qwen3-0.6B (chỉ AR), NLLB-1.3B, Qwen3.5-9B, bản mở của A, Claude.
- *Dùng lại:* phần lớn điểm đã có cho NLLB và Claude; chỉ chấm bù.
- *Kỳ vọng:* cả bốn tăng theo chất lượng dịch, e5 ít nhất. Theo mục 1, **không** kỳ vọng MiniLM nhạy hơn BM25 về tương đối.
- *Phép so:* (Claude − NLLB của MiniLM) − (Claude − NLLB của BM25), CI 95% ghép cặp theo claim.
- *Bác bỏ khi:* thứ tự giữa các scorer đổi giữa AR và DE, hoặc CI của hiệu chứa 0. Khi đó giữ L29 ở mức "của hệ này".
- *Chi phí:* 1–2 giờ một GPU, chạy được tại máy.
- *Phục vụ:* L9, L26, L29; lấp khoảng trống ở mục 1.

**C. `mt_probe`: dò nhiễm bẩn không cần claim tiếng Anh gốc (ưu tiên 2)**

- *Thay đổi:* chọn khoảng 60 claim có số (nguồn có 120 claim AR và 223 claim DE), đổi số hoặc thực thể trong câu nguồn, dịch lại bằng Claude và bằng NLLB làm đối chứng.
- *Đo:* tỷ lệ bản dịch trả về giá trị *cũ* thay vì giá trị mới.
- *Kỳ vọng:* gần 0 ở cả hai. *Bác bỏ khi:* Claude trả về giá trị cũ nhiều hơn NLLB rõ rệt.
- *Giới hạn:* kết quả gần 0 chỉ loại trừ việc chép nguyên văn, không loại trừ ảnh hưởng tới cách chọn từ.
- *Chi phí:* không cần GPU đáng kể; cần người đọc tiếng Ả Rập và Đức soát câu đã sửa, có thể ghép với V14.
- *Phục vụ:* mục 7 của "Phải công khai", L26.

**D. `ml_avg`: trung bình điểm MiniLM hai bản dịch thay cho cột riêng (ưu tiên 3)**

- *Thay đổi:* thay cột MiniLM của hai bản dịch bằng trung bình và lớn nhất. *Dùng lại:* bảng feature phiên D; chỉ CPU.
- *Kỳ vọng:* không hơn cột riêng (RRF âm ở Penha, `add3` −0,0010). *Bác bỏ khi:* CI 95% của trung bình − cột riêng nằm trên 0.
- *Phục vụ:* một câu cho L29 về cách gộp; không đổi cấu hình.

**E. `mlft_mix`: tinh chỉnh MiniLM với cả hai bản dịch của mỗi claim (ưu tiên 3)**

- *Thay đổi:* mỗi claim xuất hiện hai lần khi học, một lần mỗi bản dịch; chấm trên bản Claude như `mlft`, cùng số bước.
- *Kỳ vọng thấp:* `ftview` không thấy khác biệt trong ensemble (+0,0021, CI chứa 0), `mlft2` cũng âm; tài liệu không có tiền lệ.
- *Bác bỏ khi:* Δ so với `mlft` có CI 95% chứa 0. *Chi phí:* khoảng 4–5 giờ T4 x2. *Phục vụ:* L30, L33.

**Không nên chạy**

- Chỉnh BM25 (tách hashtag, giữ chữ Latin, trọng số title, k1, b): gần hết chỗ cải thiện, xem mục 6.
- QE hoặc độ bất đồng giữa hai bản dịch làm cổng hay đặc trưng: tài liệu cho tín hiệu yếu hoặc âm ở cấp câu, và QPP của dự án đã trung tính.
- NLLB-3.3B, MADLAD-10B: không hơn NLLB-1.3B trên Levantine. Tower-Plus: không hỗ trợ tiếng Ả Rập.

### Gaps

- Chưa tìm thấy bài nào đo việc thêm bản dịch thứ hai vào một ranker học gộp nhiều scorer, nên mức kỳ vọng ở A, D, E chủ yếu dựa vào số nội bộ.
- Chưa đo tốc độ dịch thật trên T4; ước lượng 1–2 giờ của A cần kiểm bằng khoảng 50 claim trước.

### Mức đọc từng nguồn

| Mức | Nguồn |
|---|---|
| Phần lớn hoặc toàn bộ thân bài | 2608.09766, 2504.16264, 2601.20858 |
| Một phần, đã kiểm ảnh bảng dùng số | 2303.16145, 2111.13057, 2201.08471, 2004.13937, 2306.07471, 2601.13099, 2608.13580, 2609.40181, 2611.27673, 2602.05334, 2024.iwslt-1.25, 2025.iwslt-1.24, E12-1012, Savoy 2004 |
| Một phần, bảng chỉ đọc qua trích văn bản | 2312.16159, 2302.00119, 2303.11171, 2202.07094, 2210.07467, 2510.00671, P06-1075, Dolamic & Savoy 2010, 2412.08329, 2610.34362, 2404.18797, 2606.13537, 2612.08384, 2212.10297, 2604.22520, 2026.wmt-main.49, 2025.mrl-main.12, 2611.02271, 2026.abjadnlp-1.11, 2609.22796, 2020.acl-main.613, 2509.14355, 2609.23231, 2501.18771, 2601.14994, 2601.09012, 2612.36477, CEUR Vol-4283 paper 58, 60, 61, 62, 66, 76 |
| Abstract và một phần | 2608.03577, 2406.13236, 2209.07351 |
| Chỉ tìm từ khoá Ả Rập/Levantine và tra bảng | 2605.22064, 2512.24092, 2509.05209, 2507.13618, 2506.17080 |
| Chỉ abstract | DOI 10.1145/1835449.1835558 |
| Chỉ snippet, không dùng số | Saleh & Pecina 2016 |
| Model card hoặc siêu dữ liệu chính thức | Các mô hình trong bảng giấy phép ở mục 4 |
