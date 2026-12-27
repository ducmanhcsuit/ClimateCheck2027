# Chất lượng dịch máy × BM25, dense retrieval, cross-encoder trong truy hồi đa ngữ, và cách dùng nhiều bản dịch của cùng một truy vấn

Ghi ngày 2026-12-27. Quy ước: mọi con số ở mục "Cited Findings" lấy từ nguồn được gắn link; suy luận về dự án chỉ nằm ở "Inferences". Mức đọc của từng nguồn (toàn văn / một phần / chỉ abstract / chỉ snippet) ở bảng cuối mục 8. "Đã kiểm ảnh" nghĩa là bảng số được đọc trên ảnh trang PDF, không chỉ qua pdftotext. Các bài đã có trong `docs/research/*` trước đây không nhắc lại, trừ khi đọc sâu hơn.

## 1. Chất lượng dịch máy lan truyền thế nào tới BM25, learned sparse, bi-encoder và cross-encoder?

### Takeaway

Truy hồi từ vựng nhạy nhất với lỗi chọn từ và tên riêng; dense đa ngữ nhạy ít hơn nhiều và đôi khi còn kém đi khi dịch truy vấn. Bằng chứng tách riêng cross-encoder khỏi tầng đầu rất hiếm: hai bài đo trên pool cố định cho thấy điểm rerank đổi 0,05–0,09 nDCG@20 chỉ vì bản dịch truy vấn, cùng hướng với L29, nhưng không bài nào đo "thêm bản dịch thứ hai" như dự án làm.

### Cited Findings

**Tách riêng cross-encoder / reranker trên pool cố định**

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
- Zhu & Wang 2006 (EN→ZH, chủ đề TREC, làm hỏng hệ dịch có kiểm soát): tương quan NIST–MAP 0,95–0,97. Với truy vấn title, hỏng luật cú pháp làm NIST −19,57% nhưng MAP chỉ −10,11%; hỏng từ điển làm NIST −18,33% và MAP −39,41%. Với truy vấn description, tương ứng −3,58%→−4,10% và −10,77%→−14,11%. Lỗi chọn từ hại truy hồi hơn lỗi cú pháp nhiều lần. [ACL P06-1075](https://aclanthology.org/P06-1075/)
- Dolamic & Savoy 2010 (284 truy vấn title, báo chí tiếng Anh CLEF): từ tiếng Đức, MAP giảm trung bình 9,3% với Google và 26,7% với Yahoo so với đơn ngữ; từ tiếng Trung 18,2% và 45,1%; khác biệt Google–Yahoo luôn có ý nghĩa. Mức giảm gần như nhau giữa các mô hình IR (DFR, Okapi, LM). Lỗi điển hình: tên riêng bị dịch nghĩa ("Schneider"→"cutter"), từ đa nghĩa, từ ghép tiếng Đức để nguyên. [Libra UniNE](https://libra.unine.ch/bitstreams/48f6d11f-31f3-4c24-aa95-26287a022374/download)
- BEIR-NL (dịch EN→NL→EN cả truy vấn lẫn tài liệu, 5 bộ BEIR, nDCG@10): BM25 38,5→36,6, gte-multilingual-base 46,3→43,7. Trên SciFact: BM25 69,1→68,2, dense 73,4→71,7. Ở đây dense mất nhiều hơn BM25; không có kiểm định. [arXiv 2412.08329](https://arxiv.org/abs/2412.08329)
- Tetun CLIR (2026): BLEU cao hơn không luôn cho truy hồi tốt hơn (Google có BLEU tốt nhất chiều Bồ→Tetun nhưng Claude 3.7 truy hồi tốt hơn; GPT-4.5 có BLEU tốt nhất chiều Anh nhưng thua Google khi truy hồi); thấp hơn đơn ngữ tới 26,95 điểm. Chỉ dùng phát biểu của tác giả vì Table 2 bị lệch hàng khi trích văn bản. [arXiv 2610.34362](https://arxiv.org/abs/2610.34362)

### Inferences

- L29 (bản dịch thứ hai giúp MiniLM nhiều nhất, BM25 thứ nhì, dense ít nhất) khớp một nửa với tài liệu: phần "dense ít nhạy" được CLIRudit ủng hộ khá rõ khi dịch truy vấn; phần "cross-encoder nhạy nhất" chỉ có NeuralMind tiếng Trung và Adeyemi ủng hộ gián tiếp.
- Khác biệt giữa thí nghiệm của dự án và tài liệu: tài liệu đo *thay* bản dịch, dự án đo *thêm* bản dịch vào một hệ đã có BGE đọc claim gốc. Vì vậy có thể viết trong paper rằng "chưa thấy công trình nào đo riêng phần đóng góp này", kèm giới hạn là chỉ tìm qua arXiv API và WebSearch.
- Việc BLEU không dự đoán lợi ích rerank (Adeyemi, Tetun) là lý do để chọn bản dịch mở bằng chỉ số truy hồi trên dev, không bằng bảng xếp hạng MT.

### Gaps

- Chưa tìm thấy bài nào đo cả BM25, dense và cross-encoder trên cùng dữ liệu với nhiều mức chất lượng dịch truy vấn.
- Nhãn "-mt" trong Table 3 của NeuralMind không được giải thích.

## 2. Dùng nhiều bản dịch cùng lúc: PSQ, n-best, nhiều hệ dịch, MBR, trung bình điểm, rank fusion, tăng cường lúc huấn luyện

### Takeaway

Với truy hồi từ vựng, gộp nhiều bản dịch giúp ổn định từ năm 2004 đến nay và khoảng trống theo từng truy vấn (oracle) gần bằng bản dịch của người. Với dense và reranker, bằng chứng yếu hoặc trung tính, và chưa thấy bài nào gộp nhiều hệ MT trước một cross-encoder.

### Cited Findings

- Savoy 2004 (CLEF 2002, khoảng 50 truy vấn mỗi ngôn ngữ, AP của Okapi; đã kiểm ảnh Table 7 và 9). Thứ tự Pháp/Ý/Tây Ban Nha/Đức: người dịch 48,41/41,05/51,71/39,83; công cụ dịch đơn tốt nhất 43,24/32,71/43,28/28,71; oracle chọn công cụ theo từng truy vấn 51,29/40,47/51,11/39,33. Công cụ tốt nhất chỉ thắng ở 11–14 trên 50 truy vấn. [Libra UniNE](https://libra.unine.ch/server/api/core/bitstreams/08bd7c1d-68f4-4b02-b3bc-cf6a1674a5ad/content)
- Cùng bài: nối 2 bản dịch tăng 7,8%/18,2%/11,0%/13,4% so với Babylon1 (có ý nghĩa); nối 3–4 bản đạt 48,56/35,82/45,63/33,34, tức hơn công cụ đơn tốt nhất khoảng 5,3/3,1/2,4/4,6 điểm AP (phép trừ của tôi, tác giả không kiểm định cặp này). [Libra UniNE](https://libra.unine.ch/server/api/core/bitstreams/08bd7c1d-68f4-4b02-b3bc-cf6a1674a5ad/content)
- PSQ-HMM (456 chủ đề, 8 bộ): R@100 dịch truy vấn BM25 (Google) 0,477, dịch tài liệu BM25 (Sockeye) 0,546, PSQ-HMM 0,585; MAP 0,267/0,302/0,332. PSQ hơn cả hai có ý nghĩa khi lấy trung bình (paired t-test, p<0,05). CLEF tiếng Đức: R@100 0,438/0,629/0,677. Ngoại lệ: NeuCLIR tiếng Trung MAP 0,242/0,264/0,238. Tác giả cho rằng giữ nhiều phương án dịch bù được cho hệ dịch thống kê yếu. [arXiv 2404.18797](https://arxiv.org/abs/2404.18797)
- Nikoulina et al. 2012 (CLEF AdHoc-TEL 2009, 50 truy vấn, Moses; đã kiểm ảnh): MAP 1-best → nối 5-best: Fr-En 0,1828→0,2186; De-En 0,0941→0,0942; En-Fr 0,1504→0,1543; En-De 0,1009→0,1157. Xếp lại 1000-best theo mục tiêu MAP thêm 1–2,5 điểm MAP. Tối ưu theo thể loại truy vấn tăng MAP trong khi BLEU giảm ở 3 cặp. [ACL E12-1012](https://aclanthology.org/E12-1012/)
- Adeyemi et al.: RRF trên 3 mẫu dịch của chính LLM cho kết quả ngang hoặc hơn Google Translate ở 3/4 ngôn ngữ dù BLEU chỉ bằng nửa (số ở mục 1). [arXiv 2312.16159](https://arxiv.org/abs/2312.16159)
- Nội suy embedding của truy vấn ở hai ngôn ngữ (BGE-M3, mMARCO, 105 cấu hình): giúp 88/105 cấu hình, trung bình +0,70 điểm nDCG@10; nhưng khi chỉ mục là tiếng Anh thì trung bình −0,04. Với chỉ mục tiếng Anh: E5 EN–AR −0,042, EN–DE +0,076; Jina +0,010 và +0,103. Tác giả khuyên chỉ dùng truy vấn tiếng Anh khi chỉ mục tiếng Anh. Lưu ý: truy vấn tiếng Anh ở đây là bản gốc, không phải MT. [arXiv 2606.13537](https://arxiv.org/abs/2606.13537)
- MBR trong MT (không đo truy hồi), IWSLT24 Levantine→Anh, Command-R fine-tuned: 34,4→34,5 BLEU và 0,805→0,812 COMET trên transcript người; trên đầu vào ASR 30,0→31,1 BLEU. [ACL 2024.iwslt-1.25](https://aclanthology.org/2024.iwslt-1.25/)
- Huấn luyện cross-encoder trên dữ liệu bản ngữ so với dữ liệu MT cùng công thức (Nostrano): NanoBEIR −0,002, luật EU +0,029, JuriFindIT −0,016, MLDR +0,032; phần lớn lợi thế đến từ negative được tuyển chọn và điểm teacher. Mỗi cấu hình một lần chạy; không thử trộn hai nguồn. [arXiv 2612.08384](https://arxiv.org/abs/2612.08384)

### Inferences

- Kết quả nội bộ khớp với xu hướng này: bản dịch thứ hai giúp BM25 rõ, dense gần như không; bản dịch thứ ba gần giống bản thứ hai không thêm gì (`add3` −0,0010).
- Oracle của Savoy cho thấy khoảng trống nằm ở việc *chọn theo truy vấn*, nhưng bộ chọn thực tế khó học (mục 3), nên cột riêng cho từng bản dịch trong LTR là cách rẻ hơn bộ định tuyến.

### Gaps

- Không tìm thấy bài 2024–2026 nào gộp nhiều hệ MT trước một reranker neural, hoặc huấn luyện reranker với nhiều bản dịch cho cùng truy vấn. Đây là kết luận từ tìm kiếm, không phải chứng minh.
- Saleh & Pecina 2016 (n-best reranking cho CLIR y tế, DOI 10.1007/978-3-319-44564-9_5) chỉ thấy qua snippet, không lấy được số.

## 3. Ước lượng chất lượng dịch lúc truy vấn (QE) và dùng để định tuyến, gán trọng số hoặc làm đặc trưng LTR

### Takeaway

Không tìm thấy nghiên cứu nào chứng minh CometKiwi hay MetricX-QE dự đoán được hiệu quả truy hồi. Bằng chứng từ tác vụ hạ nguồn khác và từ định tuyến MT đều cho thấy QE cấp câu quá yếu để làm cổng.

### Cited Findings

- Moghe et al. (9 metric MT, 3 tác vụ hạ nguồn: semantic parsing, QA có tiếng Ả Rập và Đức, theo dõi trạng thái hội thoại): tương quan MCC cấp câu giữa metric và thành công hạ nguồn đều ở mức không đáng kể (<0,3), ngưỡng tốt nhất không ổn định giữa ngôn ngữ và tác vụ; biến thể back-translation (round-trip) không tốt hơn. Truy hồi không được thử. [arXiv 2212.10297](https://arxiv.org/abs/2212.10297)
- RouteLMT (định tuyến câu từ mô hình nhỏ sang lớn): ngay cả oracle chất lượng của mô hình nhỏ chỉ tương quan 0,67 với mức lợi thật; Spearman với mức lợi: độ dài 0,24, độ hiếm từ 0,14, entropy 0,09, sentinel-src 0,31–0,34, RouteLMT 0,40. Mức lợi trung bình ở ngân sách 30%: ngẫu nhiên 5,83, độ dài 9,35, RouteLMT 12,13, oracle 19,48. Chỉ đo metric MT. [arXiv 2604.22520](https://arxiv.org/abs/2604.22520)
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

Hai ứng viên mở đáng thử nhất là TranslateGemma-12B (có dữ liệu North Levantine và Đức ghép với tiếng Anh) và Jais-2-8B (Apache 2.0, điểm apc→en cao nhất trong nhóm 8B). NLLB-3.3B và MADLAD-10B không hơn NLLB-1.3B trên Levantine, nên bỏ.

### Cited Findings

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
- Không thấy số Levantine→Anh trong báo cáo của HY-MT1.5 ([arXiv 2512.24092](https://arxiv.org/abs/2512.24092)), Hunyuan-MT ([arXiv 2509.05209](https://arxiv.org/abs/2509.05209)), Seed-X ([arXiv 2507.13618](https://arxiv.org/abs/2507.13618)), Tower+ ([arXiv 2506.17080](https://arxiv.org/abs/2506.17080)), Hy-MT3 ([arXiv 2611.27673](https://arxiv.org/abs/2611.27673)); tiếng Ả Rập chỉ được liệt kê là ngôn ngữ hỗ trợ.

### Inferences

- Chênh khoảng 10 spBLEU giữa gemma-3-12b và Qwen3-8B trên Alexandria, cộng với dữ liệu apc trong TranslateGemma, khiến TranslateGemma-12B là ứng viên hợp lý hơn Qwen3.5-9B đã thử (vốn không đạt mức của Claude).
- Điểm rất thấp của Gemma/Fanar trên SADID/MADAR nhiều khả năng do định dạng đầu ra (trả lời dài dòng), không phải do dịch sai. Dự án đã gặp lỗi cùng loại với Qwen3.5-9B (tự thêm hashtag), nên cần bước làm sạch và kiểm định dạng.

### Gaps

- Chưa kiểm model card để xác nhận giấy phép và kích thước của các mô hình ngoài Jais 2.

## 5. Dịch truy vấn hay dịch tài liệu cho BM25 và dense trên văn bản khoa học, kỹ thuật

### Takeaway

Bằng chứng mâu thuẫn: dịch tài liệu thắng với sparse trên abstract tiếng Pháp và trên NeuCLIR 2024 Technical Documents, nhưng dịch truy vấn thắng ở mọi ngôn ngữ trên CLEF eHealth. Với chỉ mục tiếng Anh như dự án, dịch truy vấn là lựa chọn mặc định hợp lý.

### Cited Findings

- CLIRudit: với BM25 và SPLADE++, dịch tài liệu hơn dịch truy vấn (0,549 so với 0,390 và 0,572 so với 0,426 MAP, cùng GPT-4o-mini); nhưng với sparse đa ngữ thì ngang nhau hoặc ngược lại (mGTE-sparse 0,428 so với 0,434; BGE-M3-sparse 0,460 so với 0,458). Truy vấn chỉ là 3 từ khoá, thiếu ngữ cảnh ("Goose Bay"→"Baie aux Oies"). [arXiv 2504.16264](https://arxiv.org/abs/2504.16264)
- Saleh & Pecina 2020 (CLEF eHealth 2013–2015, 166 truy vấn, khoảng 1 triệu trang y tế tiếng Anh, 7 ngôn ngữ; P@10): dịch truy vấn NMT / SMT / dịch tài liệu NMT / SMT cho tiếng Đức 50,3/44,2/36,6/40,4; Pháp 51,5/48,0/46,0/42,1; Séc 57,2/47,2/42,1/39,0; đơn ngữ 53,0. Dịch truy vấn hơn dịch tài liệu ở cả 7 ngôn ngữ; checkpoint BLEU tốt nhất không trùng checkpoint P@10 tốt nhất. [ACL 2020.acl-main.613](https://aclanthology.org/2020.acl-main.613/)
- TREC NeuCLIR 2024, Technical Documents (71 chủ đề tiếng Anh → abstract học thuật tiếng Trung, nDCG@20): BM25 title+desc với truy vấn người dịch 0,309, dịch tài liệu 0,266, dịch truy vấn Google 0,257; chỉ title 0,277/0,275/0,230; PSQ 0,272–0,280; R@100 0,418/0,397/0,380. Không có kiểm định. [arXiv 2509.14355](https://arxiv.org/abs/2509.14355)
- ChemCLIR-Bench (bằng sáng chế hoá học): R@10 tốt nhất của embedding giảm từ 0,72 đơn ngữ xuống 0,53 đa ngữ; không so sánh với MT. [arXiv 2609.23231](https://arxiv.org/abs/2609.23231)

### Inferences

- Dịch tài liệu của dự án (`docmt`) giúp BGE đứng riêng nhưng không giúp ensemble; tài liệu không cho lý do mạnh để thử lại.

### Gaps

- NeuCLIRTech ([arXiv 2602.05334](https://arxiv.org/abs/2602.05334)) có so sánh DT và QT nhưng Table 1 bị lệch hàng khi trích văn bản; chưa kiểm ảnh.

## 6. Phía BM25: trọng số trường, analyzer, giữ thuật ngữ gốc, rút gọn truy vấn dạng tweet

### Takeaway

(Đang bổ sung.)

### Cited Findings

- Dolamic & Savoy 2010: lỗi tên riêng và từ ghép tiếng Đức để nguyên là hai nguồn lỗi chính khi dịch truy vấn Đức→Anh cho truy hồi từ vựng. [Libra UniNE](https://libra.unine.ch/bitstreams/48f6d11f-31f3-4c24-aa95-26287a022374/download)

### Inferences

### Gaps

## 7. Nhiễm bẩn: LLM dịch có thể đã nhớ văn bản nguồn của benchmark

### Takeaway

(Đang bổ sung.)

### Cited Findings

- Jon et al. 2026 công khai rằng tập MADAR có thể nằm trong dữ liệu huấn luyện của các LLM được đánh giá. [arXiv 2611.02271](https://arxiv.org/abs/2611.02271)
- ALADAN IWSLT25 nêu giả thuyết điểm cao nhất của NLLB trên MADAR là do tập test có trong dữ liệu huấn luyện NLLB hoặc do lệch miền. [ACL 2025.iwslt-1.24](https://aclanthology.org/2025.iwslt-1.24/)

### Inferences

### Gaps

## 8. Thí nghiệm đề xuất cho dự án

### Takeaway

(Đang bổ sung; bản nháp ở mục Inferences.)

### Cited Findings

- Cơ sở của từng đề xuất nằm ở các mục 1–7.

### Inferences

1. **Bản dịch mở có cơ sở tốt hơn** (TranslateGemma-12B cho AR và DE; Jais-2-8B cho AR), chạy lại quy trình `scripts/rerank_trial/mt_open.py`, chỉ thêm 4 cột MiniLM.
2. **Đường liều–đáp ứng**: 5–6 bản dịch chất lượng tăng dần × BM25, dense, MiniLM, BGE trên pool cố định.
3. **Fine-tune MiniLM với nhiều bản dịch cho cùng claim** so với `mlft`.
4. **Trung bình logit MiniLM qua các bản dịch** so với cột riêng và rank fusion.
5. **Độ bất đồng giữa hai bản dịch** làm đặc trưng LTR.
6. **BM25**: tách hashtag CamelCase, giữ thuật ngữ gốc chữ Latin, chỉnh trọng số title, k1, b.
7. **Đo nhiễm bẩn không cần claim tiếng Anh gốc**: đổi số và thực thể trong claim nguồn rồi kiểm bản dịch.

### Gaps

- Các bài còn trong danh sách đọc và bảng mức đọc sẽ được thêm ở lần cập nhật sau.
