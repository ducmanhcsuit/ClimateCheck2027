# Paper RAG và rerank năm 2026: phần nào áp dụng được cho ClimateCheck

- **Ngày:** 2026-12-24. Đọc trong đêm, song song với phép đo `mt2_de` trên pool A.
- **Phạm vi:** 17 bài arXiv, phần lớn đăng hoặc cập nhật trong năm 2026. Các note 2026-12-11, 12-16, 12-22 và 12-23 đã bao phủ những bài cũ hơn, nên ở đây không lặp lại.
- **Nhãn:** [đo] = số đo trên máy của dự án hôm nay; [repo] = số đã có; [suy luận] = nhận định, chưa đo. Số không có nhãn lấy từ paper.
- **Mức đọc:** ghi ở từng bài trong bảng cuối. "Một phần" nghĩa là chưa đọc hết phương pháp và phụ lục.

## Kết luận

1. **Bản dịch bằng LLM là hướng có bằng chứng tốt nhất**, cả trong paper lẫn trên dữ liệu của mình. Đêm nay hướng này qua cổng ở tiếng Đức: Δ T1 DE +0.0106, CI 90% [+0.0027, +0.0185] [đo].
2. **Không bài nào cho lý do thêm tầng listwise hoặc tầng suy luận dài.** Hệ TREC 2026 dùng GPT-5.6 listwise trên top 30 mà mức tăng vẫn có CI chứa 0.
3. **Nhiều phương pháp RAG mới không khớp bài toán.** Chúng tối ưu câu trả lời của mô hình sinh, hoặc cần hàng chục nhãn cho mỗi truy vấn. Dự án không có mô hình sinh, và mỗi claim train có tối đa 5 nhãn.

## Phần áp dụng được

### A. Dịch claim bằng LLM thay cho NLLB (đang làm)

- **MeVer, CheckThat! 2026 Task 1** ([2605.24236](https://arxiv.org/abs/2605.24236)), hạng 6 trong 37. Đây là bài gần với ClimateCheck nhất: từ bài đăng mạng xã hội tìm bài báo khoa học. Bảng 10, tập dev, cùng `multilingual-e5-large`, MRR@5:

  | Truy vấn | DE | FR |
  |---|---|---|
  | Câu gốc | 0.374 | 0.456 |
  | Dịch bằng NLLB-600M | 0.366 | 0.491 |
  | Dịch bằng Llama 3 70B | **0.416** | **0.511** |

  Ở tiếng Đức, bản NLLB còn kém câu gốc một chút, còn bản dịch LLM hơn cả hai. Paper không báo CI cho bảng này.
- **Trên dữ liệu của mình** [đo]: `mt2_de` tăng T1 DE. Ở mức truy hồi, phần tăng nằm ở BM25: recall@600 +0.0207 [+0.0064, +0.0354]. Với e5 và jina, CI chứa 0. Bảng đầy đủ ở `PROGRESS.md`, mục 2026-12-24.
- **Bằng chứng ngược chiều:** với tiếng Sinhala và Tamil ([2608.12820](https://arxiv.org/abs/2608.12820)), embedding đa ngữ BGE-M3 hơn Google Translate (Recall@15 khoảng 96% so với 92–93%). Kho của họ chỉ có 1,699 đoạn. Dự án đã dùng cả hai loại nhánh, nên không phải chọn một.
- **Việc tiếp theo:** chạy `mt2_de` trên `E4`; sau đó `mt2_full` (V16) và `mt2_br` (V17) như đã đăng ký.

### B. Chưng cất kiểu pointwise, neo vào tiếng Anh (để dành, ưu tiên thấp)

- **LAMAR** ([2607.22042](https://arxiv.org/abs/2607.22042)): reranker 0.6B học lại điểm mà Qwen3-Reranker-4B chấm cho cặp tiếng Anh, trong khi đầu vào của nó là cặp đa ngữ. **Prism-Reranker** ([2604.23734](https://arxiv.org/abs/2604.23734)) thấy MSE theo từng cặp là đủ; thêm loss listwise hoặc InfoNCE không tăng thêm.
- **Cách áp dụng** [suy luận]: mô hình thầy chấm (bản dịch LLM, abstract), mô hình trò học trên (câu AR hoặc DE gốc, abstract). Được phép vì không dùng claim tiếng Anh gốc.
- **Vì sao ưu tiên thấp:** reranker mạnh hơn khi đứng riêng chỉ giữ được 10–16% mức tăng khi vào ensemble, và thêm một reranker khác họ cho Δ gần 0 (L27) [repo].
- Phần "ưu tiên tài liệu cùng ngôn ngữ" của LAMAR không dùng được, vì mọi abstract đều là tiếng Anh.

### C. Đọc điểm liên quan từ tầng giữa của LLM (thử nếu `llm_rel` phải dùng mô hình mở)

- [2607.15555](https://arxiv.org/abs/2607.15555): huấn luyện một bộ phân loại tuyến tính trên trạng thái ẩn, thay vì lấy nhãn LLM sinh ra. Tín hiệu mạnh nhất ở các tầng giữa đến cuối.
- **Kết quả không đồng đều.** Với định nghĩa "liên quan" chặt (nhãn ≥ 2), cách sinh nhãn tốt hơn ở cả ba mô hình Qwen: Qwen3-8B κ 0.353 so với 0.298. Với Llama, Aya và Gemma thì ngược lại. Task của mình cần định nghĩa chặt, và pipeline đang dùng Qwen.
- Hiện dự án đã lấy xác suất ở tầng cuối của Qwen3-4B, không phải nhãn sinh ra, nên lợi thế kỳ vọng còn nhỏ hơn [suy luận].
- **Nếu thử:** dùng lại 400 cặp chấm mù của cổng `llm_rel` làm phép thử đầu tiên, trước khi tính T1.

### D. Chỉ gọi LLM khi các tầng trước bất đồng (đã đo, tiết kiệm được ít)

- MeVer chỉ gọi GPT-5.5 khi retriever và reranker khác nhau ở hạng 1, và tăng MRR@5 trên dev từ +0.046 đến +0.062. Hai tầng của họ đồng ý ở 60.6% truy vấn, và khi đồng ý thì đúng 84.5%.
- **Thăm dò trên pool A, mốc `mt2`** [đo, không đăng ký trước; CI 95%]:

  | Hai ranker so hạng 1 | Ngôn ngữ | Tỷ lệ đồng ý | T1 khi đồng ý | T1 khi bất đồng | Hiệu |
  |---|---|---|---|---|---|
  | BGE tinh chỉnh, Qwen3-Reranker | AR | 0.16 | 0.493 | 0.370 | +0.123 [+0.046, +0.197] |
  | BGE tinh chỉnh, Qwen3-Reranker | DE | 0.18 | 0.504 | 0.392 | +0.112 [+0.044, +0.180] |
  | BGE tinh chỉnh, ensemble | AR | 0.38 | 0.446 | 0.355 | +0.091 [+0.036, +0.143] |
  | BGE tinh chỉnh, ensemble | DE | 0.36 | 0.484 | 0.370 | +0.114 [+0.060, +0.167] |

- **Đọc kết quả:** bất đồng đúng là dấu hiệu claim khó. Nhưng tỷ lệ đồng ý thấp nên chỉ bỏ qua được 16–38% claim, và những claim đó vẫn còn xa mức trần. Không nên dùng cách này để cắt chi phí `llm_rel`.
- **Điều rút ra cho prompt của `llm_rel`:** ở MeVer, prompt phân loại có ràng buộc (Hit@1 0.523) hơn prompt listwise (0.488) và pairwise (0.442). Thang điểm 0–9 cho từng cặp đã đăng ký phù hợp với kết quả này.

## Phần không nên làm

| Ý tưởng | Nguồn | Lý do |
|---|---|---|
| Listwise bằng LLM trên top 30 | DM-Lab, TREC 2026 RAG ([2611.28233](https://arxiv.org/abs/2611.28233)) | nDCG@10 +0.016 [−0.006, +0.037], nDCG@30 +0.005 [−0.003, +0.012], 22 chủ đề. Trùng với kết quả âm của dự án ở LLM ≤ 8B |
| Reranker có suy luận dài | Prism mục 6.1, dẫn lại Jedidi et al. và Lu et al. | Theo Prism, bản chấm trực tiếp hơn bản có suy luận khi huấn luyện như nhau. Tôi chưa mở hai bài gốc |
| Re³Rank 0.6B / 4B | [2611.02550](https://arxiv.org/abs/2611.02550) | Hơn mô hình nền mạnh nhất 3.11 điểm NDCG@10 trên 9 bộ, nhưng vẫn là một reranker zero-shot thêm vào; loại này đã cho Δ gần 0 ở L27 |
| Mở rộng truy vấn rồi gộp RRF | MTRACE ([2512.12694](https://arxiv.org/abs/2512.12694)) | Kém truy vấn dense đơn trong phép đo của họ. Phép đo đó chỉ dùng độ giống cosine trên 50 truy vấn, không có nhãn, nên là bằng chứng yếu |
| Bộ phân loại riêng cho từng truy vấn | [2510.04633](https://arxiv.org/abs/2510.04633) | Cần từ 64 nhãn mỗi truy vấn, hiệu quả rõ từ 128. Claim test không có nhãn nào |
| Rút tiêu chí liên quan từ các cặp đã chấm | RCL ([2602.08457](https://arxiv.org/abs/2602.08457)) | Cũng cần nhãn của chính truy vấn đó |
| Chọn tài liệu theo ích lợi cho mô hình sinh | CAR ([2605.04495](https://arxiv.org/abs/2605.04495)), BAR-RAG ([2602.03689](https://arxiv.org/abs/2602.03689)) | T1 chấm thứ hạng, không có mô hình sinh. Với FEVER, tập gần bài toán của mình nhất, CAR chỉ tăng ở 4 trên 7 cấu hình |
| Đồ thị theo cấu trúc dữ liệu | GraphER ([2603.24925](https://arxiv.org/abs/2603.24925)) | Nhắm vào bằng chứng rải ở nhiều bảng hoặc nhiều đoạn. Nhánh graph của dự án đã có trong `E4` |
| Tác tử phân tích từng đoạn | DeepEra ([2601.16478](https://arxiv.org/abs/2601.16478)) | Nêu đúng vấn đề "giống chủ đề nhưng không phải bằng chứng", nhưng tốn nhiều lời gọi LLM cho mỗi cặp. `llm_rel` là phiên bản rẻ hơn của cùng ý tưởng |

Ba bài còn lại không cho gợi ý mới:

- [2606.28352](https://arxiv.org/abs/2606.28352) (SemEval-2026 Task 8, hạng 3 trên 38) dùng dense, SPLADE, RRF và BGE reranker, tức các thành phần dự án đã có.
- [2609.02745](https://arxiv.org/abs/2609.02745) nói về việc chọn hệ truy hồi bằng LLM chấm. Bài này nhắc rằng khi hai hệ cách nhau dưới 0.001 nDCG thì cả nhãn người lẫn nhãn LLM đều không phân biệt được.
- [2605.01664](https://arxiv.org/abs/2605.01664) là thử nghiệm quy mô nhỏ, 25 truy vấn.

## Liên hệ với vấn đề nhãn thiếu (L22, L23)

[2510.04633](https://arxiv.org/abs/2510.04633) đo mức đồng thuận của LLM với người chấm: Krippendorff α chỉ 0.32–0.58. LLM chấm "liên quan" dễ hơn người, nhưng dễ một cách đều đặn, nên thứ tự các hệ thống vẫn gần đúng. Điều này hợp với cách dự án đang làm: dùng LLM để ước lượng tỷ lệ abstract thiếu nhãn, không dùng nhãn LLM làm gold để huấn luyện. Khi viết L23, nên nêu rằng LLM có xu hướng chấm dễ, nên tỷ lệ 0.70–0.86 có thể là cận trên.

## Mức đọc từng bài

| Bài | Mức đọc |
|---|---|
| 2605.24236, 2611.28233 | Phương pháp, bảng kết quả, phụ lục liên quan |
| 2607.15555, 2510.04633 | Phương pháp và phần lớn kết quả |
| 2607.22042, 2604.23734, 2512.12694 | Một phần: phương pháp, bảng chính, ablation |
| 2605.04495, 2606.28352, 2611.02550 | Một phần: tóm tắt, mở đầu và vài đoạn kết quả |
| 2602.08457, 2609.02745, 2603.24925, 2602.03689 | Tóm tắt và kết luận |
| 2601.16478, 2605.01664, 2608.12820 | Chỉ tóm tắt và mở đầu |
