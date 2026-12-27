# Kiểm chứng bằng chứng cho claim khoa học: tài liệu 2022–2026 và thí nghiệm đề xuất

> Ngày: 2026-12-27. Phạm vi: quyết định một abstract ủng hộ (S), bác bỏ (R) hay không đủ để kết luận (NEI) về một claim; trọng tâm là lỗi NEI, lớp Refutes, claim không phải tiếng Anh và LLM gán nhãn.
> Đã đối chiếu trùng lặp với `docs/research/*` và `docs/paper/references.bib`. Bài nào dự án đã biết thì ghi rõ phần đọc thêm.

**Mức đọc**, ghi ở cuối mỗi gạch đầu dòng:

- **[T]** đọc gần trọn bài. **[P]** đọc một phần: abstract, phần kết quả và bảng được trích. **[A]** chỉ đọc abstract. **[M]** đọc mã nguồn công khai của bài.
- **[S]** chỉ thấy trong kết quả tìm kiếm, chưa mở bài. Không dùng để trích trong paper.
- **[SL]** là phép tính hoặc suy luận của người viết ghi chú này, không phải số của bài báo.

Chữ viết tắt: `e2e` là macro-F1 Task 2 chấm end-to-end; "sufficiency" là câu hỏi "bằng chứng đã đủ để kết luận chưa".

## Điểm chính

1. **Hướng của lỗi NEI có vẻ đi theo lớp phổ biến của bộ dữ liệu** (suy luận từ vài bộ, chưa kiểm soát mô hình). Ở AVeriTeC, nơi Refuted chiếm khoảng hai phần ba, hệ thống đoán Refuted 60.3% số mẫu mà người chấm nói chưa đủ bằng chứng. Ở ClimateCheck của dự án, nơi Supports nhiều nhất, khoảng 40% cặp NEI trong top 10 bị đoán Supports. (Mục 1)
2. **Trong dữ liệu train, hướng S hay R gần như do claim quyết định**, nhưng `stack` chưa có feature nào ở mức claim. Đây là đề xuất có cơ sở số liệu rõ nhất (KC3), kèm một cổng kiểm tra miễn phí. (Mục 8)
3. **Viết lý do trước khi ra nhãn** có bằng chứng mạnh nhất trên chính ClimateCheck, nhưng ở đó mốc so là *sinh* nhãn. Không tìm thấy bài nào so nó với *đọc xác suất* nhãn, cách dự án đang làm, trên bài toán ba lớp có NEI. (Mục 2, KC5)
4. **Thiên lệch thứ tự nhãn có hướng phụ thuộc mô hình** đã được báo từ ICLR 2024. Phép đo của dự án là một lần xác nhận, không phải phát hiện mới. (Mục 5)
5. **Không trích kết luận "chỉ đọc claim thắng đọc bằng chứng" của bài EMNLP 2026.** Theo mã công khai của bài, hai lượt chạy được chấm trên hai tập dòng khác nhau. Cũng **không tải repo FCBench của bài đó về**: theo mã nguồn, repo nhiều khả năng chứa claim ClimateCheck tiếng Anh mà luật thi cấm dùng. (Mục 7)

---

## 1. Phát hiện "cùng chủ đề nhưng không đủ để kết luận" bằng cách nào, và được bao nhiêu?

### Takeaway

Encoder chỉ nhận ra loại NEI khó này khi được học đúng loại đó; LLM zero-shot thì lúc tốt, lúc gần bằng 0, tùy bộ dữ liệu và tên nhãn. Tách riêng câu hỏi "đủ chưa" có lợi khi bằng chứng tốt nhưng gây hại khi truy hồi yếu, và mức tăng ở nhãn ba lớp nhỏ hơn nhiều so với mức tăng ở câu hỏi đủ/không đủ.

### Cited Findings

**Cách tạo NEI quyết định mô hình học được gì**

- NEI-CAP, SciFact, 54 cặp NEI khó do người kiểm. DeBERTa học với NEI rỗng đạt NEI-F1 1.000 trên cùng loại nhưng 0.000 trên NEI khó. Recall NEI khó theo loại NEI lúc huấn luyện: abstract BM25 gần đúng 0.691; câu cùng bài nhưng không phải bằng chứng 0.679; ngẫu nhiên 0.216; rỗng 0.000. Trộn nhiều loại khó đạt 0.770, trộn cân bằng mọi loại đạt 0.915. [arXiv 2605.26663](https://arxiv.org/abs/2605.26663), bản xuất bản [2026.findings-emnlp.796](https://aclanthology.org/2026.findings-emnlp.796/) **[P]**
- Cùng bài, Qwen2.5-7B đọc xác suất nhãn, chưa huấn luyện: macro-F1 0.725, F1 S/R/NEI 0.818/0.532/0.824. LoRA trên 831 mẫu, 5 seed: NEI-F1 trên NEI khó 0.793 → 0.834 ± 0.008 (trộn loại khó), F1 Refutes 0.532 → 0.784. Trộn cân bằng: 0.817 và 0.795. **Mặt trái:** recall trên 54 cặp NEI do người kiểm giảm từ 0.963 xuống 0.900 và 0.856, vì bản chưa huấn luyện đoán NEI quá nhiều. **[P]**
- Cùng bài: ngay cả encoder học với NEI khó vẫn gán nhầm NEI thành Refutes 16.7–24.7% số cặp. **[P]**
- HNR-DAC, NLPCC 2026 Task 10 (nhãn Supported / Overstate / Topical Match / Irrelevant). Học bộ phân loại trên đoạn văn **do truy hồi trả về** thay cho đoạn gold: macro-F1 79.89 → 96.44, riêng Topical Match 74.00 → 93.33. LLM zero-shot gần như không nhận ra Topical Match: F1 6.45 (DeepSeek-V4-Pro), 3.57 (GPT-4o-mini), 0.00 (GPT-5.4). Lấy mẫu lại theo lớp không giúp (95.82 so với 95.79). Dev 217 mẫu, một seed. [arXiv 2608.07204](https://arxiv.org/abs/2608.07204) **[T]**
- RefNLI, 1,143 cặp claim–câu truy hồi (905 neutral, 66 contradiction, 37 entailment, 135 mơ hồ). Mô hình NLI học trên năm bộ dữ liệu chuẩn đoán contradiction với precision 15.8% và recall 92.4%; entailment precision 25.8%, recall 89.2%. Gemini Ultra 8-shot đỡ hơn nhưng vẫn sai nhiều: contradiction precision 36.8%, recall 59.1%. Nguyên nhân bài nêu: dữ liệu NLI giả định premise và hypothesis nói về cùng một ngữ cảnh. Bỏ khỏi tập huấn luyện các cặp ít trùng từ (Jaccard ≤ 0.15) chỉ đưa precision contradiction lên 20.3%. [arXiv 2502.05793](https://arxiv.org/abs/2502.05793) **[P]**

**NEI bị đoán thành lớp nào**

- AVeriTeC 2024, tổng kết shared task. Người chấm gán lại nhãn cho 278 mẫu bằng chứng của các hệ dự thi. Khi người chấm nói chưa đủ bằng chứng, hệ thống đoán Refuted 60.3%, chưa đủ 22.1%, Supported 11.8%, mâu thuẫn 5.9%. Điểm AVeriTeC trung bình theo nhãn gold: Supported 0.36, Refuted 0.32, chưa đủ bằng chứng 0.06. Claim Refuted chiếm khoảng hai phần ba bộ dữ liệu. [arXiv 2410.23850](https://arxiv.org/abs/2410.23850) **[P]**
- DeepSciVerify, SCitance, chỉ dùng abstract, zero-shot, 565 cặp. Recall NEI: GPT-4 74%, GPT-5.4 81%, Claude Sonnet 4.6 56%, Gemini 2.5 Flash 61%. NEI bị nhầm thành Supports 16–34%, thành Contradicts 2–9%. Mô hình nhận NEI tốt nhất lại bỏ mất nhiều Supports nhất (33% S → NEI). Trên test 91 cặp, thêm lớp NEI làm micro-F1 của GPT-4 / GPT-5.4 / Gemini / Sonnet giảm từ 91.9 / 87.8 / 86.5 / 93.2 xuống 82.2 / 74.4 / 74.4 / 81.1. [arXiv 2605.27710](https://arxiv.org/abs/2605.27710) **[P]**

**Huấn luyện để biết "thiếu bằng chứng"**

- SufficientFacts: xóa bớt thành phần câu hoặc cả câu khỏi bằng chứng rồi học tương phản hoặc thêm mẫu phản thực, 3 seed. Macro-F1 ở câu hỏi đủ/không đủ: FEVER RoBERTa 59.1 → 69.6, HoVer BERT 58.2 → 75.0, VitaminC BERT 58.5 → 72.9. **Trên nhãn veracity gốc, mức tăng nhỏ hơn nhiều:** 88.69 → 89.23, 80.75 → 81.87, 82.26 → 83.56. Abstract ghi tối đa +17.8 và +2.6, thân bài ghi +17.2 và +3.6, nên nêu số trong bảng khi trích. [arXiv 2204.02007](https://arxiv.org/abs/2204.02007) **[P]**
- DeclineCraft, 27 LLM, 300 câu hỏi không có lời đáp và 700 câu có. Mô hình tinh chỉnh để biết từ chối chỉ **đổi chỗ trên đường đánh đổi**, không vượt ra ngoài: Trust-Align 3B từ chối đúng 35.7% → 89.3%, nhưng chỉ còn trả lời 43.6% số câu có lời đáp. [arXiv 2610.28340](https://arxiv.org/abs/2610.28340) **[P]**

**Hai bước (đủ chưa, rồi ủng hộ hay bác bỏ) so với một bước**

- QMUL-SDS, SciFact dev, RoBERTa-large. Khi có bằng chứng gold: accuracy 81.93 → 85.98, macro-F1 80.19 → 84.69, số CONTRADICT đúng 47 → 53 trên 71. Với bộ truy hồi tốt của họ: F1 62.50 → 64.52. **Với bộ truy hồi yếu, kết quả đảo chiều: 52.06 → 47.52.** Một lần chạy, không có khoảng tin cậy. [arXiv 2104.11572](https://arxiv.org/abs/2104.11572) **[T]**
- Sufficient Context (ICLR 2025): nhãn "đủ/không đủ" nhị phân được đưa cùng độ tự tin của mô hình vào **một hồi quy logistic**, giống cấu trúc `stack` của dự án. Tỷ lệ đúng khi được phép bỏ qua câu khó tăng hơn 10% ở vùng chính xác cao nhất (Gemma 27B, HotpotQA) và hơn 5% ở độ phủ gần 70% (Gemini 1.5 Pro). **Mặt trái:** với Gemma 27B trên Musique, hệ số của feature này bằng 0. Mô hình entailment (TRUE-NLI) chỉ đạt accuracy 82.6% khi đoán "đủ", so với 93.0% của Gemini 1.5 Pro 1-shot, nên NLI không thay được câu hỏi "đủ chưa". [arXiv 2411.06037](https://arxiv.org/abs/2411.06037) **[P]**
- Decision sink: ba mô hình quyết định, 11 bộ dữ liệu. Khi bỏ bằng chứng, accuracy giảm từ 77–84% xuống 48–50% nhưng tỷ lệ trả lời tự tin chỉ giảm từ 78–91% xuống 66–79%. Thêm lựa chọn "tài liệu không đủ để quyết định" đưa tỷ lệ sai-mà-tự-tin từ 33–39% xuống 2–4%, còn accuracy giữa các đáp án gốc gần như không đổi. Người chấm cũng nhầm 9 trong 28 ngữ cảnh đủ thành không đủ. [arXiv 2612.16699](https://arxiv.org/abs/2612.16699) **[P]**

**Bộ dữ liệu có mơ hồ thật**

- AmbiFC: 37.2% mẫu mơ hồ có nhãn chung là neutral dù vẫn chứa câu ủng hộ hoặc bác bỏ. Chọn câu bằng chứng rồi mới phân loại không hơn đọc cả đoạn (accuracy 94.0–94.1 so với 94.1–94.4). Học với phân bố nhãn mềm tăng độ khớp trên phần mơ hồ từ 0.642 lên 0.751. [arXiv 2104.00640](https://arxiv.org/abs/2104.00640) **[P]**

### Inferences

- **[SL]** Hai loại lỗi NEI của dự án có hai nguồn khác nhau. NEI → S giống lỗi "Topical Match". NEI → R (23.0% AR, 21.0% DE, cấu hình `final_full`) giống "false contradiction" của RefNLI: abstract nói về nơi, thời kỳ hoặc đối tượng khác, nên khác claim mà không bác bỏ claim. Tỷ lệ này nằm cùng khoảng 16.7–24.7% của NEI-CAP dù mô hình và dữ liệu khác nhau.
- **[SL]** Hướng lỗi trùng với lớp phổ biến: AVeriTeC nhiều Refuted nên NEI → Refuted; ClimateCheck nhiều Supports nên NEI → Supports. Ý này dùng được ngay cho mục phân tích lỗi, nhưng mới dựa trên vài bộ dữ liệu và chưa kiểm soát mô hình.
- **[SL]** Dự án đã có sẵn đúng loại NEI khó: 1,173 cặp NEI gold mỗi ngôn ngữ là abstract do truy hồi trả về. Vì vậy phần lớn lợi ích của "dùng NEI khó" có lẽ đã nằm trong `nliFT`. Tạo thêm NEI nhân tạo có ưu tiên thấp.
- **[SL]** Bộ truy hồi ở đây yếu (T1 0.42–0.46), nên kết quả đảo chiều của QMUL là cảnh báo trực tiếp với bản hai bước cứng. Dạng an toàn hơn là đưa câu hỏi "đủ chưa" thành feature của `stack`, để hồi quy tự đặt trọng số.
- **[SL]** Một phần lỗi NEI có thể không sửa được vì nhãn. Độ khớp giữa người gán nhãn trên tập train là Cohen's κ 0.73 ([2026.nslp-1.6](https://aclanthology.org/2026.nslp-1.6/), dự án đã có), và ba lượt chấm mù của dự án cho S/R ở 27–60% số cặp gold NEI (L23).

### Gaps

- Chưa tìm thấy bài 2025–2026 nào báo riêng recall của NEI khó trên HealthVer, CoVERT hoặc SciFact-Open với LLM.
- NEI-CAP chỉ làm đầy đủ trên SciFact; FEVER và HoVer chỉ là phép đối chứng nhỏ, không có người kiểm.
- Không tìm thấy số NEI theo lớp của AVeriTeC 2025–2026; số ở trên là của lượt 2024.

---

## 2. Kiểm chứng claim khoa học 2025–2026 đạt tới đâu, và phần nào đến từ suy luận, tách claim, chọn câu bằng chứng?

### Takeaway

Các LLM hàng đầu đã hội tụ (SciFact 0.81–0.85, HealthVer 0.58–0.62 accuracy) và mô hình 3B huấn luyện đúng việc theo kịp. Viết lý do trước khi ra nhãn giúp rõ ở mô hình 12–14B trên chính ClimateCheck, nhưng bằng chứng chung trái chiều; tách claim thành mệnh đề con không đáng làm với claim ngắn.

### Cited Findings

**Mức đạt được**

- Med-V1, zero-shot. SciFact (340 cặp): LLM hàng đầu 0.812–0.847, GPT-5 0.818; Med-V1 3B 0.844 và 0.856, tăng từ 0.600 và 0.638 của mô hình gốc. HealthVer (903): LLM hàng đầu 0.576–0.615, Med-V1 0.575 và 0.588. Bước GRPO chỉ thêm 0.77 và 0.22 điểm so với chỉ SFT. Trong 100 lỗi lấy mẫu mỗi bản, 68% và 71% là dự đoán chấp nhận được hoặc claim hỏng. [arXiv 2603.05308](https://arxiv.org/abs/2603.05308) **[P]**
- 2026.bionlp-1.57 (dự án đã có bản arXiv 2606.12854; phần mới là F1 theo lớp). Refutes chuyển miền kém nhất: học trên HealthVer, thử trên SciFact, F1 Refutes chỉ 55.7 (Mistral-7B) và 21.9–29.1 (BioLinkBERT), trong khi F1 NEI là 67.1–75.3. GPT-5 đoán thừa NEI trên HealthVer, macro-F1 42.4. [ACL 2026.bionlp-1.57](https://aclanthology.org/2026.bionlp-1.57/) **[P]**
- CARE-XAI, 1,752 claim y sinh. Encoder chỉ đọc claim đạt macro-F1 0.547; thêm bằng chứng PubMed tự truy hồi còn 0.386; bằng chứng gold 0.692 (trung bình 9 lượt). LLM chỉ trả nhãn: 0.331 / 0.343 / 0.648. Lợi hay hại tùy nguồn claim: trên SciFact, truy hồi đưa LLM từ 0.291 lên 0.486; trên PUBHEALTH từ 0.257 xuống 0.224. [arXiv 2608.01409](https://arxiv.org/abs/2608.01409) **[P]**

**Viết lý do so với đọc thẳng nhãn: bằng chứng ủng hộ**

- **Trên chính ClimateCheck 2026** (DFKI, bài nộp chính thức, weighted F1 Task 1.2). Viết lý do trước rồi ra nhãn so với ra nhãn trước rồi giải thích: Phi-3-medium 14B 0.62 so với 0.41; Mistral-Nemo 12B 0.64 so với 0.41; GPT-4o-mini 0.63 so với 0.62. T5-base tinh chỉnh thì ngược lại: 0.49 so với 0.54. Không có khoảng tin cậy, và hai prompt khác nhau cả ở câu hỏi chứ không chỉ ở thứ tự. Dự án mới có bài này ở một dòng bảng tổng hợp. [ACL 2026.nslp-1.25](https://aclanthology.org/2026.nslp-1.25/) **[T]**
- ThinknCheck, Gemma3 1B 4-bit, nhãn nhị phân. Học kèm lý do đạt balanced accuracy 78.1 trên LLM-AggreFact, bỏ lý do còn 57.5; trên SciFact dev 64.7 so với 21.7. Nhưng CoT zero-shot trên mô hình gốc làm giảm 55.7 → 51.4. Mức 21.7 thấp hơn đoán ngẫu nhiên nhiều, nên có thể do sai định dạng đầu ra; bài không giải thích. [arXiv 2604.01652](https://arxiv.org/abs/2604.01652) **[P]**
- EfficientJev, Qwen3.5-9B trên JevBench (2–6 lựa chọn): giải mã có suy luận 96.55, đọc xác suất một lượt 82.41, trung bình hoán vị vòng 80.34. [arXiv 2612.17597](https://arxiv.org/abs/2612.17597), Table 19 **[P]**. Mỗi câu được sinh tới 8,192–32,768 token, nên không suy thẳng ra cho lý do ngắn. Nhãn hàng trong bản văn bản của PDF bị lệch một dòng; đã căn lại theo thứ tự 12 benchmark.
- Qwen3-8B trên 20 claim SciFact (chỉ S/R): bật thinking đúng 17/20, một cấu hình cũ không thinking đúng 10/20. Hai cấu hình khác nhau ở bốn điểm cùng lúc và cỡ mẫu rất nhỏ; chính tác giả nói không quy được cho thinking. [arXiv 2612.00409](https://arxiv.org/abs/2612.00409) **[P]**

**Viết lý do: bằng chứng chống**

- Cùng bài EfficientJev: tính trên toàn bộ benchmark, đọc xác suất có hoán vị bằng hoặc hơn giải mã có suy luận ở 13 trên 16 mô hình, nhanh hơn 8.5–156 lần. Với chính Qwen3.5-9B trên MLDR (4 lựa chọn): giải mã 89.96, một lượt 96.55, trung bình hoán vị vòng 97.90. Khi **không** suy luận, sinh nhãn kém đọc xác suất một lượt 1.2–2.7 điểm (chỉ đo trên Qwen3-1.7B và Qwen3-VL-2B). **[P]**
- DeclineCraft: cùng trọng số, bật thinking khi **không** có tài liệu làm giảm có ý nghĩa tỷ lệ từ chối đúng ở 8 trên 13 mô hình và không tăng ở mô hình nào; câu từ chối biến thành phủ nhận tiền đề. **Khi có tài liệu truy hồi, tác dụng khác nhau tùy mô hình.** [arXiv 2610.28340](https://arxiv.org/abs/2610.28340) **[P]**
- Med-V1: trong các lỗi thật, lỗi suy luận (22 và 20 trên 100) nhiều gấp đôi lỗi kiến thức (10 và 9). Dạng điển hình: các bước mạch lạc nhưng kết luận trái với bằng chứng vừa nêu. **[P]**
- Reasoning cho lập luận khoa học, mô hình 1B, SciFact chỉ hai lớp S/R trên câu bằng chứng: SFT có CoT F1 60.72, không CoT 60.21; sau RL, có CoT 43.16, không CoT 57.32. Tác giả kết luận tác vụ này ít phụ thuộc CoT. [arXiv 2611.27722](https://arxiv.org/abs/2611.27722) **[P]**
- Jev-as-a-Judge, 495 claim LLM-AggreFact. Mô hình quyết định rẻ và LLM hàng đầu ngang balanced accuracy (hiệu −0.56 [−5.6, +4.5]) nhưng tỷ lệ xác nhận sai là 23.23% so với 14.14%. **Chuyển các claim kém tự tin sang mô hình mạnh không tách được khỏi chuyển ngẫu nhiên cùng số lượng.** [arXiv 2610.20634](https://arxiv.org/abs/2610.20634) **[P]**

**Tách claim và chọn bằng chứng**

- Warrant Gap, nhãn nhị phân. Tách theo khuôn 5W1H cứng làm FEVER giảm 23.6 điểm (Qwen3-4B) và 27.6 điểm (Gemma2-9B). Trên SciFact, trực tiếp / 5W1H / 5W1H rồi chấm lại theo cả claim: Qwen3-4B 69.7 / 71.3 / 75.5; Llama3.1-8B 67.6 / 56.4 / 56.9; Gemma2-9B 76.1 / 68.6 / 77.7. Tách mệnh đề nguyên tử trên SciFact: Qwen3-4B 72.3, Gemma2-9B 73.9, tức một mô hình tăng, một mô hình giảm. [arXiv 2606.24627](https://arxiv.org/abs/2606.24627) **[P]**
- Decomposition Dilemmas, WICE mức câu, MiniCheck-7B: không tách 80.01, có tách 74.74 / 76.81 / 71.11 balanced accuracy. Với claim đơn giản, càng tách nhiều càng kém. [arXiv 2411.02400](https://arxiv.org/abs/2411.02400) **[P]**
- ProClaim, 200 claim đồng thuận khoa học, chỉ S/R. Rút từ bài báo ra các mệnh đề đã gán lập trường (bằng Qwen3.5-9B) rồi mới kết luận đạt độ khớp 0.77, so với 0.65 khi đọc abstract và 0.70 khi đọc toàn văn (p = 0.024). Đây là kết luận từ **nhiều bài**, không phải nhãn từng cặp. [arXiv 2610.40906](https://arxiv.org/abs/2610.40906) **[P]**
- SciClaims: Phi-3 Small zero-shot đạt F1 0.6525 trên SciFact. [arXiv 2503.18526](https://arxiv.org/abs/2503.18526) **[A]** cộng một dòng Table 2

### Inferences

- **[SL]** Bằng chứng mạnh nhất cho việc viết lý do lại nằm trên dữ liệu ClimateCheck và ở đúng cỡ 12–14B: DFKI 2026 ở trên và EFC 2025 mà dự án đã ghi (Qwen3-14B 0.716 có suy luận, 0.597 không). Cả hai so với **sinh** nhãn ngay, không so với **đọc xác suất** nhãn như dự án đang làm, nên chưa trả lời đúng câu hỏi của ta. EfficientJev có so với đọc xác suất, nhưng trên benchmark trắc nghiệm chung, và kết quả đổi chiều theo benchmark. Đây là lỗ hổng đo được với chi phí vừa phải (KC5).
- **[SL]** Nếu định chỉ viết lý do cho các cặp kém tự tin để tiết kiệm, phải có đối chứng chọn ngẫu nhiên cùng số cặp (theo Jev-as-a-Judge).
- **[SL]** Claim của dự án là câu ngắn, giống nhóm "độ phức tạp 1", nên tách mệnh đề nhiều khả năng gây hại. Không đề xuất.

### Gaps

- Không tìm thấy phép so 2026 nào trên cùng mô hình, cùng dữ liệu ba lớp có NEI, giữa viết lý do và đọc xác suất nhãn, kèm F1 theo lớp.
- CoVERT (300 tweet: 198 S, 66 R, 36 NEI; κ 0.44 của người gán nhãn thuê ngoài, [arXiv 2204.12164](https://arxiv.org/abs/2204.12164)) **[P]** là bộ tweet y sinh gần nhất, nhưng không tìm thấy kết quả LLM 2025–2026 có báo NEI.

---

## 3. Điều gì cải thiện phát hiện Refutes?

### Takeaway

Cách có số liệu rõ nhất là huấn luyện với NEI khó thay cho NEI rỗng: F1 Refutes trên SciFact tăng từ 0.645 lên 0.784–0.795 (Qwen2.5-7B). Chấm thêm claim phủ định trên cùng abstract thì không tìm thấy bài nào đo khi có NEI, và bằng chứng gần nhất không ủng hộ mạnh: sửa mâu thuẫn giữa hai xác suất không làm mô hình đúng hơn một cách ổn định.

### Cited Findings

**Phủ định claim**

- 2602.18693 (dự án đã biết; phần mới là bảng số). Claim phủ định dùng để **truy hồi thêm bằng chứng**, không phải để chấm lại cùng abstract. SciFact, macro-F1, nguồn PubMed: Llama-70B 0.584 → 0.605, 405B 0.576 → 0.599, Phi-4 0.578 → 0.579, Qwen2.5 0.573 → 0.591, Mistral 0.566 → 0.585. Với nguồn Google có mô hình tăng (Llama-70B 0.530 → 0.573), có mô hình giảm (Phi-4 0.574 → 0.568, Qwen 0.565 → 0.563). Không kiểm định. [arXiv 2602.18693](https://arxiv.org/abs/2602.18693) **[P]**
- Complement consistency: sáu mô hình 3–8B ở 4 bit, có Qwen3-4B, Qwen3-8B, Llama-3.1-8B. P(c) + P(¬c) trung bình 1.18 trên 2,304 trạng thái. Trên 48 claim AVeriTeC, độ lệch tuyệt đối trung bình 0.326; độ lệch do phủ định lớn gấp 2.0–10.4 lần độ lệch khi chỉ diễn đạt lại claim. Claim đúng bị đẩy lên (độ lệch có dấu 0.349), claim sai lệch cả hai phía (0.025). **Lấy trung bình với bản phủ định sửa được tính nhất quán nhưng không tăng độ chính xác một cách đáng tin.** Nhãn nhị phân, không có NEI, xác suất do mô hình tự nói ra. [arXiv 2610.32874](https://arxiv.org/abs/2610.32874) **[P]**
- Logical consistency (ICLR 2025): tinh chỉnh trên cặp p / ¬p tăng cả accuracy lẫn nhất quán, ví dụ Llama2-7B 0.87 → 0.97 và 0.76 → 0.94 trên sự kiện Freebase. Nhị phân, không có NEI. [arXiv 2412.16100](https://arxiv.org/abs/2412.16100) **[P]**
- PCC: hiệu log xác suất giữa "đúng" và "sai", cộng mức mâu thuẫn giữa hai lý do viết dưới hai giả định. F1 lớp sai trên SciFact: GPT-4o 0.62 so với 0.58 của hệ tốt nhì; **GPT-4o-mini 0.55 so với 0.57, tức thua.** [arXiv 2601.02574](https://arxiv.org/abs/2601.02574) **[P]**

**Đổi chiều cặp thay vì phủ định claim**

- Ask Twice (AACL 2026), AttributionBench ngoài miền, nhãn nhị phân, zero-shot. Chấm cả hai chiều (abstract → claim và claim → abstract) rồi cộng có trọng số. DeBERTa-v3-base NLI: chiều chuẩn (abstract là premise) 67.8, chiều ngược 59.7, hai chiều **75.5** F1. Cả tám mô hình NLI tăng 3.5–7.8 điểm so với chiều tốt nhất của chính nó. **Mặt trái:** với cross-encoder đã học độ liên quan (MiniLM MS MARCO tinh chỉnh), mức tăng chỉ 0.1. Bài cũng báo rằng thêm xác suất contradiction hoặc neutral không giúp gì; chỉ nên trích kết quả đo, vì lý do bài nêu (ba xác suất cộng lại bằng 1) vẫn để lại hai bậc tự do. [ACL 2026.aacl-long.24](https://aclanthology.org/2026.aacl-long.24/) **[P]**

**Dữ liệu huấn luyện và lỗi còn lại**

- NEI-CAP: thêm NEI khó vào huấn luyện cũng tăng F1 Refutes (0.645 với NEI rỗng, 0.784–0.795 với NEI khó). [arXiv 2605.26663](https://arxiv.org/abs/2605.26663) **[P]**
- ThinknCheck: trên SciFact, 32.8% lỗi là phủ định hoặc thời gian, 41.4% là quá thận trọng. [arXiv 2604.01652](https://arxiv.org/abs/2604.01652) **[P]**
- SCITAB: trong 100 claim refuted lấy mẫu từ SciFact, 85 chỉ thêm từ phủ định vào câu gốc hoặc diễn đạt lại câu bằng chứng. LLM hay bỏ sót từ phủ định trong claim. Vì vậy số Refutes trên SciFact dễ hơn thực tế và **không chuyển thẳng** sang claim mạng xã hội. [arXiv 2305.13186](https://arxiv.org/abs/2305.13186) **[P]**
- Một bản thảo trên preprints.org lập luận rằng một lượt NLI không cho tín hiệu contradiction độc lập với entailment. Trang chặn truy cập tự động nên chưa đọc: preprints.org/manuscript/202609.1026 **[S]**

### Inferences

- **[SL]** F1 Refutes của dự án (0.478 AR, 0.490 DE, cấu hình `final_full`) bị chặn trước hết bởi truy hồi: chỉ 45.2% và 49.0% cặp R vào được top 10. Trong top 10, recall R đã là 86.3% và 83.7%, còn precision R chỉ 0.615 và 0.609, chủ yếu do NEI → R. Vì vậy "giúp mô hình nhận ra Refutes" không phải chỗ nghẽn; "giúp mô hình không gọi NEI là Refutes" mới là chỗ nghẽn.
- **[SL]** Ý tưởng hiệu (c, ¬c) có thể là điểm mới, nhưng kỳ vọng nên thấp. Lý do hợp lý nhất để thử: với NEI, cả P(R|c) và P(R|¬c) đều có thể cao vì mô hình bám vào khác biệt ngữ cảnh; với R thật thì chỉ một bên cao.

### Gaps

- Không có bài nào đo (c, ¬c) với nhãn ba lớp có NEI trên bằng chứng cố định. Đã tìm bằng hai cách diễn đạt khác nhau, không ra.

---

## 4. Claim không phải tiếng Anh: giữ bản gốc, dùng bản dịch, hay kết hợp?

### Takeaway

Dịch claim sang tiếng Anh có lợi rõ ở hai ngôn ngữ ít tài nguyên đã được đo (Hy Lạp, Romania). Chưa bài nào đo việc dịch claim tiếng Đức hoặc phương ngữ Levant cho bước kiểm chứng; riêng tiếng Levant làm mô hình mất 4–6 điểm đọc hiểu so với tiếng Ả Rập chuẩn.

### Cited Findings

- Bài dựng trên EuroVerdict, 190 claim mỗi ngôn ngữ, bằng chứng gold, chỉ chấm trên claim bị bác bỏ. Llama-3.1-8B: EN 80.00, DE 70.53, EL 24.74, RO 17.89. Qwen2.5-7B: EN 58.42, DE 63.68, EL 46.84, RO 34.21. Dịch claim sang tiếng Anh: Llama RO lên 50.53, EL lên 64.21; Qwen RO lên 42.63, EL lên 51.05. Dịch không lấp hết khoảng cách. **Không thử dịch tiếng Đức**, và khoảng cách EN–DE trái dấu giữa hai mô hình. Thước đo chỉ là tỷ lệ đoán Refuted, nên lẫn với thiên lệch đoán Refuted. [arXiv 2611.18623](https://arxiv.org/abs/2611.18623) **[P]**
- XFEVER: XLM-R-large học tiếng Anh đạt 89.5 trên EN và 82.0–87.3 trên năm ngôn ngữ khác. Bản dịch người và bản dịch máy cho kết quả như nhau (83.4 so với 83.7, 600 cặp). Không có tiếng Đức hay tiếng Ả Rập. [arXiv 2310.16278](https://arxiv.org/abs/2310.16278) **[P]**
- Jev trên tiếng Ả Rập, hiệu phương ngữ trừ MSA trên cùng câu, Bắc Levant. Đọc hiểu Belebele: Gemma-4-31B −4.44 [−6.43, −2.45], Jais-2-8B −6.11 [−8.95, −3.31], Jev 1.14.0 −4.89 [−6.65, −3.11]. Phân loại chủ đề SIB-200: Gemma −0.80 [−2.10, +0.51], tức không tách khỏi 0. Mức mất tùy tác vụ. [arXiv 2611.10802](https://arxiv.org/abs/2611.10802) **[P]**
- AraDiCE, Belebele MSA / Levant / tiếng Anh: Llama 3 0.49 / 0.42 / 0.87; Jais 0.57 / 0.49 / 0.80. Khoảng cách tới tiếng Anh lớn hơn nhiều khoảng cách giữa MSA và phương ngữ. Mô hình đời cũ. [arXiv 2409.11404](https://arxiv.org/abs/2409.11404) **[P]**
- 2509.25138, sáu LLM mở, 20 ngôn ngữ, ghép bài đăng với claim đã kiểm chứng. Ngôn ngữ của **lời hướng dẫn**: ở zero-shot, dùng ngôn ngữ đích làm giảm kết quả ở hầu hết mô hình (trừ Gemma3 27B), và Qwen3 8B/14B giảm mạnh ở zero-shot lẫn CoT. Nhưng tính trung bình mọi kiểu prompt đơn ngữ, tiếng Đức lại tăng khoảng 4% macro-F1 và tiếng Ả Rập cũng tăng. [arXiv 2509.25138](https://arxiv.org/abs/2509.25138) **[P]**
- SWORD: mô hình bác bỏ câu sai kém nhất quán giữa các ngôn ngữ; chênh tới 28 điểm phần trăm giữa nhóm ngôn ngữ Tây Âu và Đông Á. Không có bằng chứng kèm theo, nên đo kiến thức sẵn có chứ không đo kiểm chứng. [arXiv 2609.09349](https://arxiv.org/abs/2609.09349) **[P]**
- ArabCulture-Dialogue: phương ngữ kém MSA ở cả ba tác vụ. [arXiv 2605.00119](https://arxiv.org/abs/2605.00119) **[A]**

### Inferences

- **[SL]** Prompt hiện tại đưa cả claim gốc lẫn bản dịch tiếng Anh, với lời hướng dẫn tiếng Anh. Với Qwen zero-shot, lời hướng dẫn tiếng Anh là lựa chọn được bằng chứng ủng hộ.
- **[SL]** L31 của dự án cho thấy bản dịch tốt hơn trong prompt giúp Task 2. Đây là bằng chứng trực tiếp hơn mọi bài ở trên cho cặp Đức/Levant, và là một điểm paper có thể nêu.

### Gaps

- Không tìm thấy bài nào kết hợp **nhiều bản dịch của một claim** cho bước kiểm chứng (chỉ có cho truy hồi). KC2 lấp được chỗ này gần như miễn phí.
- Không có benchmark NLI hoặc kiểm chứng claim cho tiếng Levant.

---

## 5. Thiên lệch theo thứ tự nhãn: đã biết gì, và phép đo của dự án đứng ở đâu?

### Takeaway

Nhiều bài đã báo rằng hướng lệch phụ thuộc mô hình, và lượng tử hóa cũng đủ làm đổi hướng. Phép đo của dự án vì vậy là một lần xác nhận trên bài toán ba nhãn có NEI, không phải phát hiện mới.

### Cited Findings

**Bài nào đã nói hướng lệch thay đổi theo mô hình**

- PriDe (ICLR 2024), 20 LLM: không thấy mẫu lệch nhất quán ngay cả trong cùng một họ mô hình. llama-30B chọn A/B/C/D 34.6/27.3/22.3/15.8%; gpt-3.5-turbo 22.5/25.6/32.3/19.6%. Dời đáp án đúng về A: llama-30B +15.2 điểm, falcon-inst-40B −13.3 điểm. [arXiv 2309.03882](https://arxiv.org/abs/2309.03882) **[P]**
- Bits or permutations: Qwen3-0.6B ưa ô D (40%) ở fp16 nhưng ưa ô A (78%) ở 4 bit; 1.7B từ ô A (29%) sang ô B (37%). Trung bình bốn thứ tự vòng thêm 5.3 và 12.6 điểm (0.6B, fp16 và 4 bit), 3.8 và 4.9 điểm (1.7B). Chỉ hai mô hình nhỏ, lượng tử hóa mô phỏng. [arXiv 2611.14413](https://arxiv.org/abs/2611.14413) **[P]**
- Serial Position Effects: lệch về đầu ở 73 trên 104 tổ hợp mô hình–tác vụ, nhưng vài mô hình không lệch hoặc lệch về giữa. [ACL 2025.findings-acl.52](https://aclanthology.org/2025.findings-acl.52/) **[P]**
- Fragile Preferences: lệch về đầu khi các lựa chọn đều tốt, lệch về cuối khi đều kém. [arXiv 2506.14092](https://arxiv.org/abs/2506.14092) **[P]**
- Exploiting Primacy: tinh chỉnh theo chỉ dẫn làm tăng lệch về đầu ở Llama2, Llama3-8B, Mistral-7B. [arXiv 2507.13949](https://arxiv.org/abs/2507.13949) **[P]**
- NEI-CAP: Llama-3.1-8B đổi NEI-F1 tới 0.222 khi đổi thứ tự nhãn (0.164 nếu đọc xác suất nhãn), Qwen2.5-7B chỉ 0.032. Đây là số gần nhất với tình huống của dự án: ba nhãn S/R/NEI trên SciFact. [arXiv 2605.26663](https://arxiv.org/abs/2605.26663) **[P]**

**Cách sửa và mức được**

- Rotation Is Not Enough, MMLU-Pro 6 lựa chọn, 500 câu. Accuracy và tỷ lệ đổi đáp án của Qwen3.5-9B: một thứ tự 59.4 / 34.5; PriDe 60.0 / 34.1; vòng 63.9 / 16.9; Williams 64.0 / 11.1. Llama-3.1-8B: 38.9 / 56.8; 42.4 / 47.1; 47.6 / 28.1; 49.7 / 20.2. [arXiv 2611.40896](https://arxiv.org/abs/2611.40896) **[P]**
- AnyJev: chia cho prior của nhãn (ước lượng từ đầu vào không nhãn) rồi trung bình các hoán vị vòng. Trên hai tác vụ 20 lựa chọn, tỷ lệ đổi đáp án 0.328 → 0.138 và 0.334 → 0.183, accuracy +7.2 và +5.9 điểm, đúng ở 11 trên 11 mô hình. **Khi ít lựa chọn thì không thấy lợi:** trên 213 câu JevBench (trung bình 3.6 lựa chọn, 8 mô hình), mọi khoảng tin cậy đều chứa 0, gộp lại +0.006 [−0.004, +0.018]. [arXiv 2610.00831](https://arxiv.org/abs/2610.00831) **[P]**
- Batch Calibration (ICLR 2024), PaLM 2-S: MNLI 68.52 → 75.12, ANLI-R3 42.53 → 55.75, trung bình 13 bộ 66.20 → 74.41, không tốn thêm lượt gọi. Contextual calibration trên cùng mô hình lại làm **giảm** MNLI còn 60.07 và QNLI từ 81.20 còn 56.86. [arXiv 2309.17249](https://arxiv.org/abs/2309.17249) **[P]**
- Label bias, 279 tác vụ, 10 LLM: contextual calibration không giúp Llama-2 và có thể làm giảm kết quả. [arXiv 2405.02743](https://arxiv.org/abs/2405.02743) **[P]**
- Nhân logit theo lớp, NLPCC 2026 Task 10 (hệ thứ hai): macro-F1 OOF 89.40 → 90.00, đổi 33 trên 2,162 quyết định; bảng xếp hạng công khai 84.61 → 86.99 nhưng hệ số được chỉnh có nhìn điểm đó. Mức OOF nhỏ, cùng kiểu với `t2_dec` của dự án. [arXiv 2609.22774](https://arxiv.org/abs/2609.22774) **[T]**
- Contextual calibration gốc: [arXiv 2102.09690](https://arxiv.org/abs/2102.09690) **[P]**. PA-GRPO huấn luyện tính nhất quán theo hoán vị: [ACL 2026.acl-long.1621](https://aclanthology.org/2026.acl-long.1621/) **[P]**
- EfficientJev: chỉ lấy trung bình hai thứ tự xuôi và ngược có thể kém trung bình vòng tới 16.44%. [arXiv 2612.17597](https://arxiv.org/abs/2612.17597) **[P]**

### Inferences

- **[SL]** So sánh trong paper nên viết: "hướng lệch khác nhau giữa ba mô hình, đúng như các báo cáo trước (PriDe; Bits or permutations)". Ba mô hình của dự án khác nhau cả ở mức lượng tử hóa (Q8_0 và Q4_K_M), nên **không** được quy sự khác nhau cho cỡ hay họ mô hình.
- **[SL]** Số của dự án bổ sung cho AnyJev. Với ba lựa chọn, trung bình đủ 6 thứ tự hơn trung bình một thứ tự +0.040 [+0.028, +0.053] ở Qwen3.5-9B và +0.043 [+0.030, +0.056] ở Llama-3.1-8B, chỉ +0.004 [−0.003, +0.011] ở Qwen3-4B. Vậy "ít lựa chọn thì không đáng sửa" không phải quy luật chung; hai mô hình được lợi đều ở 4 bit.
- **[SL]** Dịch chuyển log xác suất theo từng lớp là phép cộng hằng số, mà hệ số chặn của hồi quy logistic trong `stack` đã hấp thụ. Vì thế các phép hiệu chỉnh loại này khó tăng e2e, khớp với kết quả +0.0002 khi thêm thứ tự thứ hai vào `stack`.

### Gaps

- Không tìm thấy bài nào đo đủ 6 thứ tự của ba nhãn S/R/NEI trên claim ngoài tiếng Anh.

---

## 6. Dùng tín hiệu kiểm chứng để cải thiện xếp hạng: khi nào có ích?

### Takeaway

Không tìm thấy bài nào đo recall ở ngưỡng nhỏ khi thêm xác suất NLI hoặc lập trường làm feature rerank. Các bài gần nhất cho thấy ép mô hình theo lập trường làm hỏng độ đúng chủ đề.

### Cited Findings

- 2608.28283 (dự án mới có abstract; nay đọc mục 3–6). Embedding bỏ qua lập trường: Qwen3-Embedding-8B sai lập trường 39.7%, Qwen3-Reranker-8B gần như không sửa được (38.5%). Đặt reranker sau bộ truy hồi đã học lập trường làm Precision@R giảm 0.95 → 0.645. Học lập trường làm tỷ lệ kết quả đúng phe nhưng lạc chủ đề tăng 5.6% → 12.9%; trộn BM25 kéo lại được một phần (0.690 → 0.723 trên ArgTumour) nhưng làm tăng lỗi lập trường. [arXiv 2608.28283](https://arxiv.org/abs/2608.28283) **[P]**
- CoBiT (dự án mới có abstract), 707 cặp claim–phản claim. Reranker nghiêng về tài liệu ủng hộ: 0.75–0.77 ở OpenScholar và SciRAG, 0.50 ở ScholarQA (0.50 là không lệch). [ACL 2026.emnlp-main.44](https://aclanthology.org/2026.emnlp-main.44/) **[P]**

### Inferences

- **[SL]** Task 1 coi S và R như nhau, nên reranker không phân biệt lập trường không phải là vấn đề. Chỉ tín hiệu P(S) + P(R) so với NEI mới có lý do giúp. Hướng này đã được thử một phần: L4 cho thấy NLI tinh chỉnh không giúp Task 1, và cổng `llm_rel` không đạt với cả Qwen3.5-9B lẫn Qwen3-14B (V15, đóng ngày 2026-12-27). Không đề xuất thêm.
- **[SL]** Nếu reranker nghiêng về tài liệu ủng hộ như CoBiT báo, cặp R sẽ bị đẩy xuống. Số của dự án cùng chiều nhưng nhỏ: 45.2% cặp R so với 51.5% cặp S vào top 10 ở AR (`final_full`). Phân biệt được nguyên nhân cần so trong cùng claim, mà chỉ 55 claim có cả S lẫn R.

### Gaps

- Không có số nào về recall@2 hoặc recall@5 khi thêm feature lập trường.

---

## 7. Có công trình 2026 mới nào dùng nhãn ClimateCheck không?

### Takeaway

Có một bài EMNLP 2026 kết luận mô hình chỉ đọc claim thắng mô hình đọc bằng chứng trên ClimateCheck. Mã công khai của bài cho thấy hai lượt chạy được chấm trên hai tập dòng khác nhau, và tập chấm nhiều khả năng chứa claim đã có trong tập huấn luyện, nên chưa thể trích kết luận này.

### Cited Findings

**Số của bài** (dự án đã ghi phần truy hồi và phép thử 55 claim ở `docs/research/2026-12-23/04_he_thong_thang_giai.md`; phần dưới là phần đọc thêm)

- "How Robust Are Automated Fact-Checking Systems?" Accuracy / macro-F1 trên ClimateCheck. Chỉ đọc claim: TF-IDF + hồi quy logistic 60.2 / 59.5, DistilRoBERTa 61.7 / 60.5, Longformer 61.8 / 60.7. LLM có bằng chứng BM25: Llama-3.1-8B 28.2 / 28.1, 70B 34.5 / 32.0. Hệ AVeriTeC: SANCTUARY 37.0 / 31.5, AIC CTU 39.7 / 28.7. Đoán ngẫu nhiên 34.9 / 32.8. [ACL 2026.emnlp-main.1915](https://aclanthology.org/2026.emnlp-main.1915/), bản đầu [arXiv 2608.25934](https://arxiv.org/abs/2608.25934) **[T]**
- Table 6 gọi là phép so "khớp hoàn toàn" (cùng mô hình, cùng prompt): thêm bằng chứng làm accuracy trên ClimateCheck giảm 24.4 điểm (8B) và 19.4 điểm (70B). Thay bằng chứng truy hồi bằng gold thì tăng 14–15 điểm. **[T]**
- Claude Opus 4.8 trên 55 claim, accuracy / macro-F1: chỉ claim 69.1 / 60.3, truy hồi 60.0 / 59.6, gold 70.9 / 63.1. Macro-F1 của hai điều kiện đầu gần như bằng nhau. **[T]**
- Bài ghi 3,199 "claim" ClimateCheck, chia 2,559 / 320 / 320, và nói đã bỏ claim trùng bằng so khớp chuỗi. Bài tổng kết ClimateCheck 2026 chỉ ghi 958 claim khác nhau ([2026.nslp-1.6](https://aclanthology.org/2026.nslp-1.6/), dự án đã có). **[T]**

**Mã công khai của bài** ([github.com/aidausmanova/FCBench](https://github.com/aidausmanova/FCBench), bản `8316e13`, 2026-08-27) **[M]**

- Mỗi dòng dữ liệu ClimateCheck là một cặp claim–abstract; mã có chú thích "Multiple rows can share the same claim_id".
- Tập chấm là `dev.pkl`, vì `test.pkl` không có nhãn. Lượt **chỉ đọc claim** chấm trên **mọi dòng** của tập này (`src/utils/builder.py`). Lượt LLM **có bằng chứng** chấm trên bản đã bỏ trùng, **mỗi claim một dòng, giữ nhãn đầu tiên** (`src/experiment_retrieval.py`, được `src/experiment_llm.py` gọi).
- Khi không đọc được đầu ra của LLM, mã trả về "Refuted".
- `src/utils/make_splits.py` tách train thành train/eval **theo claim**, nhưng chép nguyên `dev.pkl`. Không có mã nào cho biết `dev.pkl` được tạo ra sao.

**Công trình khác**

- DFKI tại ClimateCheck 2026: số ở mục 2. [ACL 2026.nslp-1.25](https://aclanthology.org/2026.nslp-1.25/) **[T]**

### Inferences

- **[SL] Phép so Table 6 không khớp dòng.** Theo mã, hai vế được chấm trên hai tập khác cỡ và khác cách lấy nhãn. ClimateCheck gán nhãn cho từng cặp, không cho claim, nên "nhãn đầu tiên của claim" cũng không phải nhãn đúng của một claim kèm năm abstract.
- **[SL] `dev.pkl` nhiều khả năng được chia theo cặp, không theo claim.** Không mở dữ liệu, chỉ so kích thước tệp dự đoán (có bằng chứng chia cho chỉ claim): 0.688 (8B) và 0.705 (70B). Nếu giữ lại 20% theo cặp, tỷ lệ claim trên dòng kỳ vọng là 0.712 (khoảng 95% mô phỏng 0.688–0.737); nếu chia theo claim thì là 0.258. Khi đó khoảng 76–95% số dòng chấm có một cặp cùng claim nằm trong tập huấn luyện, tùy bản `train.pkl` lúc chạy.
- **[SL] Chỉ cần nhớ nhãn của claim là đạt mức họ báo.** Trên train 2026, quy tắc "lặp lại nhãn phổ biến nhất của các cặp khác cùng claim", không dùng mô hình nào, đạt accuracy 0.650 và macro-F1 0.608. Các mô hình chỉ đọc claim của bài đạt 60.2–61.8 và 59.5–60.7.
- **[SL] Hai bảng trong bài không khớp.** Lấy trung bình F1 ba lớp ở Table 13: BM25 + 70B được 49.9, trong khi Table 4 ghi 32.0. Các dòng chỉ đọc claim thì khớp trong 2.2 điểm. Theo Table 13, 70B có bằng chứng (49.9) lại hơn 70B chỉ đọc claim (44.8).
- **[SL]** Người phản biện biết bài này sẽ hỏi dự án có tín hiệu tắt từ claim hay không. KC1 trả lời được câu đó trên dữ liệu của chính dự án và gần như không tốn gì. Một tác giả của bài thuộc nhóm tổ chức ClimateCheck, nên nếu nhắc trong paper thì viết trung tính, và nên hỏi tác giả trước.

### Gaps

- Hai suy luận về `dev.pkl` chưa được tác giả xác nhận, và mã công khai có thể khác bản dùng để ra các bảng trong bài. Tôi **cố ý không mở** `cleaned_datasets/climatecheck/*` và `experiment_results/climatecheck/*`, vì theo mã, các tệp này chứa claim tiếng Anh gốc và nhãn.
- **Cảnh báo cho cả nhóm:** không `git clone` repo FCBench về máy hoặc Kaggle của dự án. `docs/competition.md` ghi luật cấm dùng claim tiếng Anh gốc.

---

## 8. Thí nghiệm đề xuất

### Cơ sở số liệu

**Sửa hết một loại lỗi thì được bao nhiêu.** **[SL]** Cấu hình chính `final_full` (T2 e2e .5559 AR / .5648 DE), chỉ tính lỗi trong top 10. Đếm từ dự đoán OOF đã lưu (`outputs/submissions-cc27-v5.12.0-E4-20261226T210230152232Z/oof_gold-*.parquet`), không chạy mô hình. Cùng cách đếm cho ra đúng e2e và bảng lỗi đã có của `final` ([analysis_poolE4_final.md](../../paper/analysis_poolE4_final.md)).

| Sửa hết loại lỗi | AR: T2 e2e (tăng) | DE: T2 e2e (tăng) |
|---|---|---|
| S đổi chỗ với R | .5818 (+.0260) | .5996 (+.0348) |
| NEI bị đoán R | .5838 (+.0279) | .5929 (+.0281) |
| NEI bị đoán S | .5849 (+.0291) | .5987 (+.0339) |
| NEI bị đoán S hoặc R | .6121 (+.0562) | .6259 (+.0611) |
| S hoặc R bị đoán NEI | .5872 (+.0313) | .5967 (+.0319) |
| Tất cả | .6734 (+.1176) | .6974 (+.1326) |

**Mức nhỏ nhất còn đo được.** Nửa bề rộng CI của các phép so Task 2 đã chạy là 0.004–0.008. Một ý tưởng vì vậy phải sửa khoảng 13–26% số lỗi S/R, hoặc 4–9% số lỗi giữa NEI và S/R, mới tách khỏi 0.

**Hướng S/R gần như do claim quyết định.** **[SL]** Đếm trên nhãn train, một ngôn ngữ, 3,023 cặp, 780 claim. Trong 780 claim, 450 chỉ có S (kèm NEI), 153 chỉ có R, 122 chỉ có NEI, 55 có cả S lẫn R.

| Các cặp có nhãn **khác** của cùng claim | Số cặp | S | R | NEI |
|---|---:|---:|---:|---:|
| Có S, không có R | 1,781 | .656 | **.023** | .321 |
| Có R, không có S | 604 | **.036** | .535 | .429 |
| Có cả S và R | 189 | .471 | .175 | .354 |
| Chỉ có NEI | 345 | .238 | .128 | .635 |
| Không còn cặp nào | 104 | .356 | .096 | .548 |

`stack` hiện tại chỉ có feature của từng cặp, nên chưa dùng thông tin này. Bảng dùng nhãn thật; khi suy luận chỉ có điểm của mô hình, nên lợi ích thực sẽ nhỏ hơn.

### Danh sách, theo thứ tự ưu tiên

Các thí nghiệm đang chờ hoặc vừa đăng ký (V23 `ab_*`, V24 `full_seed`, V25 `src_*`) chỉ đo Task 1; mọi đề xuất dưới đây là Task 2 nên không trùng. Mã dùng tiền tố `KC` để không lẫn với tên pool `E0`–`E5`. Thời gian trên laptop tính từ tốc độ đã đo (4–5 cặp/giây với Qwen3.5-9B Q4), là ước lượng.

**KC1. Mốc chỉ đọc claim** (giá trị cho paper, vài phút CPU)

- *Thay đổi:* TF-IDF + hồi quy logistic chỉ đọc claim, đoán nhãn từng cặp. Chạy với hai cách chia: fold theo claim của dự án, và chia ngẫu nhiên 80/20 theo cặp.
- *Dùng lại:* nhãn train, fold, bản dịch của dự án. Không dùng dữ liệu của FCBench.
- *Kỳ vọng:* chia theo cặp cho macro-F1 gần .60, vì chỉ lặp nhãn cùng claim đã được .608; chia theo claim thấp hơn nhiều.
- *Bác bỏ khi:* chia theo cặp không cao hơn rõ so với chia theo claim; khi đó cách giải thích bằng rò rỉ ở mục 7 là sai. Nếu fold theo claim vẫn đạt từ khoảng .55 thì tín hiệu tắt từ claim là thật và phải công khai.
- *Phục vụ:* L8, L12, mục "Phải công khai trong paper", và câu trả lời cho người phản biện biết bài EMNLP.

**KC2. Hai bản dịch làm hai nhóm feature** (CPU cho phần train)

- *Thay đổi:* đưa cả `q9c` (prompt có bản dịch Claude) và `q9` (bản NLLB) vào `stack`, cùng mô hình 9B. `t2_local.py` chưa từng đo tổ hợp này.
- *Dùng lại:* `outputs/llm_gate/t2/q9.jsonl` và `q9c.jsonl`, mỗi tệp đủ 6,046 cặp.
- *Kỳ vọng:* 0 đến +0.003. Đổi bản dịch từng cho +0.0045 [+0.0001, +0.0092], nhưng thêm điểm thứ hai của cùng mô hình chỉ cho +0.0002.
- *Chi phí:* vài phút CPU. Nếu đạt, chấm thêm `q9` cho 3,520 cặp top 10 test, khoảng 12–15 phút laptop.
- *Bác bỏ khi:* CI 95% của Δ T2 e2e trung bình chứa 0.
- *Phục vụ:* L31, và chỗ trống ở mục 4 (chưa ai kết hợp nhiều bản dịch cho bước kiểm chứng). Kết quả âm vẫn dùng được.

**KC3. Ngữ cảnh mức claim** (đề xuất chính)

- *Thay đổi:* thêm trung bình và giá trị lớn nhất của P(S), P(R), P(NEI) trên **các abstract khác** trong top 10 của cùng claim. Chỉ dùng điểm mô hình, không dùng nhãn.
- *Bước 0, miễn phí:* trong các lỗi S/R trên cặp có nhãn, đếm xem điểm trung bình của các cặp khác cùng claim chỉ đúng hướng bao nhiêu lần. **Dừng nếu dưới một nửa.** Làm được ngay từ tệp OOF ở trên và `q9c.jsonl`. Tôi cố ý chưa đếm, để nhóm kịp đăng ký trước ngưỡng.
- *Dùng lại:* `q9c.jsonl`; `q9c_test.jsonl` đã phủ top 10 test. Có thể thử trước bằng điểm NLI top 30 trong cache Kaggle của `E4`, không cần chấm thêm.
- *Kỳ vọng:* trần +.026 AR / +.035 DE. Lý do: khi các cặp khác của claim có S mà không có R, chỉ 2.3% cặp là R. Lý do ngược lại: nếu mô hình hiểu sai cả claim (mỉa mai, dịch sai) thì mọi abstract sai cùng hướng, và feature này củng cố lỗi.
- *Chi phí:* chấm thêm khoảng 13,000 cặp top 10 train chưa có nhãn, 44–54 phút laptop.
- *Bác bỏ khi:* bước 0 không qua, hoặc CI chứa 0.
- *Phục vụ:* L8, L12, V3. Phải công khai rằng đây là prior mức claim, dựa vào đặc điểm của cách gán nhãn ClimateCheck.

**KC4. Câu hỏi "đủ để kết luận chưa" tách riêng**

- *Thay đổi:* prompt "Abstract này có báo kết quả đủ để kết luận đúng claim này, theo hướng nào cũng được, không? Có/Không". Chấm cả hai thứ tự đáp án rồi lấy trung bình, vì 9B lệch mạnh về đáp án cuối. Đưa P(Có) vào `stack`, không dùng làm bộ lọc.
- *Dùng lại:* mã chấm và claim, bản dịch của `t2_local.py`.
- *Kỳ vọng:* trần khoảng +.087 AR / +.093 DE, nhưng mức với tới được thấp hơn nhiều vì nhãn NEI mơ hồ (mục 1). Ủng hộ: Sufficient Context, QMUL khi bằng chứng tốt, decision sink. Chống: QMUL đảo chiều khi truy hồi yếu, `q9v` chỉ +0.0017, trùng thông tin với P(NEI).
- *Cổng:* AUC phân biệt S/R với NEI trong top 10 phải hơn 1 − P(NEI) của `q9c`, CI của hiệu nằm trên 0.
- *Chi phí:* chạy cổng trước trên 2,572 cặp có nhãn trong top 10 (`final_full`), 17–21 phút laptop. Qua cổng mới chấm đủ 9,566 cặp × 2 thứ tự, tổng 64–80 phút.
- *Bác bỏ khi:* không qua cổng, hoặc CI của Δ e2e chứa 0.
- *Phục vụ:* L14, L31.

**KC5. Viết lý do ngắn rồi mới đọc xác suất nhãn** (thử nhỏ, giá trị cho paper)

- *Thay đổi:* Qwen3.5-9B viết tối đa 150 token lý do, sau đó mới đọc xác suất A/B/C. So ghép cặp với `q9c` trên cùng 400 cặp trong top 10 (100 S, 100 R, 200 NEI, chia đều hai ngôn ngữ).
- *Dùng lại:* `q9c.jsonl` làm mốc.
- *Kỳ vọng:* chưa rõ chiều. Ủng hộ: DFKI và EFC trên chính ClimateCheck, JevBench. Chống: MLDR, lỗi suy luận của Med-V1, DeclineCraft. Với 400 cặp chỉ phát hiện được khác biệt khoảng 4–5 điểm.
- *Chi phí:* tối đa 60,000 token sinh ra. Repo **chưa có tốc độ sinh**, nên đo trên 50 cặp đầu rồi mới quyết. Bản đủ 9,566 cặp tốn tới khoảng 1.4 triệu token.
- *Bác bỏ khi:* Δ macro-F1 ≤ 0, hoặc recall NEI giảm.
- *Phục vụ:* L31, và chỗ trống ở mục 2 mà không bài 2026 nào lấp.

**KC6. NLI đọc ngược chiều**

- *Thay đổi:* thêm điểm `nli0` với claim là premise, abstract là hypothesis. `nliFT` chỉ làm được nếu còn giữ trọng số theo fold (chưa kiểm tra).
- *Kỳ vọng:* nhỏ. Ủng hộ: DeBERTa-v3-base 67.8 → 75.5 khi dùng hai chiều. Chống: số đó là nhị phân, và `stack` đã có sáu điểm liên quan cùng điểm LLM.
- *Chi phí:* khoảng 5 phút trên 2×T4 cho 9,566 cặp (tốc độ NLI đã đo 34 cặp/giây).
- *Bác bỏ khi:* CI chứa 0.
- *Phục vụ:* L4.

**KC7. Claim và claim phủ định**

- *Thay đổi:* LLM đóng viết phủ định tiếng Anh cho 1,912 bản dịch claim, kiểm tay 50 câu. Chấm lại abstract với claim phủ định, thêm P(S|¬c), P(R|¬c) và hiệu với điểm gốc.
- *Kỳ vọng:* thấp, trần khoảng +.028 ở cả hai ngôn ngữ cho lỗi NEI → R. Có thể là điểm mới. Chống: complement consistency và PCC ở mục 3.
- *Chi phí:* 9,566 cặp, 32–40 phút laptop, cộng lượt gọi LLM đóng (phải công khai).
- *Bác bỏ khi:* AUC phân biệt R với NEI không hơn P(R|c), hoặc CI chứa 0.
- *Phục vụ:* L14, L31.

**KC8. Hiệu chỉnh thứ tự nhãn trên điểm đã lưu** (chỉ để định vị paper)

- *Thay đổi:* so PriDe, batch calibration, trung bình 3 thứ tự vòng và trung bình đủ 6 thứ tự trên ba mô hình đã chấm.
- *Dùng lại:* cache 6 thứ tự `o4_*`, `o9_*`, `oL_*` (thứ tự còn thiếu nằm trong `q4c`, `q9c`, `q9p`), 3,054 cặp. Chỉ cần CPU.
- *Kỳ vọng:* không tăng e2e. Cho biết cách rẻ nhất có đủ thay 6 thứ tự hay không.
- *Bác bỏ khi:* không cách rẻ nào tới gần mức của 6 thứ tự ở cả ba mô hình.
- *Phục vụ:* phần báo số zero-shot của L31.

### Trình tự và quy tắc

- **Làm trước, chỉ CPU:** KC1, KC2, bước 0 của KC3, KC8. Có kết quả trong một ngày.
- **Làm tiếp nếu qua cổng:** KC3 rồi KC4, tổng khoảng 2 giờ laptop. Phải xong trước khi khóa hệ thống ngày 2027-01-04. Không cần quota Kaggle.
- **Để sau hạn hệ thống, chỉ phục vụ paper (hạn 2027-01-11):** KC5, KC6, KC7.
- **Đăng ký trước** một phép so chính là KC3. Các phép còn lại hiệu chỉnh nhiều phép so hoặc ghi rõ là mô tả. Mọi lựa chọn dựa trên OOF, không dựa trên điểm Codabench.

### Không đề xuất

| Ý tưởng | Lý do |
|---|---|
| Tách claim thành mệnh đề | Claim ngắn; hai bài cho thấy tách làm giảm kết quả (2606.24627, 2411.02400) |
| Chọn câu bằng chứng trước | AmbiFC không thấy lợi; ClimateCheck không có nhãn mức câu |
| Lọc cứng "đủ chưa" rồi mới gán S/R | QMUL đảo chiều khi truy hồi yếu |
| Tạo thêm NEI khó nhân tạo | Đã có 1,173 cặp NEI thật mỗi ngôn ngữ từ truy hồi |
| Lấy mẫu lại theo lớp, chỉnh ngưỡng theo lớp | HNR-DAC không giúp; `t2_dec` +0.0027 không tách khỏi 0 |
| Rerank theo lập trường, thêm điểm LLM vào rerank | Task 1 coi S và R như nhau; `llm_rel` không đạt cổng (V15) |
| Contextual calibration | Làm giảm MNLI, QNLI; không giúp Llama-2 |

---

## 9. Mức đọc từng bài

| Mức | Bài |
|---|---|
| **[T]** gần trọn bài | 2104.11572 (QMUL-SDS), 2608.07204 (HNR-DAC), 2609.22774 (NLPCC, hệ thứ hai), 2026.emnlp-main.1915 = 2608.25934 (cộng mã nguồn **[M]**), 2026.nslp-1.25 (DFKI) |
| **[P]** NEI và mức đủ | 2605.26663 = 2026.findings-emnlp.796 (NEI-CAP), 2204.02007 (SufficientFacts), 2411.06037 (Sufficient Context), 2612.16699 (Decision sink), 2502.05793 (RefNLI), 2104.00640 (AmbiFC), 2605.27710 (DeepSciVerify), 2610.28340 (DeclineCraft), 2410.23850 (AVeriTeC 2024) |
| **[P]** kiểm chứng khoa học | 2603.05308 (Med-V1), 2026.bionlp-1.57, 2608.01409 (CARE-XAI), 2604.01652 (ThinknCheck), 2611.27722, 2612.17597 (EfficientJev), 2612.00409, 2610.20634 (Jev-as-a-Judge), 2606.24627 (Warrant Gap), 2411.02400 (Decomposition Dilemmas), 2610.40906 (ProClaim), 2204.12164 (CoVERT), 2026.nslp-1.6 (tổng kết ClimateCheck 2026; dự án đã có, ở đây chỉ dùng số claim và κ) |
| **[P]** Refutes và phủ định | 2602.18693, 2610.32874 (complement consistency), 2412.16100 (logical consistency), 2601.02574 (PCC), 2026.aacl-long.24 (Ask Twice), 2305.13186 (SCITAB) |
| **[P]** đa ngữ | 2611.18623 (EuroVerdict mở rộng), 2310.16278 (XFEVER), 2611.10802 (Jev tiếng Ả Rập), 2409.11404 (AraDiCE), 2509.25138, 2609.09349 (SWORD), 2509.26415 (tiếng Telugu; chỉ nhãn đúng/sai, không dùng được) |
| **[P]** thứ tự nhãn | 2309.03882 (PriDe), 2611.14413 (Bits or permutations), 2611.40896 (Rotation), 2025.findings-acl.52 = 2406.15981 (Serial Position), 2506.14092 (Fragile), 2507.13949 (Exploiting Primacy), 2026.acl-long.1621 (PA-GRPO), 2405.02743 (Label bias), 2309.17249 (Batch Calibration), 2102.09690 (Contextual calibration), 2610.00831 (AnyJev) |
| **[P]** tín hiệu cho xếp hạng | 2608.28283, 2026.emnlp-main.44 (CoBiT) |
| **[A]** chỉ abstract | 2503.18526 (SciClaims, thêm một dòng bảng), 2605.00119 (ArabCulture-Dialogue) |
| **[S]** không trích | preprints.org 202609.1026 (trang chặn truy cập tự động) |

Dự án đã có trước ngày này, nay đọc sâu hơn: 2602.18693, 2608.28283, 2608.25934, 2026.emnlp-main.44, 2026.nslp-1.25, và 2606.12854 (bản arXiv của 2026.bionlp-1.57). `2411.02400` và `2509.25138` cũng được trích trong ghi chú 04 và 01 cùng ngày.

`docs/paper/references.bib` **chưa được cập nhật**; cần thêm mục cho bài nào được chọn trích.

---

## 10. Giới hạn

- Phần lớn bài ở mức **[P]**. Trước khi trích trong paper, mở lại đúng bảng được nêu.
- Rất ít bài báo khoảng tin cậy. Các mức chênh nhỏ ở mục 1–3 không nên viết như kết luận chắc.
- Phần lớn benchmark là tiếng Anh, y sinh, claim do chuyên gia viết. Mức chuyển sang claim mạng xã hội về khí hậu bằng tiếng Đức và Levant là chưa biết.
- Các số **[SL]** ở mục 7 và 8 là phép đếm trên nhãn train và trên dự đoán OOF đã lưu, cộng số học. Không huấn luyện hay chấm mô hình nào để viết ghi chú này.
- Bảng "sửa hết" là trần lý thuyết, không phải dự báo. Mức gốc của nó tính trên train theo OOF, và cấu hình `final_full` được chọn trên chính các claim này.
- So với bản đầu của file này trong ngày, đã sửa: nhận định rằng tiếng Đức "gần như không mất gì" khi giữ nguyên (nguồn không ủng hộ), cách tóm tắt 2509.25138 (thiếu phần tiếng Đức tăng), và lập luận rò rỉ ở mục 7 (nay dựa trên mã nguồn).
