# Kiểm chứng bằng chứng cho claim khoa học: tài liệu 2022–2026 và thí nghiệm đề xuất

> Ngày: 2026-12-27. Phạm vi: quyết định một abstract ủng hộ (S), bác bỏ (R) hay không đủ để kết luận (NEI) về một claim; trọng tâm là lỗi NEI, lớp Refutes, claim không phải tiếng Anh và LLM gán nhãn.
> Đã đối chiếu trùng lặp với `docs/research/*` và `docs/paper/references.bib`. Bài nào dự án đã biết thì ghi rõ phần đọc thêm.

**Mức đọc**, ghi ở cuối mỗi gạch đầu dòng:

- **[T]** đọc gần trọn bài. **[P]** đọc một phần: abstract, phần kết quả và bảng được trích. **[A]** chỉ đọc abstract.
- **[S]** chỉ thấy trong kết quả tìm kiếm, chưa mở bài. Không dùng để trích trong paper.
- **[SL]** là phép tính hoặc suy luận của người viết ghi chú này, không phải số của bài báo.

Chữ viết tắt: `e2e` là macro-F1 Task 2 chấm end-to-end; "sufficiency" là câu hỏi "bằng chứng đã đủ để kết luận chưa".

---

## 1. Phát hiện "cùng chủ đề nhưng không đủ để kết luận" bằng cách nào, và được bao nhiêu?

### Takeaway

Mô hình chỉ nhận ra loại NEI khó này khi dữ liệu huấn luyện có đúng loại đó; NEI ngẫu nhiên hoặc NEI rỗng không dạy được gì. Tách riêng câu hỏi "đủ chưa" có lợi khi bằng chứng tốt nhưng gây hại khi truy hồi yếu, và mức tăng ở nhãn ba lớp nhỏ hơn nhiều so với mức tăng ở câu hỏi đủ/không đủ.

### Cited Findings

**Cách tạo NEI quyết định mô hình học được gì**

- NEI-CAP, SciFact, 54 cặp NEI khó do người kiểm. DeBERTa học với NEI rỗng đạt NEI-F1 1.000 trên cùng loại nhưng 0.000 trên NEI khó. Recall NEI khó theo loại NEI lúc huấn luyện: abstract BM25 gần đúng 0.691; câu cùng bài nhưng không phải bằng chứng 0.679; ngẫu nhiên 0.216; rỗng 0.000. Trộn nhiều loại khó đạt 0.770, trộn cân bằng mọi loại đạt 0.915. [arXiv 2605.26663](https://arxiv.org/abs/2605.26663), bản xuất bản [2026.findings-emnlp.796](https://aclanthology.org/2026.findings-emnlp.796/) **[P]**
- Cùng bài, Qwen2.5-7B đọc xác suất nhãn, chưa huấn luyện: macro-F1 0.725, F1 S/R/NEI 0.818/0.532/0.824. LoRA trên 831 mẫu, 5 seed: NEI-F1 trên NEI khó 0.793 → 0.834 ± 0.008 (trộn loại khó), F1 Refutes 0.532 → 0.784. Trộn cân bằng: 0.817 và 0.795. **Mặt trái:** recall trên 54 cặp NEI do người kiểm giảm từ 0.963 xuống 0.900 và 0.856, vì bản chưa huấn luyện đoán NEI quá nhiều. **[P]**
- Cùng bài: ngay cả encoder học với NEI khó vẫn gán nhầm NEI thành Refutes 16.7–24.7% số cặp. **[P]**
- HNR-DAC, NLPCC 2026 Task 10 (nhãn Supported / Overstate / Topical Match / Irrelevant). Học bộ phân loại trên đoạn văn **do truy hồi trả về** thay cho đoạn gold: macro-F1 79.89 → 96.44, riêng Topical Match 74.00 → 93.33. LLM zero-shot gần như không nhận ra Topical Match: F1 6.45 (DeepSeek-V4-Pro), 3.57 (GPT-4o-mini), 0.00 (GPT-5.4). Lấy mẫu lại theo lớp không giúp (95.82 so với 95.79). Dev 217 mẫu, một seed. [arXiv 2608.07204](https://arxiv.org/abs/2608.07204) **[T]**
- RefNLI, 1,143 cặp claim–câu truy hồi (905 neutral, 66 contradiction, 37 entailment, 135 mơ hồ). Mô hình NLI học trên năm bộ dữ liệu chuẩn đoán contradiction với precision 15.8% và recall 92.4%; entailment precision 25.8%, recall 89.2%. Gemini Ultra 8-shot đỡ hơn nhưng vẫn sai nhiều: contradiction precision 36.8%, recall 59.1%. Nguyên nhân bài nêu: dữ liệu NLI giả định premise và hypothesis nói về cùng một ngữ cảnh. Bỏ khỏi tập huấn luyện các cặp ít trùng từ (Jaccard ≤ 0.15) chỉ đưa precision contradiction lên 20.3%. [arXiv 2502.05793](https://arxiv.org/abs/2502.05793) **[P]**

**Huấn luyện để biết "thiếu bằng chứng"**

- SufficientFacts: xóa bớt thành phần câu hoặc cả câu khỏi bằng chứng rồi học tương phản hoặc thêm mẫu phản thực, 3 seed. Macro-F1 ở câu hỏi đủ/không đủ: FEVER RoBERTa 59.1 → 69.6, HoVer BERT 58.2 → 75.0, VitaminC BERT 58.5 → 72.9. **Trên nhãn veracity gốc, mức tăng nhỏ hơn nhiều:** 88.69 → 89.23, 80.75 → 81.87, 82.26 → 83.56. Abstract ghi tối đa +17.8 và +2.6, thân bài ghi +17.2 và +3.6, nên nêu số trong bảng khi trích. [arXiv 2204.02007](https://arxiv.org/abs/2204.02007) **[P]**

**Hai bước (đủ chưa, rồi ủng hộ hay bác bỏ) so với một bước**

- QMUL-SDS, SciFact dev, RoBERTa-large. Khi có bằng chứng gold: accuracy 81.93 → 85.98, macro-F1 80.19 → 84.69, số CONTRADICT đúng 47 → 53 trên 71. Với bộ truy hồi tốt của họ: F1 62.50 → 64.52. **Với bộ truy hồi yếu, kết quả đảo chiều: 52.06 → 47.52.** Một lần chạy, không có khoảng tin cậy. [arXiv 2104.11572](https://arxiv.org/abs/2104.11572) **[T]**
- Sufficient Context (ICLR 2025): nhãn "đủ/không đủ" nhị phân được đưa cùng độ tự tin của mô hình vào **một hồi quy logistic**, giống cấu trúc `stack` của dự án. Độ chính xác khi được phép bỏ qua câu khó tăng hơn 10% ở vùng chính xác cao nhất (Gemma 27B, HotpotQA) và hơn 5% ở độ phủ gần 70% (Gemini 1.5 Pro). **Mặt trái:** trên Musique, hệ số của feature này bằng 0. Mô hình entailment (TRUE-NLI) chỉ đạt accuracy 82.6% khi đoán "đủ", so với 93.0% của Gemini 1.5 Pro 1-shot, nên NLI không thay được câu hỏi "đủ chưa". [arXiv 2411.06037](https://arxiv.org/abs/2411.06037) **[P]**
- Decision sink: ba mô hình quyết định, 11 bộ dữ liệu. Khi bỏ bằng chứng, accuracy giảm từ 77–84% xuống 48–50% nhưng tỷ lệ trả lời tự tin chỉ giảm từ 78–91% xuống 66–79%. Thêm lựa chọn "tài liệu không đủ để quyết định" đưa tỷ lệ sai-mà-tự-tin từ 33–39% xuống 2–4%, còn accuracy giữa các đáp án gốc gần như không đổi. Người chấm cũng nhầm 9 trong 28 ngữ cảnh đủ thành không đủ. [arXiv 2612.16699](https://arxiv.org/abs/2612.16699) **[P]**

**Bộ dữ liệu có mơ hồ thật**

- AmbiFC: 37.2% mẫu mơ hồ có nhãn chung là neutral dù vẫn chứa câu ủng hộ hoặc bác bỏ. Chọn câu bằng chứng rồi mới phân loại không hơn đọc cả đoạn (accuracy 94.0–94.1 so với 94.1–94.4). Học với phân bố nhãn mềm tăng độ khớp trên phần mơ hồ từ 0.642 lên 0.751. [arXiv 2104.00640](https://arxiv.org/abs/2104.00640) **[P]**
- DeepSciVerify, SCitance, chỉ dùng abstract, zero-shot, 565 cặp. Recall NEI: GPT-4 74%, GPT-5.4 81%, Claude Sonnet 4.6 56%, Gemini 2.5 Flash 61%. NEI bị nhầm thành Supports 16–34%, thành Contradicts 2–9%. Mô hình nhận NEI tốt nhất lại bỏ mất nhiều Supports nhất (33% S → NEI). [arXiv 2605.27710](https://arxiv.org/abs/2605.27710) **[P]**

### Inferences

- **[SL]** Hai loại lỗi NEI của dự án có hai nguồn khác nhau. NEI → S giống lỗi "Topical Match". NEI → R (23.2% AR, 20.0% DE) giống "false contradiction" của RefNLI: abstract nói về nơi, thời kỳ hoặc đối tượng khác, nên khác claim mà không bác bỏ claim. Tỷ lệ này nằm cùng khoảng 16.7–24.7% của NEI-CAP dù mô hình và dữ liệu khác nhau.
- **[SL]** Dự án đã có sẵn đúng loại NEI khó: 1,173 cặp NEI gold mỗi ngôn ngữ là abstract do truy hồi trả về. Vì vậy phần lớn lợi ích của "dùng NEI khó" có lẽ đã nằm trong `nliFT`. Tạo thêm NEI nhân tạo có ưu tiên thấp.
- **[SL]** Bộ truy hồi ở đây yếu (T1 0.42–0.46), nên kết quả đảo chiều của QMUL là cảnh báo trực tiếp với bản hai bước cứng. Dạng an toàn hơn là đưa câu hỏi "đủ chưa" thành feature của `stack`, để hồi quy tự đặt trọng số.

### Gaps

- Chưa tìm thấy bài 2025–2026 nào báo riêng recall của NEI khó trên HealthVer, CoVERT hoặc SciFact-Open với LLM.
- NEI-CAP chỉ làm đầy đủ trên SciFact; FEVER và HoVer chỉ là phép đối chứng nhỏ, không có người kiểm.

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
- EfficientJev, Qwen3.5-9B trên JevBench (2–6 lựa chọn): giải mã có suy luận 96.55, đọc xác suất một lượt 82.41, trung bình hoán vị vòng 80.34. [arXiv 2612.17597](https://arxiv.org/abs/2612.17597), Table 19 **[P]**. Nhãn hàng trong bản văn bản của PDF bị lệch một dòng; đã căn lại theo thứ tự 12 benchmark.

**Viết lý do: bằng chứng chống**

- Cùng bài EfficientJev: tính trên toàn bộ benchmark, đọc xác suất có hoán vị bằng hoặc hơn giải mã có suy luận ở 13 trên 16 mô hình, nhanh hơn 8.5–156 lần. Với chính Qwen3.5-9B trên MLDR (4 lựa chọn): giải mã 89.96, một lượt 96.55, trung bình hoán vị vòng 97.90. **[P]**
- Med-V1: trong các lỗi thật, lỗi suy luận (22 và 20 trên 100) nhiều gấp đôi lỗi kiến thức (10 và 9). Dạng điển hình: các bước mạch lạc nhưng kết luận trái với bằng chứng vừa nêu. **[P]**
- Reasoning cho lập luận khoa học, mô hình 1B, SciFact chỉ hai lớp S/R trên câu bằng chứng: SFT có CoT F1 60.72, không CoT 60.21; sau RL, có CoT 43.16, không CoT 57.32. Tác giả kết luận tác vụ này ít phụ thuộc CoT. [arXiv 2611.27722](https://arxiv.org/abs/2611.27722) **[P]**

**Tách claim và chọn bằng chứng**

- Warrant Gap, nhãn nhị phân. Tách theo khuôn 5W1H cứng làm FEVER giảm 23.6 điểm (Qwen3-4B) và 27.6 điểm (Gemma2-9B). Trên SciFact, trực tiếp / 5W1H / 5W1H rồi chấm lại theo cả claim: Qwen3-4B 69.7 / 71.3 / 75.5; Llama3.1-8B 67.6 / 56.4 / 56.9; Gemma2-9B 76.1 / 68.6 / 77.7. Tách mệnh đề nguyên tử trên SciFact: Qwen3-4B 72.3, Gemma2-9B 73.9, tức một mô hình tăng, một mô hình giảm. [arXiv 2606.24627](https://arxiv.org/abs/2606.24627) **[P]**
- Decomposition Dilemmas, WICE mức câu, MiniCheck-7B: không tách 80.01, có tách 74.74 / 76.81 / 71.11 balanced accuracy. Với claim đơn giản, càng tách nhiều càng kém. [arXiv 2411.02400](https://arxiv.org/abs/2411.02400) **[P]**
- ProClaim, 200 claim đồng thuận khoa học, chỉ S/R. Rút từ bài báo ra các mệnh đề đã gán lập trường (bằng Qwen3.5-9B) rồi mới kết luận đạt độ khớp 0.77, so với 0.65 khi đọc abstract và 0.70 khi đọc toàn văn (p = 0.024). Đây là kết luận từ **nhiều bài**, không phải nhãn từng cặp. [arXiv 2610.40906](https://arxiv.org/abs/2610.40906) **[P]**
- SciClaims: Phi-3 Small zero-shot đạt F1 0.6525 trên SciFact. [arXiv 2503.18526](https://arxiv.org/abs/2503.18526) **[A]** cộng một dòng Table 2

### Inferences

- **[SL]** Bằng chứng mạnh nhất cho việc viết lý do lại nằm trên dữ liệu ClimateCheck và ở đúng cỡ 12–14B: DFKI 2026 ở trên và EFC 2025 mà dự án đã ghi (Qwen3-14B 0.716 có suy luận, 0.597 không). Cả hai so với **sinh** nhãn ngay, không so với **đọc xác suất** nhãn như dự án đang làm, nên chưa trả lời đúng câu hỏi của ta. Đây là lỗ hổng đo được với chi phí vừa phải (mục 8, E5).
- **[SL]** Claim của dự án là câu ngắn, giống nhóm "độ phức tạp 1", nên tách mệnh đề nhiều khả năng gây hại. Không đề xuất.

### Gaps

- Không tìm thấy phép so 2026 nào trên cùng mô hình, cùng dữ liệu ba lớp có NEI, giữa viết lý do và đọc xác suất nhãn, kèm F1 theo lớp.
- CoVERT (300 tweet, [arXiv 2204.12164](https://arxiv.org/abs/2204.12164)) **[S]**: không tìm thấy kết quả LLM 2025–2026 có báo NEI.

---

## 3. Điều gì cải thiện phát hiện Refutes?

### Takeaway

Không tìm thấy bài nào chấm claim và phủ định của claim trên cùng abstract rồi dùng hiệu làm feature. Bằng chứng gần nhất không ủng hộ mạnh: hai xác suất thường mâu thuẫn, và lấy trung bình để sửa mâu thuẫn không làm mô hình đúng hơn một cách ổn định.

### Cited Findings

**Phủ định claim**

- 2602.18693 (dự án đã biết; phần mới là bảng số). Claim phủ định dùng để **truy hồi thêm bằng chứng**, không phải để chấm lại cùng abstract. SciFact, macro-F1, nguồn PubMed: Llama-70B 0.584 → 0.605, 405B 0.576 → 0.599, Phi-4 0.578 → 0.579, Qwen2.5 0.573 → 0.591, Mistral 0.566 → 0.585. Với nguồn Google có mô hình tăng (Llama-70B 0.530 → 0.573), có mô hình giảm (Phi-4 0.574 → 0.568, Qwen 0.565 → 0.563). Không kiểm định. [arXiv 2602.18693](https://arxiv.org/abs/2602.18693) **[P]**
- Complement consistency: sáu mô hình 3–8B ở 4 bit, có Qwen3-4B, Qwen3-8B, Llama-3.1-8B. P(c) + P(¬c) trung bình 1.18 trên 2,304 trạng thái. Trên 48 claim AVeriTeC, độ lệch tuyệt đối trung bình 0.326, gấp 2.0–10.4 lần độ lệch khi chỉ diễn đạt lại claim. Claim đúng bị đẩy lên (độ lệch có dấu 0.349), claim sai lệch cả hai phía (0.025). **Lấy trung bình với bản phủ định sửa được tính nhất quán nhưng không tăng độ chính xác một cách đáng tin.** Nhãn nhị phân, không có NEI, xác suất do mô hình tự nói ra. [arXiv 2610.32874](https://arxiv.org/abs/2610.32874) **[P]**
- Logical consistency (ICLR 2025): tinh chỉnh trên cặp p / ¬p tăng cả accuracy lẫn nhất quán, ví dụ Llama2-7B 0.87 → 0.97 và 0.76 → 0.94 trên sự kiện Freebase. Nhị phân, không có NEI. [arXiv 2412.16100](https://arxiv.org/abs/2412.16100) **[P]**
- PCC: hiệu log xác suất giữa "đúng" và "sai", cộng mức mâu thuẫn giữa hai lý do viết dưới hai giả định. F1 lớp sai trên SciFact: GPT-4o 0.62 so với 0.58 của hệ tốt nhì; **GPT-4o-mini 0.55 so với 0.57, tức thua.** [arXiv 2601.02574](https://arxiv.org/abs/2601.02574) **[P]**

**Đổi chiều cặp thay vì phủ định claim**

- Ask Twice (AACL 2026), AttributionBench ngoài miền, nhãn nhị phân, zero-shot. Chấm cả hai chiều (abstract → claim và claim → abstract) rồi cộng có trọng số. DeBERTa-v3-base NLI: chiều chuẩn 67.8, chiều ngược 59.7, hai chiều **75.5** macro-F1. Cả tám mô hình NLI tăng 3.5–7.8 điểm so với chiều tốt nhất của chính nó. **Mặt trái:** với cross-encoder đã học độ liên quan (MiniLM MS MARCO tinh chỉnh), mức tăng chỉ 0.1; và thêm xác suất contradiction hoặc neutral vào tổ hợp không giúp gì. [ACL 2026.aacl-long.24](https://aclanthology.org/2026.aacl-long.24/) **[P]**

**Dữ liệu huấn luyện và lỗi còn lại**

- NEI-CAP: thêm NEI khó vào huấn luyện cũng tăng F1 Refutes (0.645 với NEI rỗng, 0.784–0.795 với NEI khó). [arXiv 2605.26663](https://arxiv.org/abs/2605.26663) **[P]**
- ThinknCheck: trên SciFact, 32.8% lỗi là phủ định hoặc thời gian, 41.4% là quá thận trọng. [arXiv 2604.01652](https://arxiv.org/abs/2604.01652) **[P]**
- Một bản thảo trên preprints.org lập luận rằng một lượt NLI không cho tín hiệu contradiction độc lập với entailment vì ba xác suất cộng lại bằng 1. Trang chặn truy cập tự động nên chưa đọc: preprints.org/manuscript/202609.1026 **[S]**

### Inferences

- **[SL]** F1 Refutes của dự án (0.476 AR, 0.491 DE) bị chặn trước hết bởi truy hồi: chỉ 44.8% và 48.6% cặp R vào được top 10. Trong top 10, recall R đã là 86.6% và 83.6%. Phần còn lại là precision, chủ yếu do NEI → R. Vì vậy "giúp mô hình nhận ra Refutes" không phải chỗ nghẽn; "giúp mô hình không gọi NEI là Refutes" mới là chỗ nghẽn.
- **[SL]** Ý tưởng hiệu (c, ¬c) có thể là điểm mới, nhưng kỳ vọng nên thấp. Lý do hợp lý nhất để thử: với NEI, cả P(R|c) và P(R|¬c) đều có thể cao vì mô hình bám vào khác biệt ngữ cảnh; với R thật thì chỉ một bên cao.

### Gaps

- Không có bài nào đo (c, ¬c) với nhãn ba lớp có NEI trên bằng chứng cố định. Đã tìm bằng hai cách diễn đạt khác nhau, không ra.

---

## 4. Claim không phải tiếng Anh: giữ bản gốc, dùng bản dịch, hay kết hợp?

### Takeaway

Dịch sang tiếng Anh có lợi rõ cho ngôn ngữ ít tài nguyên, còn tiếng Đức gần như không mất gì khi giữ nguyên. Phương ngữ Levant làm mô hình mất 4–6 điểm ở đọc hiểu so với tiếng Ả Rập chuẩn; chưa có benchmark kiểm chứng claim nào cho phương ngữ này.

### Cited Findings

- EuroVerdict, 190 claim mỗi ngôn ngữ, bằng chứng gold, chỉ chấm trên claim bị bác bỏ. Llama-3.1-8B: EN 80.00, DE 70.53, EL 24.74, RO 17.89. Qwen2.5-7B: 58.42, 63.68, 46.84, 34.21. Dịch claim sang tiếng Anh: Llama RO lên 50.53, EL lên 64.21; Qwen RO lên 42.63, EL lên 51.05. Dịch không lấp hết khoảng cách. Thước đo chỉ là "tỷ lệ đoán Refuted", nên lẫn với thiên lệch đoán Refuted. [arXiv 2611.18623](https://arxiv.org/abs/2611.18623) **[P]**
- XFEVER: XLM-R-large học tiếng Anh đạt 89.5 trên EN và 82.0–87.3 trên năm ngôn ngữ khác. Bản dịch người và bản dịch máy cho kết quả như nhau (83.4 so với 83.7, 600 cặp). Không có tiếng Đức hay tiếng Ả Rập. [arXiv 2310.16278](https://arxiv.org/abs/2310.16278) **[P]**
- Jev trên tiếng Ả Rập, hiệu phương ngữ trừ MSA trên cùng câu, Bắc Levant. Đọc hiểu Belebele: Gemma-4-31B −4.44 [−6.43, −2.45], Jais-2-8B −6.11 [−8.95, −3.31], Jev 1.14.0 −4.89 [−6.65, −3.11]. Phân loại chủ đề SIB-200: Gemma −0.80 [−2.10, +0.51], tức không tách khỏi 0. Mức mất tùy tác vụ. [arXiv 2611.10802](https://arxiv.org/abs/2611.10802) **[P]**
- AraDiCE, Belebele MSA / Levant / tiếng Anh: Llama 3 0.49 / 0.42 / 0.87; Jais 0.57 / 0.49 / 0.80. Khoảng cách tới tiếng Anh lớn hơn nhiều khoảng cách giữa MSA và phương ngữ. Mô hình đời cũ. [arXiv 2409.11404](https://arxiv.org/abs/2409.11404) **[P]**
- 2509.25138: sáu LLM mở, 20 ngôn ngữ, ghép claim. Viết **lời hướng dẫn** bằng ngôn ngữ đích thường làm giảm kết quả; tiếng Ả Rập được nêu là ngoại lệ. [arXiv 2509.25138](https://arxiv.org/abs/2509.25138) **[P]**
- SWORD: mô hình bác bỏ câu sai kém nhất quán giữa các ngôn ngữ; chênh tới 28 điểm phần trăm giữa nhóm ngôn ngữ Tây Âu và Đông Á. Không có bằng chứng kèm theo, nên đo kiến thức sẵn có chứ không đo kiểm chứng. [arXiv 2609.09349](https://arxiv.org/abs/2609.09349) **[P]**
- ArabCulture-Dialogue: phương ngữ kém MSA ở cả ba tác vụ. [arXiv 2605.00119](https://arxiv.org/abs/2605.00119) **[A]**

### Inferences

- **[SL]** Prompt hiện tại đưa cả claim gốc lẫn bản dịch tiếng Anh, tức đã theo hướng được bằng chứng ủng hộ. Phần còn có thể tăng nằm ở tiếng Levant hơn là tiếng Đức. Điều này khớp với L31, khi đổi bản dịch NLLB sang bản tốt hơn đã giúp Task 2.

### Gaps

- Không tìm thấy bài nào kết hợp **nhiều bản dịch của một claim** cho bước kiểm chứng (chỉ có cho truy hồi).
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
- NEI-CAP: Llama-3.1-8B đổi NEI-F1 tới 0.222 khi đổi thứ tự nhãn, Qwen2.5-7B chỉ 0.032. Đây là số gần nhất với tình huống của dự án: ba nhãn S/R/NEI trên SciFact. [arXiv 2605.26663](https://arxiv.org/abs/2605.26663) **[P]**

**Cách sửa và mức được**

- Rotation Is Not Enough, MMLU-Pro 6 lựa chọn, 500 câu. Accuracy và tỷ lệ đổi đáp án của Qwen3.5-9B: một thứ tự 59.4 / 34.5; PriDe 60.0 / 34.1; vòng 63.9 / 16.9; Williams 64.0 / 11.1. Llama-3.1-8B: 38.9 / 56.8; 42.4 / 47.1; 47.6 / 28.1; 49.6 / 20.2. [arXiv 2611.40896](https://arxiv.org/abs/2611.40896) **[P]**
- Batch Calibration (ICLR 2024), PaLM 2-S: MNLI 68.52 → 75.12, ANLI-R3 42.53 → 55.75, trung bình 13 bộ 66.20 → 74.41, không tốn thêm lượt gọi. Contextual calibration trên cùng mô hình lại làm **giảm** MNLI còn 60.07 và QNLI từ 81.20 còn 56.86. [arXiv 2309.17249](https://arxiv.org/abs/2309.17249) **[P]**
- Label bias, 279 tác vụ, 10 LLM: contextual calibration không giúp Llama-2 và có thể gây hại cho mô hình đã tinh chỉnh theo chỉ dẫn. [arXiv 2405.02743](https://arxiv.org/abs/2405.02743) **[P]**
- Contextual calibration gốc: [arXiv 2102.09690](https://arxiv.org/abs/2102.09690) **[P]**. PA-GRPO huấn luyện tính nhất quán theo hoán vị: [ACL 2026.acl-long.1621](https://aclanthology.org/2026.acl-long.1621/) **[P]**
- EfficientJev: chỉ lấy trung bình hai thứ tự xuôi và ngược có thể kém trung bình vòng tới 16.44%. [arXiv 2612.17597](https://arxiv.org/abs/2612.17597) **[P]**

### Inferences

- **[SL]** So sánh trong paper nên viết: "hướng lệch khác nhau giữa ba mô hình, đúng như các báo cáo trước (PriDe; Bits or permutations)". Ba mô hình của dự án khác nhau cả ở mức lượng tử hóa (Q8_0 và Q4_K_M), nên **không** được quy sự khác nhau cho cỡ hay họ mô hình.
- **[SL]** Dịch chuyển log xác suất theo từng lớp là phép cộng hằng số, mà hệ số chặn của hồi quy logistic trong `stack` đã hấp thụ. Vì thế các phép hiệu chỉnh loại này khó tăng e2e, khớp với kết quả +0.0002 khi thêm thứ tự thứ hai vào `stack`.

### Gaps

- AnyJev ([arXiv 2610.00831](https://arxiv.org/abs/2610.00831)) **[S]** chưa đọc.

---

## 6. Dùng tín hiệu kiểm chứng để cải thiện xếp hạng: khi nào có ích?

### Takeaway

Không tìm thấy bài nào đo recall ở ngưỡng nhỏ khi thêm xác suất NLI hoặc lập trường làm feature rerank. Các bài gần nhất cho thấy ép mô hình theo lập trường làm hỏng độ đúng chủ đề.

### Cited Findings

- 2608.28283 (dự án mới có abstract; nay đọc mục 3–6). Embedding bỏ qua lập trường: Qwen3-Embedding-8B sai lập trường 39.7%, Qwen3-Reranker-8B gần như không sửa được (38.5%). Đặt reranker sau bộ truy hồi đã học lập trường làm Precision@R giảm 0.95 → 0.645. Học lập trường làm tỷ lệ kết quả đúng phe nhưng lạc chủ đề tăng 5.6% → 12.9%; trộn BM25 kéo lại được một phần (0.690 → 0.723 trên ArgTumour) nhưng làm tăng lỗi lập trường. [arXiv 2608.28283](https://arxiv.org/abs/2608.28283) **[P]**
- CoBiT (dự án mới có abstract), 707 cặp claim–phản claim. Reranker nghiêng về tài liệu ủng hộ: 0.75–0.77 ở OpenScholar và SciRAG, 0.50 ở ScholarQA (0.50 là không lệch). [ACL 2026.emnlp-main.44](https://aclanthology.org/2026.emnlp-main.44/) **[P]**

### Inferences

- **[SL]** Task 1 coi S và R như nhau, nên reranker không phân biệt lập trường không phải là vấn đề. Chỉ tín hiệu P(S) + P(R) so với NEI mới có lý do giúp, và đó là hướng `llm_rel` đã xếp hàng (V15). L4 cho thấy NLI tinh chỉnh không giúp Task 1.
- **[SL]** Nếu reranker nghiêng về tài liệu ủng hộ như CoBiT báo, cặp R sẽ bị đẩy xuống. Số của dự án cùng chiều nhưng nhỏ: 44.8% cặp R so với 51.2% cặp S vào top 10 ở AR. Phân biệt được nguyên nhân cần so trong cùng claim, mà chỉ 55 claim có cả S lẫn R.

### Gaps

- Không có số nào về recall@2 hoặc recall@5 khi thêm feature lập trường.

---

## 7. Có công trình 2026 mới nào dùng nhãn ClimateCheck không?

### Takeaway

Có một bài mới (EMNLP 2026) kết luận mô hình chỉ đọc claim thắng mô hình đọc bằng chứng trên ClimateCheck. Kết luận này chưa vững vì cách chia tập nhiều khả năng để lọt cùng một claim vào cả train lẫn test.

### Cited Findings

- "How Robust Are Automated Fact-Checking Systems?" Accuracy / macro-F1 trên ClimateCheck. Chỉ đọc claim: TF-IDF + hồi quy logistic 60.2 / 59.5, DistilRoBERTa 61.7 / 60.5, Longformer 61.8 / 60.7. LLM có bằng chứng BM25: Llama-3.1-8B 28.2 / 28.1, 70B 34.5 / 32.0. Hệ AVeriTeC: SANCTUARY 37.0 / 31.5, AIC CTU 39.7 / 28.7. Đoán ngẫu nhiên 34.9 / 32.8. [ACL 2026.emnlp-main.1915](https://aclanthology.org/2026.emnlp-main.1915/), bản đầu [arXiv 2608.25934](https://arxiv.org/abs/2608.25934) **[T]**
- Cùng bài: thay bằng chứng truy hồi bằng bằng chứng gold tăng 14–15 điểm accuracy trên ClimateCheck. Claude Opus 4.8 trên 55 claim: chỉ claim 69.1 / 60.3, truy hồi 60.0 / 59.6, gold 70.9 / 63.1. Trùng từ claim–bằng chứng thấp nhất trong bốn bộ (Jaccard 0.047). Mô hình hay đoán NEI khi abstract ủng hộ về nghĩa nhưng không trùng từ. **[T]**
- DFKI tại ClimateCheck 2026: số ở mục 2. [ACL 2026.nslp-1.25](https://aclanthology.org/2026.nslp-1.25/) **[T]**

### Inferences

- **[SL] Nghi ngờ rò rỉ.** Bài đếm 3,199 "claim" ClimateCheck, chia 2,559 / 320 / 320. Bài tổng kết 2026 ghi 958 claim khác nhau. Con số 3,199 đúng bằng 3,023 cặp train cộng 176 claim test. Vậy đơn vị chia nhiều khả năng là cặp chứ không phải claim, và cùng một claim nằm ở cả hai phía. Mô hình chỉ đọc claim được lợi nhất từ kiểu rò rỉ này.
- **[SL] Bảng không khớp nhau.** Lấy trung bình F1 ba lớp ở Table 13 của bài: BM25 + 70B được 49.9, trong khi Table 4 ghi macro-F1 32.0. Các dòng chỉ đọc claim thì khớp trong 2.2 điểm. Theo Table 13, 70B có bằng chứng (49.9) lại hơn 70B chỉ đọc claim (44.8). Không nên trích câu "bằng chứng gây hại trên ClimateCheck" mà không kèm lưu ý này.
- **[SL]** Người phản biện biết bài này sẽ hỏi dự án có tín hiệu tắt từ claim hay không. Phép đo claim-only với fold chia theo claim trả lời được câu đó và gần như không tốn gì (mục 8, E2a).

### Gaps

- Chưa kiểm được mã chia tập của bài EMNLP, nên phần rò rỉ vẫn là suy luận.
