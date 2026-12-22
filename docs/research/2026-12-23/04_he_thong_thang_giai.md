# Rerank và fusion trong các hệ thắng shared task 2024–2026: ablation cho thấy gì, chuyển sang ClimateCheck 2027 được gì

*Ghi ngày 2026-12-23. Quy ước: bullet có link là [source]; [repo] = số nội bộ; [inference] = suy luận của người viết. "Đọc code/PDF" = đọc bản gốc, không qua tóm tắt tìm kiếm. Chênh lệch viết theo điểm tuyệt đối (0,01 = 1 điểm phần trăm). Không mở hay tải tập claim nào của cuộc thi; một số paper có in vài claim ví dụ, không chép lại.*

*So với ghi chú cũ, mỗi điểm liên quan được gắn **Xác nhận / Sửa / Bổ sung**.*

## 1. ClimateCheck 2025 và 2026: các đội đầu bảng rerank và fusion thế nào, mỗi thành phần đóng góp bao nhiêu?

### Takeaway

Hai đội thắng đều dùng BM25 sâu → RRF của 5 cross-encoder (CE) đã fine-tune, và **không đội nào công bố ablation "ensemble so với một model"**. Điểm mới quan trọng nhất: code của đội thắng 2026 huấn luyện reranker với **cặp NEI là positive**, trái với ghi chú cũ và trái với cấu hình của ta.

### Cited Findings

**ClimateSense (hạng nhất 2026)**

- **Sửa.** Đọc code `03_hard_negative_mining.py`: vòng lặp lấy `pos_text = row["abstract"]` trên mọi dòng của `df_train`, không lọc nhãn, nên Supports, Refutes và NEI đều thành positive; mọi abstract đã chấm bị loại khỏi hard negative. Ghi chú 2026-12-11/01 viết "mọi đội top dùng NEI hoặc hard negative làm negative"; với đội này, vế NEI là sai. [Code ClimateSense](https://github.com/climatesense-project/climatesense-climatecheck2026)
- **Sửa.** Validation lúc train reranker chia ngẫu nhiên theo *triplet*, nên cùng một claim có thể ở cả train và validation; không phải tách 15% claim như ghi chú cũ. "Random negative" cũng lấy từ các abstract đã chấm trong train, không lấy từ corpus. [Code ClimateSense](https://github.com/climatesense-project/climatesense-climatecheck2026)
- Cấu hình trong code: BM25 top 5.000; hard negative là abstract chưa chấm trong top 1.000 của bge-reranker-large; 10 random + 5 hard mỗi cặp; MarginRankingLoss, lr 1e-5, 1 epoch; mỗi CE giữ top 500; `RRF_K=6`. [Code ClimateSense](https://github.com/climatesense-project/climatesense-climatecheck2026)
- Kết quả test: R@2 0,221, R@5 0,443, B-pref 0,489, điểm 0,466; baseline 0,213/0,403/0,459/0,431. Paper không có ablation ensemble so với đơn lẻ, và tự nhận 4/5 model có chung nền. [ClimateSense 2026](https://aclanthology.org/2026.nslp-1.7/)

**Ant Bridge (hạng nhất 2025)**

- **Xác nhận.** BM25 5.000 → 5 CE → biến thể RRF. Paper nói ensemble và hard negative có ích nhưng **không có số ablation**; k của RRF không được nêu. Tác giả viết rằng họ "failed to identify a practical method" để dùng LLM ở Subtask I. [Ant Bridge 2025](https://aclanthology.org/2025.sdp-1.25/)
- **Bổ sung.** Repo `cklcklcklckl/climatecheck_1st_solution` trả 404 khi mở tháng 12/2026, nên k và cách họ xử lý NEI hiện không kiểm chứng được. [Link repo](https://github.com/cklcklcklckl/climatecheck_1st_solution)

**akiepura_jlam (2025): hệ ClimateCheck duy nhất có ablation LLM listwise**

- RankGPT với GPT-4.1 trên top 20, trộn với điểm CE theo α (α = trọng số CE). Điểm: α=0 (chỉ LLM) 0,4236; 0,2 → 0,4288; **0,4 → 0,4386**; 0,6 → 0,4169; 0,8 → 0,3918; 1,0 (chỉ CE) → 0,3920. [akiepura_jlam 2025](https://aclanthology.org/2025.sdp-1.28/)
- Prompt xếp theo mức "evidentiary", không phân biệt ủng hộ hay bác bỏ; few-shot 0,4387 so với zero-shot 0,4334. [akiepura_jlam 2025](https://aclanthology.org/2025.sdp-1.28/)
- Thêm nhánh retrieval khi đã có CE lãi ít: BM25+Dense+CE 0,3889; SPLADE+Dense+CE 0,3811; BM25+SPLADE+CE 0,3815; cả ba + CE 0,3920 (nhánh thứ ba chỉ +0,003 đến +0,011). [akiepura_jlam 2025](https://aclanthology.org/2025.sdp-1.28/)
- CE của họ dùng positive = S/R, negative = chỉ lấy trong tập NEI, tức ngược với ClimateSense. [Code akiepura](https://github.com/annamkiepura/ClimateCheck)
- **Sửa (hạ độ tin).** Mọi giá trị trong bảng recall theo độ sâu của họ (ghi chú cũ dùng R@600 = 0,958 để biện minh cho pool sâu) là bội đúng của 1/120, và không khớp mẫu số 176 claim hay 1.015 cặp. Nhiều khả năng bảng tính trên một tập con nhỏ mà paper không nêu [inference từ phép kiểm số học]. [akiepura_jlam 2025](https://aclanthology.org/2025.sdp-1.28/)

**Paper mới sau tổng quan trước**

- Đánh giá chéo benchmark (08/2026): hệ mạnh ở AVeriTeC sụp trên corpus ClimateCheck. R@5/10/20: SANCTUARY 0,116/0,177/0,260; AIC CTU 0,102/0,117/0,123; TF-IDF 0,080/0,125/0,207; BM25 0,065/0,120/0,180. Họ dùng split riêng, không so được với leaderboard. [Cross-benchmark 2026](https://arxiv.org/abs/2608.25934)
- Cùng paper, verifier Claude Opus 4.8 trên 55 claim: iterative agent đạt accuracy 56,4, thấp hơn claim-only 69,1 và gold evidence 70,9. Retrieval kiểu agent không giúp. [Cross-benchmark 2026](https://arxiv.org/abs/2608.25934)

### Inferences

- [inference] Reranker của đội thắng 2026 học "đã được chấm" (judged) so với chưa chấm, không học "là bằng chứng" so với NEI. Điều này hợp với L22 của ta: 67% khoảng cách còn lại do abstract chưa chấm đứng trên S/R [repo], và với scheme A (NEI = 1) nhỉnh hơn scheme C [repo].
- [repo] Code v3 đã có công tắc `FT_POSITIVE = "judged"`, nhưng cả 64 bản ghi cấu hình tìm thấy trong `outputs/` và `docs/` đều là `"SR"`; không thấy kết quả nào cho `"judged"`. **Sửa** khuyến nghị "NEI làm hard negative" ở 2026-12-11/03: đó không phải lựa chọn của đội thắng 2026 và nên được đo, không nên mặc định.
- [inference] Không suy ra được NEI-positive là *nguyên nhân* thắng, vì họ không ablation. B-pref có thể chịu thiệt nếu NEI bị tính là judged non-relevant; phải đo cả T1 lẫn B-pref.
- [inference] Mức +0,047 của LLM listwise là lạc quan: điểm α tốt nhất (0,4386) trùng điểm test chính thức, nghĩa là α có vẻ được chọn theo kết quả test. Con số không phụ thuộc α là LLM thuần: **+0,032** trên CE cỡ MiniLM.

### Gaps

- Không biết ensemble 5 CE lãi bao nhiêu so với CE tốt nhất, ở cả 2025 và 2026.
- Không tìm thấy paper mới nào về ClimateCheck xuyên ngôn ngữ (chỉ tìm một lượt có mở rộng). Phương pháp của đội dẫn đầu 2027: chưa biết, không đoán.
- Số của EFC và AlexUNLP trong ghi chú cũ không được kiểm lại chi tiết ở lượt này.

## 2. Các task tương tự: rerank sâu bao nhiêu, model nào, fine-tune hay zero-shot, fusion gì, ablation ra sao?

### Takeaway

Yếu tố lặp lại nhiều nhất là **reranker nền LLM cỡ lớn (4B–8B trở lên)**, thường đủ tốt ở zero-shot; CE nhỏ zero-shot thường lãi khoảng 0 hoặc âm. Fine-tune reranker cho kết quả trái chiều. Độ sâu từ 100 đến 500 còn lãi nhẹ, sau đó bão hoà.

### Cited Findings

**CheckThat! 2026 Task 1: post EN/DE/FR → paper tiếng Anh, 10k tài liệu, MRR@5, 37 đội.** Gần ta nhất về dạng xuyên ngôn ngữ. Bảng điểm test: [Overview](https://ceur-ws.org/Vol-4283/paper51.pdf). Các số còn lại lấy từ paper từng đội; "dev" là trung bình ba ngôn ngữ nếu không ghi khác.

| Hạng | Đội | Test avg (DE) | Độ sâu và reranker | Fusion | Delta chính |
|---|---|---|---|---|---|
| 1 | [Claim2Source](https://arxiv.org/abs/2607.04043) | 0,763 (0,715) | top 100, Qwen3-Reranker-8B zero-shot, prompt riêng; LLM chọn 1 trong top 10 | Không trộn điểm | dev 0,639 → 0,742 (+rerank) → 0,765 (+LLM) |
| 2 | [Outsider](https://ceur-ws.org/Vol-4283/paper70.pdf) | 0,758 (0,723) | **chỉ top 5**, Qwen3-VL-Reranker-8B fine-tune listwise | Không | EN 0,758 → 0,784; DE 0,690 → 0,712 |
| 3 | [Boyes Boys](https://ceur-ws.org/Vol-4283/paper69.pdf) | 0,746 (0,707) | 200 (DE), 100 (EN, FR), Qwen3-Reranker-8B zero-shot | Random Forest ở *retrieval* | dev 0,669 → 0,746 |
| 4 | [CheckMate](https://ceur-ws.org/Vol-4283/paper75.pdf) | 0,719 (0,686) | top 10, 3 reranker fine-tune | log-prob có trọng số theo ngôn ngữ | tốt nhất đơn 0,7435 → 0,757 |
| 5 | [RETRIX](https://ceur-ws.org/Vol-4283/paper56.pdf) | 0,711 (0,681) | rất sâu, Nemotron-1B LoRA | dense/sparse/ColBERT có trọng số | xem độ sâu bên dưới |

- **Cỡ và loại reranker** (cùng pool, dev, zero-shot): Qwen3-8B 0,738; Nemotron-1.7B 0,693; Jina-v3 0,663; Qwen3-0.6B 0,633; bge-v2-m3 **0,530**; không rerank 0,639. [Claim2Source](https://arxiv.org/abs/2607.04043)
- Sau fine-tune (EN dev): 8B 0,782; VL-8B 0,784; **4B 0,777**; 0.6B 0,751, thấp hơn retriever đã fine-tune (0,758). [Outsider](https://ceur-ws.org/Vol-4283/paper70.pdf)
- **Độ sâu** (Nemotron FT, EN): @100 0,6847; @500 0,7010; @1000 0,7018. Fine-tune lãi +0,014 so với zero-shot trên test (cùng @100), còn đi sâu tới @2000 lãi +0,020. [RETRIX](https://ceur-ws.org/Vol-4283/paper56.pdf)
- Với Qwen3-8B, DE @50/100/200: 0,7009/0,7044/0,7061; context 2048 so với 8192 không khác. [Boyes Boys](https://ceur-ws.org/Vol-4283/paper69.pdf)
- Với CE bge-v2-m3 fine-tune, sâu hơn có thể **hại**: k=20/50/100 → 0,630/0,655/0,641. [BoPC](https://ceur-ws.org/Vol-4283/paper74.pdf)
- Fine-tune reranker làm **mọi** ngôn ngữ kém đi ở một đội (DE 0,629 → 0,594 ở cấu hình tốt nhất). [PEI](https://ceur-ws.org/Vol-4283/paper93.pdf)
- LLM thường làm pointwise: Qwen2.5-14B-Instruct zero-shot chấm 0–10 trên top 50 sau RRF: test 0,558 → 0,644 (**+0,086**); bge-v2-m3 zero-shot trên cùng pool: 0,542 (−0,016). Chi phí 11 giờ trên 2×A40 cho 6.076 query × 50. [SciClaimSeekers](https://arxiv.org/abs/2607.24803)

**CheckThat! 2025 Task 4b (tweet → CORD-19)**

- Cùng một pool, dev: không rerank 67,6; mxbai-large-v2 66,8; bge-large 67,5; **bge-v2-gemma 76,0; minicpm 76,0**. CE nhỏ không giúp, CE nền LLM +8,5 điểm. [Deep Retrieval](https://arxiv.org/abs/2505.23250)
- AIRwaves (hạng 2) fine-tune E5-large rồi chỉ rerank top 5 bằng SciBERT: test 0,617 → 0,683. [AIRwaves](https://arxiv.org/abs/2509.19509)

**SemEval-2025 Task 7 (post → fact-check, S@10)**

- Một hệ một tầng (embedding fine-tune, **không rerank**) đứng thứ ba ở track crosslingual (0,8245). Overview nói bằng chứng cho việc thêm tầng rerank hay voting là chưa kết luận được. [Overview](https://arxiv.org/abs/2505.10740)
- TIFIN: reranker thông thường làm giảm 0,032–0,127; Qwen2.5-72B trên top 50 + RRF lãi +0,017 trên embedding đã fine-tune. [TIFIN](https://arxiv.org/abs/2504.16627)
- QUST: fine-tune bge-v2-m3 0,728 → 0,926, nhưng v2-gemma zero-shot đã 0,916 → 0,937. [QUST_NLP](https://arxiv.org/abs/2506.17272)

**BioASQ (nhiều tài liệu đúng mỗi câu hỏi, gần metric của ta hơn)**

- 13b, BIT.UA: BM25 → nhiều PubMedBERT/BioLinkBERT fine-tune → RRF, dẫn đầu 3/4 batch (sơ bộ). Tập model nhỏ và mới hơn thắng mega-ensemble ở batch 2–4 (batch 4: MAP 18,01 so với 16,2). Cắt độ sâu 1000 → 100 ảnh hưởng "negligible". [BIT.UA 2025](https://ceur-ws.org/Vol-4038/paper_22.pdf)
- 14b, dictycite: RRF → top 2.000 qua bge zero-shot → **RRF lần hai, rerank 0,8 + thứ hạng retrieval 0,2**, tốt nhất trên cả hai tập dev; gemma > m3 > MiniLM; cắt abstract còn 200 token gây hại; viết lại query cho reranker không giúp. Paper chỉ có hình, không có bảng số. [dictycite 2026](https://ceur-ws.org/Vol-4283/paper49.pdf)
- 14b, UAmsterdam: DeBERTa-v3 CE top 100, MAP 22,3 → 29,9 zero-shot; fine-tune toàn bộ dữ liệu 26,1 (kém đi), chỉ dữ liệu gần đây 30,1. [UAmsterdam 2026](https://ceur-ws.org/Vol-4283/paper9.pdf)

**TREC**

- RAGTIME 2025 MLIR (tin tức Ả Rập/Trung/Nga/Anh, nDCG@20): nhánh đơn tốt nhất 0,535; RRF 3 nhánh 0,602; + Qwen3-Reranker-8B 0,650; trộn thêm jina-reranker-m0 **0,661** (run tốt nhất). [RAGTIME overview](https://trec.nist.gov/pubs/trec34/papers/Overview_ragtime.pdf)
- RAG 2025: cũng nhóm đó, RRF 0,646 → thêm Qwen3-Reranker-8B 0,624 → thêm jina 0,538: rerank **hại**. Run của ban tổ chức: RRF 0,601 → RankQwen3-32B listwise 0,646. [TREC RAG 2025](https://arxiv.org/abs/2603.09891)

### Inferences

- [inference] Nơi reranker lãi lớn là nơi tầng trước yếu; trên retriever đã fine-tune mạnh chỉ còn +0,02 đến +0,03. Ta ở trường hợp sau: LTR đã có Qwen3-4B và BGE fine-tune, khớp với L2, L3, L16 [repo], trong đó mức lãi riêng lớn nhưng vào ensemble còn khoảng +0,004.
- [inference] Đi từ Qwen3-4B lên 8B có vẻ không đáng: Outsider chỉ thấy khoảng +0,005 đến +0,007 sau fine-tune.
- **Chuyển được:** pointwise LLM cỡ 14B trở lên trên pool nông; trộn điểm rerank với thứ hạng trước đó; giữ đủ abstract, không cắt ngắn; độ sâu vừa phải.
- **Không chuyển được:** embedder 27B, rerank chỉ top 5, tín hiệu tác giả/venue, bge-v2-m3 zero-shot làm reranker chính, và độ lớn delta MRR@5.
- [inference] Khác biệt cốt lõi: CheckThat và SemEval là tìm *một* tài liệu đã biết, nhãn gần đủ. Ta có nhiều abstract đúng và nhãn thiếu, nên reranker tốt hơn về ngữ nghĩa có thể đẩy abstract chưa chấm lên mà T1 không tăng.

### Gaps

- PINGAN và PALI (SemEval, hai hạng đầu) và hạng nhất CheckThat 2025 không có paper để đối chiếu.
- BioGen 2025: [overview](https://arxiv.org/abs/2603.21582) không có ablation rerank dùng được. Chưa đọc paper hệ thắng TREC RAG 2025 (UTokyo).
- Tên và dòng kết quả của bảng BioASQ 14b bị lệch khi trích PDF, nên không trích số ở đây.
- Không tìm thấy shared task kiểu SciFact mới, và không thấy task nào đúng dạng claim khoa học tiếng Ả Rập → abstract tiếng Anh.

## 3. Người thắng dùng learned fusion, RRF hay một reranker fine-tune? Tầng LLM listwise cuối thêm bao nhiêu?

### Takeaway

Cả ba đều từng thắng, nhưng không thấy hệ thắng nào trộn nhiều điểm rerank bằng LightGBM/LambdaMART. Learned fusion hơn RRF rõ khi các nhánh chênh nhau nhiều, và gần như hết lợi thế sau một reranker mạnh. Tầng LLM cuối dao động từ **−0,008 đến +0,08**, lãi càng nhỏ khi reranker đứng trước càng mạnh.

### Cited Findings

**Learned fusion so với RRF**

- Thí nghiệm sạch nhất (dev avg): dense đơn 0,663; RRF BM25+dense **0,596**; Random Forest 0,669. Sau Qwen3-Reranker-8B: dense 0,7416; RRF 0,7388; RF 0,7459. Lợi thế của RF so với RRF giảm từ +0,073 còn **+0,007**. [Boyes Boys](https://ceur-ws.org/Vol-4283/paper69.pdf)
- Trộn 3 reranker bằng trọng số tối ưu trên dev: +0,013 so với model đơn tốt nhất trên dev. [CheckMate](https://ceur-ws.org/Vol-4283/paper75.pdf)
- Voting 6 reranker trọng số dev: crosslingual 80,3 → 84,1 trên dev, test 79,3. [QUST_NLP](https://arxiv.org/abs/2506.17272)
- RRF chỉ +2,2 điểm trên dense, trong khi reranker nền LLM thêm phần lớn mức lãi (76,5 so với 69,4). [Deep Retrieval](https://arxiv.org/abs/2505.23250)
- NeuCLIR 2024: khi đã có GPT-4 rerank, chỉ PLAID 0,676/0,592/0,650 (fas/rus/zho) gần bằng fusion rất nhiều run 0,690/0,585/0,664. [HLTCOE NeuCLIR](https://arxiv.org/abs/2510.00143)

**Tầng LLM cuối: mức lãi so với hệ ngay trước nó**

| Hệ | LLM và kiểu | Reranker đứng trước | Delta | Tập |
|---|---|---|---|---|
| [BoPC](https://ceur-ws.org/Vol-4283/paper74.pdf) | Qwen3.5-4B, chọn trong top 10 | bge-v2-m3 FT | **−0,008** | dev |
| [PEI](https://ceur-ws.org/Vol-4283/paper93.pdf) | listwise trên tóm tắt; khoảng 29% output lỗi parse | thay jina-v3 | thấp hơn CE | dev |
| [TIFIN](https://arxiv.org/abs/2504.16627) | Qwen2.5-72B, top 50 + RRF | embedding FT | +0,017 | dev |
| [Claim2Source](https://arxiv.org/abs/2607.04043) | Gemma-4-31B / Kimi-K2.6, chọn 1 trong 10 | Qwen3-8B | +0,013 / +0,023 (DE +0,033) | dev |
| [akiepura](https://aclanthology.org/2025.sdp-1.28/) | GPT-4.1, top 20 | MiniLM CE | +0,032 (thuần); +0,047 (trộn α) | test |
| [MeVer](https://ceur-ws.org/Vol-4283/paper55.pdf) | GPT-5.5, chỉ khi retriever và reranker bất đồng | jina FT | +0,046 đến +0,062 | dev |
| [TREC RAG](https://arxiv.org/abs/2603.09891) | RankQwen3-32B listwise | RRF | +0,045 | test |
| [HLTCOE](https://arxiv.org/abs/2510.00143) | GPT-4, top 30 | mT5 | +0,071 đến +0,080 | test |
| [MG](https://ceur-ws.org/Vol-4283/paper71.pdf) | DeepSeek, top 10, prompt song ngữ | bge-v2-m3 FT | +0,081 (DE +0,095) | dev |

- Ngược lại, ở RAGTIME Llama-3.3-70B listwise (0,624) kém Qwen3-Reranker-8B pointwise (0,650). [RAGTIME overview](https://trec.nist.gov/pubs/trec34/papers/Overview_ragtime.pdf)
- Kiểu prompt (DE, tập con bất đồng, Hit@1): trước 0,407; chọn trực tiếp 0,523; RankGPT listwise 0,488; pairwise 0,442. [MeVer](https://ceur-ws.org/Vol-4283/paper55.pdf)

### Inferences

- **Xác nhận L1** [repo] (LTR hơn RRF) và kết luận "đổi cách gộp không giúp" ở 2026-12-22/03: bằng chứng ngoài nói learned fusion nên giữ, nhưng nó không phải chỗ còn nhiều dư địa.
- **Bổ sung** cho đề xuất LLM listwise cũ (Đ5c, chưa đo trong repo): đây là thành phần có bằng chứng ngoài mạnh nhất mà ta chưa có. Kỳ vọng thực tế trên ensemble đã có Qwen3-4B là **+0,01 đến +0,03**, không phải +0,047 hay +0,08.
- [inference] LLM cỡ 4B không đáng thử ở tầng này. Mức an toàn theo bảng là từ 14B (pointwise) hoặc khoảng 30B trở lên (listwise). Đưa điểm hoặc thứ hạng LLM vào LTR như một feature, hoặc trộn α, và xếp cả top 20–30.
- "Chọn 1 rồi đẩy lên đầu" hợp với MRR@5, không hợp với R@10 nhiều đáp án của ta.
- [inference] Chi phí: test khoảng 352 query × 30 ≈ 10,6k cặp, nhỏ hơn khoảng 30 lần lượng của SciClaimSeekers. OOF tốn hơn: 658 claim × 2 ngôn ngữ × 30 ≈ 39,5k cặp. Theo tốc độ của họ (khoảng 7,7 cặp/s trên 2×A40) là khoảng 1,4 giờ; T4 chậm hơn, chưa đo.

### Gaps

- Việc không có ai dùng LambdaMART trên nhiều điểm rerank là "không tìm thấy", không phải chứng minh.
- Không có ablation nào đo LLM listwise *trên một LTR nhiều tín hiệu* như của ta; mức +0,01 đến +0,03 là suy luận.

## 4. Các hệ đa ngôn ngữ xử lý query dịch và query gốc ở tầng rerank thế nào?

### Takeaway

Dịch sang tiếng Anh giúp nhiều ở retrieval, nhất là với sparse và embedder yếu. Ở tầng rerank/LLM, thực hành phổ biến là đưa bản dịch hoặc **cả gốc lẫn dịch**. Chất lượng dịch quyết định dấu: bản dịch kém có thể thua để nguyên gốc.

### Cited Findings

- Truy hồi DE theo gốc / dịch / song ngữ: BM25 0,072/0,284/0,194; E5 0,254/0,455/0,426; GritLM 0,516/0,567/0,535; GritLM fine-tune 0,581/0,590/**0,597**. Lợi thế của dịch co lại khi model mạnh lên. Hệ cuối dùng biểu diễn song ngữ ở các tầng sau. [Claim2Source](https://arxiv.org/abs/2607.04043)
- Chất lượng bộ dịch, mE5 DE: gốc 0,374; **NLLB 0,366**; Llama-3-70B 0,416. FR: 0,456/0,491/0,511. [MeVer](https://ceur-ws.org/Vol-4283/paper55.pdf)
- Ở tầng judge, GPT nhỉnh hơn một chút với claim DE gốc, còn Llama tốt hơn với bản dịch. [MeVer](https://ceur-ws.org/Vol-4283/paper55.pdf)
- Hạng 2 không mô tả bước dịch nào: đưa post gốc vào reranker 8B. Reranker train trên **tiếng Anh** hơn reranker train trên ngôn ngữ đích ít dữ liệu: DE 0,712 so với 0,709; FR 0,786 so với 0,773. [Outsider](https://ceur-ws.org/Vol-4283/paper70.pdf)
- SemEval cũng thấy fine-tune bằng dữ liệu Anh (79,3) hơn bằng dữ liệu crosslingual (78,6). Ghép gốc + dịch giúp track monolingual nhưng hại track crosslingual. [QUST_NLP](https://arxiv.org/abs/2506.17272)
- RETRIX rerank bằng query dịch gốc, không dùng bản query expansion. [RETRIX](https://ceur-ws.org/Vol-4283/paper56.pdf) Viết lại query bằng LLM lãi DE +0,010 nhưng EN −0,029. [PEI](https://ceur-ws.org/Vol-4283/paper93.pdf)
- MG đưa cả post gốc và bản dịch vào prompt LLM. [MG_CheckThat2026](https://ceur-ws.org/Vol-4283/paper71.pdf)
- RAGTIME (có tiếng Ả Rập): run tốt nhất chỉ dùng bản dịch của *tài liệu* ở tầng rerank, không dùng ở truy hồi. [Trang run HLTCOE](https://trec.nist.gov/pubs/trec34/appendices/trec2025-ragtime-mlir/hltime-qwen-jina.html)

### Inferences

- **Xác nhận L25/L26** [repo] (bản dịch AR tốt hơn cho +0,0147 khi thay, +0,0191 khi thêm trên pool A): mẫu "thêm góc nhìn" thay vì "thay thế" trùng với các hệ song ngữ.
- [inference] Thứ tự nên thử: chấm lại reranker mạnh với bản dịch AR mới, giữ điểm cũ thành feature riêng; với LLM thì prompt gồm claim gốc + bản dịch tốt nhất.
- [inference] Không nên fine-tune reranker riêng cho AR hoặc DE. Dùng cặp claim tiếng Anh dịch + abstract tiếng Anh, chung cho hai ngôn ngữ.

### Gaps

- Không có ablation nào tách riêng "gốc / dịch / song ngữ" **ở reranker** với pool giữ nguyên; các số trên phần lớn đo ở retrieval.
- Bằng chứng tiếng Ả Rập duy nhất ở mức hệ thống là RAGTIME, trong đó chiều dịch ngược với ta (tài liệu, không phải query).

## 5. Mức lãi nào trên dev biến mất trên test?

### Takeaway

Thứ hay mất nhất là trọng số fusion tinh chỉnh trên dev, CE nhỏ, và LLM "judge" có điều kiện. Thứ giữ được là reranker lớn zero-shot với ít tham số phải chỉnh.

### Cited Findings

| Hệ | Dev | Test | Ghi chú |
|---|---|---|---|
| [SciClaimSeekers](https://arxiv.org/abs/2607.24803), bge zero-shot | delta +0,009 | delta **−0,016** | Đổi dấu |
| [SciClaimSeekers](https://arxiv.org/abs/2607.24803), Qwen-14B | 0,6436 | 0,6439 | Giữ |
| [CheckMate](https://ceur-ws.org/Vol-4283/paper75.pdf), fusion chỉnh theo ngôn ngữ | 0,760 | 0,719 | Tác giả đổ cho tối ưu trên dev, khuyên dùng CV |
| [MeVer](https://ceur-ws.org/Vol-4283/paper55.pdf), GPT judge | 0,718 | 0,684 | FR −0,070; DE gần như không đổi |
| [BoPC](https://ceur-ws.org/Vol-4283/paper74.pdf), CE FT | 0,655 | 0,594 | |
| [QUST](https://arxiv.org/abs/2506.17272), voting crosslingual | 84,1 | 79,3 | Trọng số từ dev |
| [SeRRa](https://ceur-ws.org/Vol-4038/paper_81.pdf), SciBERT nhiều tầng | 0,702 | 0,61 | |
| [Deep Retrieval](https://arxiv.org/abs/2505.23250) | 76,5 | 66,4 | Tập khó hơn; lãi trên nhánh đơn tốt nhất vẫn +9,3 → +9,7 |
| [Claim2Source](https://arxiv.org/abs/2607.04043) | 0,765 | 0,763 | Giữ |
| [Boyes Boys](https://ceur-ws.org/Vol-4283/paper69.pdf) | 0,746 | 0,746 | Có cross-fold; chỉ giữ thay đổi có ý nghĩa ở phần sparse |
| [MG](https://ceur-ws.org/Vol-4283/paper71.pdf) | 0,648 | 0,639 | Giảm nhẹ |

- Cùng một công thức reranker cũng có thể đổi dấu giữa hai tập: Qwen3-Reranker-8B lãi ở [RAGTIME](https://trec.nist.gov/pubs/trec34/papers/Overview_ragtime.pdf) (+0,048) và lỗ ở [TREC RAG 2025](https://arxiv.org/abs/2603.09891) (−0,022).

### Inferences

- [inference] Khớp với kinh nghiệm của ta: từ v4-B đến v5.1, OOF AR tăng 0,024 nhưng test AR chỉ tăng 0,004 [repo]. Mức lãi OOF dưới 0,01 từ fusion hoặc CE nhỏ nên coi như không có.
- [inference] Quy tắc đề xuất: tối đa một tham số trộn cho LLM (α), chọn bằng nested CV theo claim, dùng chung cho AR và DE; không chỉnh trọng số theo ngôn ngữ; không chọn theo Codabench.
- Sụt điểm tuyệt đối trộn lẫn overfit với độ khó của tập (Deep Retrieval là ví dụ), nên bảng trên không tự nó chứng minh overfit.

**Danh sách việc rút ra, xếp theo tỉ lệ bằng chứng trên chi phí** [inference]

1. LLM từ 14B trở lên, pointwise hoặc listwise, trên top 20–30 của LTR hiện tại; prompt "mức bằng chứng, không phân biệt ủng hộ hay bác bỏ"; claim gốc + bản dịch tốt nhất. Chạy thử OOF trên một phần claim trước.
2. Fine-tune reranker với `FT_POSITIVE="judged"`. Công tắc có sẵn; so với `"SR"` trên cùng fold, báo cả T1 và B-pref, và đo khi vào ensemble chứ không chỉ điểm đơn.
3. Chấm lại reranker mạnh với bản dịch AR mới, thêm feature chứ không thay.
4. Không ưu tiên: thêm nhánh retrieval, thêm CE cùng họ, đổi thuật toán fusion, Qwen3-8B thay 4B, fine-tune riêng từng ngôn ngữ.

### Gaps

- Hầu hết paper chỉ báo test cho hệ cuối, không có ablation test từng thành phần; SciClaimSeekers, AIRwaves, RETRIX (EN) và akiepura là ngoại lệ.
- Chưa có số nội bộ cho mục 1 và 2. Đây là hai giả thuyết cần đo, không phải mức lãi đã chứng minh.
