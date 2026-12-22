# Rank/score fusion cho nhiều retriever và reranker tương quan khi ít nhãn

- **Ngày:** 2026-12-23. Mọi thay đổi nêu ở đây là **đề xuất**, chưa cài vào notebook, chưa nộp.
- **Nhãn:** có URL = [source]; [repo] = số đã có trong dự án; [probe] = số tôi tính hôm nay trên máy từ điểm OOF hoặc danh sách nhánh đã lưu, chưa ai tính lại; [inference] = suy luận. Trừ khi ghi "chỉ abstract" hoặc "chỉ snippet", tôi đã mở toàn văn và đọc bảng hoặc đoạn được dẫn.
- **Đọc trước:** note 2026-12-16 [`03_ltr_fusion_metric.md`](../2026-12-16/03_ltr_fusion_metric.md), gọi tắt là "note 16-12". File này ghi rõ chỗ **xác nhận / sửa / mở rộng** note đó.
- **Đơn vị:** T1 OOF, CI 90% bootstrap ghép theo `claim_id`, 658 claim có S/R mỗi ngôn ngữ. Metric trong các paper khác T1, nên chỉ nên chuyển **dấu và thứ tự** của hiệu ứng.

## 1. Thay đổi fusion nào còn đáng thử, thay đổi nào không?

### Takeaway

Đổi công thức gộp LightGBM + logreg không đem lại gì đo được. Hai chỗ còn đáng làm: (a) cách đưa bản dịch AR thứ hai vào hệ thống, nơi gộp muộn ngang với thêm feature và an toàn hơn; (b) cách cấp chỗ trong pool, vì việc giữ cứng 280 ứng viên gốc làm mất khoảng 0.03 recall ở cùng kích thước, nhưng tác dụng lên T1 chưa biết và có thể bằng 0.

### Cited Findings

| Thay đổi | Bằng chứng chính | Kết luận |
|---|---|---|
| Bản dịch AR thứ hai: **gộp muộn** hai ranker (NLLB, bản mới) | [probe] feature rẻ: TB +0.0073 [+0.0043, +0.0105]; mọi feature: +0.0077 [+0.0043, +0.0112] | **Thử**, làm phương án phụ của `mt2` |
| Bản dịch AR thứ hai: **thêm feature** (`mt2`, đã cài) | [repo] 10 seed, pool A: feature rẻ +0.0072 [+0.0032, +0.0112]; mọi feature +0.0104 [+0.0058, +0.0149] | **Chạy như kế hoạch V12** |
| Pool: bỏ ràng buộc 280 ứng viên gốc | [probe] recall@400 TB +0.031 [+0.023, +0.039] với 7 nhánh | **Đọc số `E4` có sẵn trước**; chạy GPU chỉ khi còn giờ |
| Đổi công thức gộp LGBM + logreg (z, RRF, log hạng, probit, phá hòa) | [probe] 7 biến thể × 2 bộ seed: Δ TB từ −0.0015 đến +0.0015, mọi CI chứa 0 | **Dừng** |
| Học trọng số LGBM : logreg | [probe] −0.0021 [−0.0042, −0.0000] và +0.0004 | **Dừng**, giữ 1 : 1 |
| Trọng số theo từng truy vấn | Mục 5; [repo] feature QPP −0.0052 | **Không làm** |
| Quota bằng nhau, round-robin, RRF phân cấp cho pool | [probe] recall −0.001 đến −0.050 | **Không làm** |
| Condorcet, Markov chain, Borda, CombMNZ thay LTR | Mục 2 | **Không làm** |

### Inferences

- **Thứ tự việc trước 2027-01-04:** (1) chạy `mt2` như đã đặt; (2) nếu còn sửa được mã trước khi chạy, thêm gộp muộn làm phép so thứ hai với quy tắc ghi trước; (3) mở `fusion/report.json` của notebook 06 trên Kaggle để đọc `recall_without_base_pool` của `E4`, không tốn GPU.
- Kỳ vọng thực tế trên `E4`: 0 đến +0.008 TB cho bản dịch, 0 đến +0.003 cho pool. Đây là phán đoán, không phải số đo.

### Gaps

- Mọi [probe] về T1 đều trên pool A (280 ứng viên, không có feature 12 nhánh). Chưa có số trên `E4`.
- Cùng 658 claim này đã được dùng cho rất nhiều phép so, nên CI ở đây lạc quan.

## 2. Ngoài RRF: convex/score fusion, chuẩn hóa, CombMNZ, Condorcet, Markov chain so với fusion học được

### Takeaway

Score fusion có trọng số đã tune thắng RRF khá đều. Score fusion trọng số **bằng nhau** có thể thua cả hệ thống đơn tốt nhất khi các thành viên lệch nhau nhiều. Dưới khoảng 1k truy vấn, mô hình tuyến tính ít tham số đã lấy được gần hết lợi ích; LambdaRank, cây và MLP cho kết quả lẫn lộn.

### Cited Findings

**Convex combination (CC) so với RRF, 2 hệ thống**
- Bruch et al.: CC với TM2C2, α = 0.8 cố định, hơn RRF (k = 60) về NDCG ở cả 9 tập. Ví dụ MS MARCO 0.454 so với 0.425, SciFact 0.753 so với 0.730, NFCorpus 0.327 so với 0.312. Oracle theo truy vấn trên SciFact là 0.796 — [Bruch et al., Table 2](https://arxiv.org/abs/2210.11934)
- α của CC hội tụ với dưới 5% dữ liệu train; lựa chọn cách chuẩn hóa "không phải lựa chọn quan trọng" khi α được tune — [Bruch et al., mục về sample efficiency](https://arxiv.org/abs/2210.11934)
- RRF tune (k = 5, 5) chỉ đưa MS MARCO từ 0.425 lên 0.435, và bộ (10, 4) làm FEVER giảm từ 0.721 xuống 0.649. Tham số RRF không chuyển tốt giữa miền — [Bruch et al., Table 3](https://arxiv.org/abs/2210.11934)

**Chuẩn hóa và số thành viên, miền hẹp, không phải tiếng Anh**
- Pháp luật tiếng Pháp (LLeQA), mô hình đã fine-tune trên 1.5K câu hỏi, recall@10 trên dev, 4 hệ thống — [Louis et al., Table 6](https://arxiv.org/html/2409.01357v1):

| Cách gộp | Recall@10 |
|---|---:|
| DPR đơn (tốt nhất) | 0.595 |
| Borda | 0.457 |
| RRF | 0.603 |
| Min-max, trọng số bằng nhau / đã tune | 0.561 / 0.628 |
| Z-score, trọng số bằng nhau / đã tune | 0.485 / 0.627 |
| Percentile, trọng số bằng nhau / đã tune | 0.418 / 0.477 |

- Cùng bài, mô hình **chưa** fine-tune (các hệ ngang sức hơn): 72/88 cấu hình gộp hơn từng thành viên; 4 hệ thống z-score đã tune 0.323, RRF 0.275 — [Table 3](https://arxiv.org/html/2409.01357v1). Trọng số được tune và báo cáo trên cùng tập dev, nên cột "đã tune" lạc quan.
- Chiều ngược lại về percentile: với graph + vector, percentile-rank bền hơn min-max theo ablation của tác giả — [PhaseGraph, 2026](https://arxiv.org/abs/2603.28886). Hai bài không mâu thuẫn trực tiếp vì phân phối điểm khác nhau.

**CombSUM, CombMNZ, Borda, RRF, Condorcet, Markov chain**
- TREC và pilot: RRF hơn Condorcet, CombMNZ và hệ đơn tốt nhất trung bình 4–5%. Trên LETOR 3 (gộp 5 ranker đã học): CombMNZ 0.6107, RRF 0.6051, Condorcet 0.5917, ListNet đơn 0.5846 MAP; CombMNZ và RRF không khác có ý nghĩa — [Cormack et al. 2009, Table 3](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- MQ2008-agg (784 truy vấn, khoảng 25 danh sách), NDCG@5 không giám sát: đầu vào tốt nhất 0.3813, Markov chain (MCLK) 0.3402, Borda 0.4052, RRF 0.4239, MPM 0.4283, St.Agg 0.4515. Trên MQ2007-agg (1,692 truy vấn): MCLK 0.2098, Borda 0.2325, RRF 0.3172, đầu vào tốt nhất 0.3158 — [Niu et al. 2013, Table 1](https://arxiv.org/abs/1309.6852)
- 2026, BM25 + dense + SPLADE, NDCG@10 trên SciFact: CombSUM 73.26, CombMNZ 73.26, RRF 72.90, Borda 72.38. Trên TREC-COVID thứ tự đảo lại: RRF 80.07, CombSUM 78.00 — [LLM-IRA, Table 1](https://arxiv.org/abs/2610.38683)

**Fusion học được khi rất ít truy vấn**
- NIFT-SQL (11-2026) là bằng chứng gần nhất với hệ của mình: logistic regression gộp search, cross-encoder fine-tune và reranker, học trên khoảng 30–110 câu hỏi mỗi khách hàng. So với logistic: LambdaRank (LightGBM) +2.8 / +0.3 điểm ở complete@8 / @15; cây boosting −2.0 / −0.7; MLP −3.7 / −3.3. Thêm 15 feature vào 11 feature làm giảm 1.1–4.4 điểm ở complete@8 — [NIFT-SQL, phụ lục D](https://arxiv.org/abs/2611.12731). Chỉ đo trên một validation split.
- Cùng bài, fusion học được trừ trung bình hạng **có gộp nhóm** (không học), complete@15: BEAVER −2.0 [−6.4, +2.6], LiveSQLBench −0.1 [−4.6, +4.3], LiveSQLBench-Large +5.6 [1.6, 9.9]. Tức chỉ thắng rõ ở tập lớn nhất — [NIFT-SQL, bảng phụ lục, dòng "Rank average, grouped"](https://arxiv.org/abs/2611.12731)
- Logistic regression học từ nhãn cặp do LLM gán: hơn CombSUM trên DL19, DL20, COVID (82.02 so với 78.00), nhưng kém trên SciFact (72.63 so với 73.26) và NFCorpus (36.69 so với 37.64) — [LLM-IRA, Table 1](https://arxiv.org/abs/2610.38683)

**Trong dự án**
- LTR hơn RRF: AR +0.049 [+0.034, +0.065], DE +0.069 [+0.053, +0.085] (CI 95%) [repo, L1]. CC tối ưu trực tiếp T1 trên 7 điểm z: −0.0128 so với LTR [repo, note 16-12].
- [probe] `ens` − `ltr`: TB +0.0057 [+0.0020, +0.0094]; `ens` − `logreg`: +0.0042 [−0.0000, +0.0085] (pool A, seed 27–31).
- [probe] So với cách gộp hiện tại (trung bình hạng phần trăm, hòa theo `abstract_id`), Δ TB với seed 27–31 | seed 32–36:

| Biến thể | Seed 27–31 | Seed 32–36 |
|---|---|---|
| z + z | −0.0009 [−0.0041, +0.0024] | −0.0005 [−0.0039, +0.0028] |
| RRF k = 60 | −0.0005 [−0.0018, +0.0007] | +0.0006 [−0.0006, +0.0019] |
| RRF k = 10 | −0.0010 [−0.0024, +0.0004] | −0.0002 [−0.0018, +0.0013] |
| −log hạng | −0.0005 [−0.0022, +0.0011] | +0.0002 [−0.0016, +0.0018] |
| probit(hạng LGBM) + z(logreg) | +0.0007 [−0.0016, +0.0030] | +0.0015 [−0.0008, +0.0038] |
| Hòa theo LGBM | −0.0009 [−0.0024, +0.0006] | −0.0015 [−0.0034, +0.0004] |
| Hòa theo logreg | −0.0006 [−0.0023, +0.0011] | +0.0004 [−0.0014, +0.0021] |
| Trọng số chọn lồng fold | −0.0021 [−0.0042, −0.0000] | +0.0004 [−0.0014, +0.0021] |

- [probe] 98.5% claim có điểm hòa trong top 20 (khớp số 98.7% của note 22-12), nhưng chỉ 16.5% hòa đúng ranh giới hạng 10/11. Hai thành viên trùng nhau 8.24/10 abstract đầu.

### Inferences

- **Xác nhận note 16-12:** không đổi kiến trúc ranker, ghép LGBM + logreg là đúng. **Mở rộng:** cách ghép cụ thể (z hay hạng) không quan trọng.
- **Bổ sung cho note 16-12:** kết quả "CC thắng RRF" của Bruch dựa trên 2 hệ thống. Khi có nhiều hệ lệch sức, điều kiện quan trọng là **có tune trọng số**. Dự án đã có fusion học được nên kết quả này không gợi ý thay đổi gì.
- Khi nào fusion học được thắng: các thành viên lệch sức rõ, có tín hiệu ngoài điểm liên quan (prior, vị trí pool), và ít feature so với số truy vấn. Hệ của mình thỏa hai điều đầu, nên L1 dương lớn là hợp lý.
- Kết quả NIFT-SQL khi thêm 15 feature là một cảnh báo cho việc tiếp tục thêm nhóm feature nhỏ vào logreg.

### Gaps

- Không tìm được nghiên cứu nào so CC, RRF, LambdaMART và logistic trên cùng bộ 10 tín hiệu neural trở lên với 500–1,000 truy vấn.
- Không trích được số fusion **có giám sát** trên MQ2007/2008-agg (bảng trong PDF bị vỡ cột, hoặc chỉ có hình), nên không dẫn.
- Chưa có số nào cho fusion xác suất kiểu ProbFuse; Bayesian BM25 chỉ thấy ở mức tài liệu thư viện.

## 3. Hệ thống tương quan hoặc trùng lặp: chọn đa dạng, stacking có điều chuẩn, greedy ensemble selection

### Takeaway

Trùng lặp gây hại theo hai cách: hệ có nhiều biến thể lấn át RRF không trọng số, và hồi quy không điều chuẩn overfit khi số đầu vào vượt xa số nhãn. Thuốc chữa đã được đo là gộp theo họ rồi mới gộp chung, đặt trọng số cao cho họ dùng nhãn, và greedy selection có bagging. LTR hiện tại đã làm phần lớn việc này, nên dư địa nhỏ.

### Cited Findings

- **RRF102 (TREC-COVID, 102 run, ít topic), NDCG@20 / MAP:** RRF của riêng 18 run BERT fine-tune 68.92 / 36.36. RRF phẳng của cả 102 run **thấp hơn**: 64.88 / 34.07. RRF phân cấp theo hệ thống, trọng số 2 cho hệ dùng nhãn và 1 cho phần còn lại: **71.61 / 39.13** — [Bendersky et al. 2020, Table 3](https://arxiv.org/abs/2010.00200)
- Tác giả chọn trọng số bằng heuristic, không học, vì sợ overfit khi ít nhãn — [mục 3.4](https://arxiv.org/abs/2010.00200). Lưu ý: dòng "h-RRF không trọng số" trong Table 3 có số trùng hệt dòng Relevance Feedback, có thể là lỗi in, nên tôi không dùng để tách riêng tác dụng của phân cấp.
- **Greedy ensemble selection:** điểm chuẩn hóa trung bình trên 7 bài toán × 10 metric: ensemble selection 0.969, mô hình đơn tốt nhất 0.946, trung bình tất cả 0.890, stacking logistic **0.406**. Tác giả giải thích logistic overfit nặng vì có 2,000 mô hình tương quan cao mà chỉ 1k điểm validation — [Caruana et al. 2004, Table 1](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf)
- Ba cách chống overfit của họ: chọn có hoàn lại, khởi tạo bằng vài mô hình tốt nhất, bagging trên tập mô hình. Bagging giảm loss thêm 2.5% trong tổng 8.7% — [mục 2 và 5.3](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf)
- **Bổ sung nhau quan trọng hơn mạnh khi đứng riêng:** pool khoảng 420 từ 7 retriever. BM25 yếu nhất (recall 52.18), nhưng bỏ nó thì recall còn 95.96. Bỏ `text-embedding-3-large` (đứng riêng 75.54) chỉ còn 97.13, tức mất ít hơn — [DevRev Search, Table 3–4](https://arxiv.org/abs/2601.04646). Nhãn được tạo từ chính pool này nên có lợi cho mọi thành viên.
- **Retriever Portfolios (ICML 2026):** lấy 5 retriever có điểm trung bình cao nhất gần như không thêm gì (support recall 0.492); chọn greedy theo độ phủ đạt 0.594 — [Stouras et al., Figure 3 và mục 5.1](https://arxiv.org/abs/2605.31176). Đây là "best-of-k" theo từng truy vấn, tức cận trên, không phải điểm sau khi gộp.
- Phân tích mutual information: tổ hợp tốt nhất không phải là các retriever mạnh nhất, mà thường có thêm retriever yếu như BM25; thêm quá nhiều thì phần trùng lặp lấn át — [Revisiting RAG Retrievers, 2026, mục 4.5](https://arxiv.org/abs/2602.21553)
- ClimateCheck 2026: một đội gộp 5 BGE fine-tune bằng RRF (k = 6), đạt 0.466 so với baseline 0.431 của ban tổ chức. Tác giả tự nêu 4/5 mô hình cùng nền làm giảm đa dạng. Không có ablation cho phần gộp — [ClimateSense, NSLP 2026](https://aclanthology.org/2026.nslp-1.7/)
- [repo] L21: bỏ từng họ nhánh làm T1 giảm 0.002–0.004, riêng dense +0.0003, tức dense trùng với phần còn lại. L16 và [`02_rerank.md`](02_rerank.md): reranker cùng loại chỉ chuyển khoảng 0.10–0.16 mức tăng khi đứng riêng vào ensemble.

### Inferences

- Tình huống của Caruana (2,000 đầu vào, 1k nhãn) nặng hơn mình nhiều. Mình có hơn 100 cột feature, khoảng 1,316 nhóm truy vấn và L2 trong logreg. Note 16-12 đo C = 0.1 cho cùng kết quả với C = 1, nên logreg **không** có dấu hiệu overfit kiểu này.
- **Greedy selection trên các thí nghiệm đã có là lựa chọn rủi ro:** các biến thể trùng nhau rất nhiều, và [repo] oracle chọn thí nghiệm theo claim (0.523) không hơn xáo nhiễu (0.525). Nếu vẫn làm thì chỉ chọn trong 4–6 thành viên khác họ, lồng fold và có bagging.
- Bài học áp dụng được từ RRF102 là gộp **trong họ trước**, để họ có nhiều biến thể không lấn át. `ens` đã làm đúng: 5–10 seed LGBM được gộp thành một thành viên rồi mới gộp với logreg. Nếu thêm thành viên thì giữ cấu trúc này.
- Bằng chứng ủng hộ thêm tín hiệu **khác loại** hơn là thêm biến thể cùng họ, khớp với L19 và L21.

### Gaps

- Không mở được toàn văn các bài của Wu và McClean về trọng số theo tương quan (chỉ snippet), nên không có effect size cho hướng này.
- Chưa đo ridge/elastic net có nhóm (group penalty theo họ) trên feature thật.

## 4. Nhiều bản dịch hoặc biến thể truy vấn: gộp hạng, gộp điểm hay đưa hết vào feature?

### Takeaway

Cả ba cách đều giữ được phần tăng khi bản dịch thứ hai tốt. Trên dữ liệu của mình, gộp muộn theo hạng ngang với thêm feature, ổn định hơn theo từng claim, và chỉ mất 0.002 khi bản dịch thứ hai tệ, trong khi thay hẳn mất 0.026.

### Cited Findings

**Văn liệu**
- Gộp biến thể truy vấn do người viết (BM25, CombSUM, UQV100), NDCG@10 theo số biến thể 1 / 2 / 5 / 10 / 100: 0.182 / 0.210 / 0.236 / 0.254 / 0.262. Biến thể thứ hai cho mức tăng biên lớn nhất, sau 10 gần như bão hòa — [Benham et al., Table 2](https://arxiv.org/abs/1811.06147)
- Cách gộp ít quan trọng nếu hợp lý. Robust04 (AP): RRF 0.331, CombSUM 0.331, CombMNZ 0.327, Borda 0.311, ISR 0.264. Khoảng 30% truy vấn vẫn kém hơn mốc — [Benham & Culpepper 2017, Table 3](http://rodgerbenham.github.io/bc17-adcs.pdf)
- **Gộp hai đường dịch giống nhau ít lợi, gộp hai đường khác bản chất lợi lớn** (sáng chế Nhật–Anh, MAP test): PSQ n-best đơn 0.2659; dịch thẳng + PSQ n-best 0.2726; PSQ n-best + bảng cụm từ học từ relevance **0.3416** — [Sokolov et al. 2013, Table 2–3](https://aclanthology.org/D13-1175.pdf)
- Truy vấn Ả Rập → Anh (BOLT, 45 topic), MAP: bản dịch tốt nhất đơn 0.296, từng từ 0.318, gộp đều 0.324, trọng số chung 0.329, trọng số học theo truy vấn 0.342. Trên TREC-02 Ả Rập (50 topic): 0.292 / 0.301 / 0.314 / 0.318 / 0.321 — [Ture & Boschee 2014, Table 2–3](https://mirror.aclweb.org/emnlp2014/papers/pdf/EMNLP2014064.pdf)
- NeuCLIR 2022, gộp dịch tài liệu và dịch truy vấn bằng RRF trên SPLADE, nDCG@20 lượt đầu: Ba Tư 0.5165 (đơn tốt nhất 0.4802), Nga 0.4921 (0.4573), Trung 0.4178 (**0.4236**, gộp làm giảm). RRF hại khi một thành viên yếu hơn hẳn — [Lin et al. 2023, Table 4–5](https://arxiv.org/abs/2304.01019)
- Cùng bài, gộp trước rồi rerank so với rerank rồi gộp: 0.5823 / **0.6122** (Ba Tư), 0.5729 / **0.5915** (Nga), **0.5379** / 0.5272 (Trung). Phần lớn chênh lệch không có ý nghĩa thống kê — [Table 5](https://arxiv.org/abs/2304.01019)
- Kết quả âm 2026: viết lại truy vấn bằng LLM + RRF trong RAG doanh nghiệp, Hit@10 giảm từ 51.30% xuống 47.83% (115 truy vấn). Rerank bằng truy vấn viết lại hại nặng nhất: Top-1 từ 30.43% xuống 15.65% — [Medrano 2026, Table 1](https://arxiv.org/abs/2603.02153)

**Đo trên dữ liệu của mình [probe]**, pool A, so với mốc chỉ có NLLB. "Gộp muộn" = tổng hạng phần trăm của 4 thành viên (LGBM và logreg của bản NLLB, LGBM và logreg của bản "thay"):

| Cấu hình | Δ AR | Δ DE | Δ TB |
|---|---|---|---|
| Mọi feature, "thay" | +0.0145 [+0.0063, +0.0228] | −0.0047 [−0.0095, +0.0001] | +0.0049 [+0.0000, +0.0098] |
| Mọi feature, "thêm" | +0.0189 [+0.0112, +0.0267] | −0.0019 [−0.0062, +0.0024] | +0.0085 [+0.0040, +0.0130] |
| Mọi feature, **gộp muộn theo hạng** | +0.0163 [+0.0105, +0.0221] | −0.0008 [−0.0041, +0.0025] | +0.0077 [+0.0043, +0.0112] |
| Mọi feature, gộp muộn RRF k = 60 | +0.0162 [+0.0104, +0.0220] | −0.0010 [−0.0044, +0.0025] | +0.0076 [+0.0042, +0.0110] |
| Mọi feature, gộp muộn z-score | +0.0144 [+0.0079, +0.0209] | −0.0036 [−0.0087, +0.0016] | +0.0054 [+0.0011, +0.0098] |
| Feature rẻ, "thêm" (giống `mt2`) | +0.0129 [+0.0064, +0.0193] | −0.0006 [−0.0046, +0.0036] | +0.0062 [+0.0025, +0.0098] |
| Feature rẻ, **gộp muộn theo hạng** | +0.0127 [+0.0075, +0.0181] | +0.0020 [−0.0008, +0.0048] | +0.0073 [+0.0043, +0.0105] |
| Bản dịch kém Qwen3-0.6B, "thay" | −0.0256 [−0.0348, −0.0166] | −0.0043 [−0.0116, +0.0028] | −0.0149 [−0.0214, −0.0087] |
| Bản dịch kém Qwen3-0.6B, **gộp muộn** | −0.0020 [−0.0080, +0.0041] | −0.0010 [−0.0063, +0.0044] | −0.0015 [−0.0057, +0.0026] |

- Gộp muộn − "thêm": −0.0008 [−0.0039, +0.0024] (mọi feature), +0.0012 [−0.0018, +0.0042] (feature rẻ). **Không phân biệt được.**
- Lặp với seed 32–36, mọi feature: gộp muộn TB +0.0085 [+0.0050, +0.0120], "thêm" +0.0101 [+0.0054, +0.0148].
- Tách theo ngôn ngữ (AR lấy hệ "thêm", DE giữ mốc), mọi feature: TB +0.0095 [+0.0056, +0.0134], lặp lại +0.0104 [+0.0064, +0.0144]; Δ DE đúng bằng 0 theo cách dựng. Tính sau khi đã thấy bảng trên.
- Đối chứng số mô hình: gộp hai bộ seed của mốc chỉ cho +0.0002 [−0.0011, +0.0016]. Phần tăng do bản dịch, không do gộp nhiều mô hình hơn.
- Rủi ro theo claim ở AR (mọi feature): "thêm" có 54 claim giảm quá 0.1, gộp muộn có 26. Số claim tăng / giảm là 130 / 81 và 98 / 50.

### Inferences

- **Đề xuất:** thêm vào notebook 08 một ranker học trên feature của bản dịch mới **thay** cho feature NLLB tương ứng, rồi gộp với `br_s10` thành 4 thành viên. Chỉ tốn CPU nếu bảng feature của `mt2` đã có. Ghi quy tắc nhận **trước** khi chạy, giữ `mt2` làm phép so chính.
- Lý do gộp muộn an toàn hơn: mỗi ranker chỉ học một bản dịch, nên lỗi của bản này không làm đổi mô hình của bản kia. Tác dụng lan sang DE cũng nhỏ hơn.
- **Lựa chọn cấu trúc cho AR và DE:** bản dịch AR không đổi đầu vào của DE, và hai ngôn ngữ được xếp hạng riêng. Có thể đặt trước quy tắc "AR lấy hệ mới, DE giữ `br_s10`", khi đó điều kiện DE không giảm quá 0.003 tự động thỏa. Chỉ hợp lệ nếu ghi trước khi thấy số `E4`; không dùng để cứu một lượt chạy đã trượt.
- Nếu có bản dịch thứ ba thì mức tăng biên sẽ nhỏ hơn bản thứ hai (Benham). Nên chọn bản **khác bản chất** thay vì một bản gần giống (Sokolov).
- **Mở rộng note 16-12:** note đó dẫn Benham và Lin ở mức [gián tiếp]; nay đã đọc bảng. **Sửa:** mục 3.5 và tài liệu số 27 ghi arXiv 2304.01019 là "Jacob et al. 2023", tác giả đầu đúng là **Jimmy Lin**. Cần sửa nếu đưa vào `references.bib`.

### Gaps

- Gộp muộn được chọn để đo sau khi đã biết "thêm" có ích, trên cùng 658 claim. Chưa đo trên `E4` hay test.
- Chưa đo gộp ở mức nhánh truy hồi (thêm nhánh BM25 và jina của bản dịch mới vào pool). [repo] recall pool `V44` AR tăng 0.7953 → 0.8164 khi thay bản dịch, chưa quy ra T1.

## 5. Gộp ở tầng pool: 328 cặp bị loại, có cách cấp chỗ nào tốt hơn?

### Takeaway

Có, cho recall. Phần mất nằm ở quyết định giữ cứng 280 ứng viên RRF gốc, không phải ở logistic regression. Bỏ ràng buộc đó thì recall@400 tăng khoảng 0.03 mà không cần nhánh mới. Quota bằng nhau và round-robin đều tệ hơn. Tác dụng lên T1 chưa đo, và các lần tăng recall trước gần như không thành T1.

### Cited Findings

**Đo trên danh sách nhánh local [probe]**, 1,316 truy vấn train, 3,700 cặp S/R, Δ recall so với pool hiện tại (280 gốc + 120 do logistic regression ngoài fold chọn):

| Cách cấp chỗ | `V44` (6 nhánh) | + RM3 (7 nhánh) | + graph (8 nhánh) |
|---|---|---|---|
| Recall hiện tại, K = 400 (AR / DE) | 0.7956 / 0.8402 | 0.8050 / 0.8468 | 0.8041 / 0.8456 |
| **LR tự do, K = 400** | +0.0245 [+0.0158, +0.0331] | **+0.0308 [+0.0231, +0.0387]** | +0.0306 [+0.0224, +0.0390] |
| LR tự do, **K = 300** | −0.0008 [−0.0093, +0.0075] | +0.0055 [−0.0017, +0.0127] | +0.0064 [−0.0013, +0.0139] |
| RRF k = 60 đều, K = 400 | −0.0061 [−0.0116, −0.0005] | +0.0025 [−0.0042, +0.0093] | +0.0039 [−0.0025, +0.0106] |
| RRF phân cấp theo họ, K = 400 | −0.0089 [−0.0143, −0.0037] | −0.0006 [−0.0066, +0.0054] | −0.0098 [−0.0162, −0.0030] |
| Round-robin (quota đều), K = 400 | −0.0408 [−0.0484, −0.0331] | −0.0370 [−0.0451, −0.0289] | −0.0498 [−0.0588, −0.0401] |

- Với 7 nhánh, LR tự do bắt thêm 140 cặp và mất 31, đổi khoảng 148 ứng viên mỗi claim. Hợp pool hiện tại với LR400 có khoảng 548 ứng viên, recall 0.8451 / 0.8825.
- Số này khớp trường `recall_without_base_pool` mà notebook 06 đã ghi trong `outputs/v5_local/06/fusion/report.json` (`E0-`: 0.8392 / 0.8743). Trường này có sẵn từ trước nhưng chưa được nêu trong các note tôi đã đọc.
- Lý do giữ 280 ứng viên gốc trong mã là để dùng lại điểm đã cache của V4 và so sánh sạch giữa thí nghiệm, không phải vì recall [repo, `pooling.py`].

**Văn liệu**
- Gộp đa kênh trong recommender (9 kênh), Recall@200 trên Gowalla: kênh đơn tốt nhất 11.82%, trọng số bằng nhau **11.26%**, heuristic theo thống kê 12.45%, Bayesian optimization 13.22%, theo từng người dùng 13.58% — [Huang et al. 2024, Table 1](https://arxiv.org/abs/2410.16080). Cùng hướng với probe: chia đều thua, trọng số học được thắng. Dữ liệu của họ lớn hơn mình rất nhiều.
- **Trọng số theo truy vấn, bằng chứng âm:** FinDER, Hit@10: gộp đều 0.1802, RRF 0.1892, oracle theo truy vấn 0.2195. Ba router không lấy được khoảng trống đó: ridge +0.0022 [−0.0005, +0.0050], random forest −0.0000, heuristic −0.0161 — [Wu & Lin 2026, Table I–II](https://arxiv.org/abs/2608.00183)
- **Trọng số theo truy vấn, bằng chứng dương:** một bộ dự đoán α học từ biểu diễn truy vấn đạt 92.5% oracle, hơn α chung tốt nhất khoảng 4 điểm — [Query-Adaptive Hybrid Search, MDPI 2026](https://www.mdpi.com/2504-4990/8/4/91/htm). Bảng số là ảnh, bài không nêu số truy vấn train và không có kiểm định, nên tôi chỉ đọc được phần chữ.
- Gộp BM25 giúp retriever yếu nhưng hại retriever mạnh: GTE-Qwen2 từ 23.3 xuống 21.3 nDCG@10 trên BRIGHT — [SIGIR 2026, mục 6.2](https://arxiv.org/abs/2604.03676)

**Vì sao recall có thể không thành T1 [repo]**
- `E4` − `V44`: recall +0.045 / +0.040, T1 −0.0001 khi ranker chưa có feature nhánh (L17); +0.0113 khi có (L20).
- Thêm 20 ứng viên theo fusion: recall +0.0063, T1 +0.0001. Pool 600 so với 400: T1 không khác có ý nghĩa.
- MiniLM và BGE xếp 53% số cặp ngoài pool dưới hạng 100; 105 cặp từng nằm trong pool khác, chỉ 7 lên top 10 (L24).

### Inferences

- **Sửa cách hiểu về 328 cặp:** note 22-12 cho thấy thêm 100 ứng viên **vào sau** pool chỉ bắt 69–80 cặp, dễ hiểu là gần như hết cách. Thật ra ở cùng kích thước 400 vẫn đổi được khoảng 109 cặp (7 nhánh), vì nhiều chỗ trong 280 ứng viên gốc đang bị dùng kém. Không phải toàn bộ số này nằm trong 328 cặp, vì probe không có SPLADE, ColBERT, Qwen3-Embedding và nhánh sinh.
- **Hai cách dùng:**
  1. Giữ recall, giảm chi phí: LR tự do ở K = 300 ngang pool 400 hiện tại, tức ít hơn khoảng 25% cặp phải chấm.
  2. Tăng recall ở K = 400: phải chấm thêm khoảng 148 × 1,912 ≈ 283 nghìn cặp cho MiniLM và BGE.
- **Rủi ro kỹ thuật:** `CASCADE` và chữ ký LoRA dựng trên `POOL_BASE` (theo [`02_rerank.md`](02_rerank.md)). Bỏ pool gốc có thể làm mất cache Qwen và phải fine-tune lại. Vì vậy **không** nên đổi pool gốc trong 12 ngày còn lại, trừ khi số `E4` rất rõ và `mt2` đã xong.
- **Không làm:** quota đều, round-robin, router theo truy vấn. Với 658 claim, bằng chứng âm của FinDER và probe QPP của dự án gần với mình hơn bài MDPI.
- **Cập nhật note 16-12:** mục 0.7 và kết luận câu 5 khuyên dồn GPU cho recall. Kết quả sau đó (L7, L17, L22) cho thấy chỉ 22% khoảng cách tới 1.0 nằm ngoài pool, nên lời khuyên này **không còn đúng**.

### Gaps

- Chưa có `recall_without_base_pool` của `E4` trên máy; số đó nằm trong output notebook 06 trên Kaggle.
- Chưa đo T1 cho pool LR tự do. Logistic regression của pool học từ cùng nhãn với ranker, nên cần kiểm tra lại rò rỉ nếu dùng.
- Không tìm được paper nào về cấp chỗ pool cho reranker ở quy mô dưới 1k truy vấn.

## 6. Nghiên cứu 2025–2026 còn thiếu trong note 16-12

### Takeaway

Phần lớn bài mới củng cố kết luận cũ: gộp đơn giản là mốc khó vượt, router theo truy vấn chưa đáng tin. Hai bài đáng thêm vào paper là NIFT-SQL (fusion học được khi rất ít nhãn) và Wu & Lin (oracle có khoảng trống nhưng router không lấy được).

### Cited Findings

| Bài | Điểm mới so với note 16-12 | Tác động |
|---|---|---|
| [NIFT-SQL, 11-2026](https://arxiv.org/abs/2611.12731) | So logistic, LambdaRank, cây, MLP trên cùng tín hiệu với 30–110 truy vấn | Ủng hộ logreg + LambdaRank, cảnh báo thêm feature |
| [LLM-IRA, 10-2026](https://arxiv.org/abs/2610.38683) | Học trọng số từ so sánh cặp bằng LLM 8B; hơn cách không giám sát tốt nhất có ý nghĩa ở 3/6 tập (cấu hình tốt nhất), không có ý nghĩa trên SciFact | Không làm: mình có nhãn thật, và nhãn LLM không học được thiên lệch của pool gold |
| [Wu & Lin, 08-2026](https://arxiv.org/abs/2608.00183) | Oracle +21.8% nhưng ba router đều không đạt | Xác nhận bỏ QPP |
| [Medrano, 03-2026](https://arxiv.org/abs/2603.02153) | Recall tăng do fusion bị rerank và cắt top-k triệt tiêu | Cùng hiện tượng với L7, L17; nên trích dẫn |
| [Retriever Portfolios, ICML 2026](https://arxiv.org/abs/2605.31176) | Chọn tập retriever theo độ phủ thay vì điểm trung bình | Giải thích vì sao dense dư thừa (L21) |
| [Revisiting RAG Retrievers, 02-2026](https://arxiv.org/abs/2602.21553) | Đo trùng lặp bằng mutual information | Công cụ phân tích cho paper, không phải thay đổi hệ thống |
| [PhaseGraph, 03-2026](https://arxiv.org/abs/2603.28886) | Percentile-rank bền hơn min-max | Trung tính: `ens` đã dùng hạng phần trăm |
| [ClimateSense, 2026](https://aclanthology.org/2026.nslp-1.7/) | Đội ClimateCheck 2026 dùng RRF của 5 BGE, không LTR | Cho thấy LTR của mình là điểm khác biệt nên nêu trong paper |
| [NEXA tại CheckThat! 2026](https://ceur-ws.org/Vol-4283/paper54.pdf) | Claim EN/FR/DE, gộp min-max BM25 + BGE-M3 với α ≈ 0.70: MRR@5 0.5290, hơn chỉ sắp lại bằng BGE-M3 | Trọng số tối ưu phẳng (chênh trong 0.002), ngôn ngữ khác nhau ít: α tốt nhất 0.69–0.73 |

### Inferences

- Không bài nào trong số này cho lý do đủ mạnh để thay LTR hiện tại trước hạn nộp.
- NEXA gợi ý trọng số gộp khá giống nhau giữa các ngôn ngữ, phù hợp với việc dùng chung một ranker cho AR và DE.

### Gaps

- TREC 2025 RAG có các run gộp hai reranker (ví dụ `hltcoe-qwen-jina`), nhưng trang phụ lục tôi mở không cho điểm, nên không có effect size.
- Chưa tìm được bài 2025–2026 nào về fusion nhiều bản dịch truy vấn cho reranker hiện đại; bằng chứng trực tiếp nhất là probe ở mục 4.
- Tìm kiếm khoảng 12 truy vấn web, không phải tổng quan hệ thống.

**Cách tái lập các [probe]:** không huấn luyện lại mô hình nào.
- **T1:** đọc `outputs/ceiling/retrans/cache/t1_*_f*.npz` và `base_s1.npz`; dùng `Data`, `t1`, `Boot` của `outputs/ceiling/retrans/common.py`. Mốc ra 0.3770 / 0.4107, lệch tối đa 0.0003 so với số đã ghi (0.3768 / 0.4110) do tôi cộng hạng bằng số nguyên nên điểm hòa được xử lý chính xác.
- **Pool:** đọc `outputs/v5_local/0{0,1,2,3,6}`.
- **Thứ tự chọn biến thể:** 7 cách gộp, trọng số lồng fold và 7 cấu hình bản dịch trong lượt đầu được liệt kê trước khi chạy. Đối chứng số mô hình, phần feature rẻ, phần Qwen3-0.6B, phần tách theo ngôn ngữ và số claim giảm được thêm sau khi thấy lượt đầu. Các cách cấp chỗ pool liệt kê trước khi tính CI, nhưng sau khi đã thấy `recall_without_base_pool`.
- **Script** nằm trong `outputs/fusion_probe/` (`probe.py`, `probe2.py`, `probe3.py`, `pool.py`), chỉ có trên máy này.
