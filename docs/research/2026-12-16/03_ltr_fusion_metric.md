# Tầng LTR / score fusion / tối ưu metric Task 1 cho ClimateCheck 2027

- **Ngày:** 2026-12-16.
- **Phạm vi:** cách gộp nhiều neural scorer trên pool 280 ứng viên khi chỉ có khoảng 1.5k query có nhãn và judgment không đầy đủ. Không bàn lại first-stage retrieval, fine-tune reranker hay verifier (đã có ở [`../2026-12-11/`](../2026-12-11/README.md)).
- **Không lặp lại:** mục 4–5 của [`03_reranking_and_verification.md`](../2026-12-11/03_reranking_and_verification.md) đã có: định nghĩa B-pref, "B-pref ≤ R@10", Bruch et al. 2023 (CC thắng RRF), đề xuất sắp lại top-10 theo P(evidentiary), cảnh báo đa dạng hóa ra khỏi pool. File này chỉ dẫn lại khi cần.
- **Trạng thái:** mọi đề xuất ở mức **đề xuất**. Riêng các con số ở mục 7 là **probe CPU cục bộ** trên `features.parquet` thật của phiên 4. Probe chạy ngoài notebook, chưa cài vào `v3_src`.
- **Ký hiệu nguồn:** **[đọc]** = đã đọc trực tiếp trang/PDF gốc trong phiên này. **[gián tiếp]** = lấy từ tóm tắt, trang metadata hoặc bài trích dẫn lại, chưa đọc bảng gốc. **[repo]** = đọc trong repo.

## 0. Tóm tắt

Các con số Δ dưới đây là OOF T1, trung bình AR/DE, so với LTR đầy đủ feature (`ltr_ft_nliFT`, chạy lại cục bộ được 0.3818). CI90 tính bằng paired bootstrap ghép theo `claim_id`. Chi tiết ở mục 7.

1. **Đổi kiến trúc ranker không đem lại gì.**
   - Logreg, LambdaMART và `rank_xendcg` hòa nhau (|Δ| ≤ 0.003, không có ý nghĩa).
   - Ở quy mô khoảng 1.3k query có tín hiệu, bằng chứng công bố cho thấy neural LTR chỉ ngang hoặc hơn nhẹ GBDT, và chỉ khi có khoảng 20–30k query: allRank 53.00 so với 51.21 NDCG@5 trên Web30K; DASALC +1.25 trên Web30K nhưng −0.44 trên Yahoo và −1.14 trên Istella.
   - **Không làm neural LTR.** Mức chắc chắn: cao.
2. **Ghép LightGBM + logreg** (cộng z-score trong claim): **+0.0044** [CI90 +0.0006, +0.0083], dương ở cả hai ngôn ngữ. Đây là cải tiến CPU rẻ nhất có tín hiệu. Mức chắc chắn: trung bình (t ≈ 1.9, trong khoảng 20 biến thể đã thử).
3. **Fusion với claim song song của ngôn ngữ kia** (AR ↔ DE):
   - Judgments train của AR và DE **giống hệt nhau** ở 780/780 claim, và tập `claim_id` test của hai ngôn ngữ trùng nhau.
   - Cộng z-score OOF của bản song song (λ chọn bằng nested CV, riêng từng ngôn ngữ) cho **+0.0088** [+0.0028, +0.0149]. AR được **+0.012 đến +0.016** (CI > 0); DE được 0 đến +0.005.
   - Đây là mức tăng lớn nhất trong file này. **Nhưng vướng luật:** trang task chỉ ghi "Systems must use only the Arabic or German claims as input" và "Arabic and German are scored and ranked separately". **Phải hỏi ban tổ chức trước khi nộp.** Mức chắc chắn: cao về OOF, chưa rõ về tính hợp lệ.
4. **Các thay đổi về nhãn và metric đều kém hơn hoặc hòa** so với scheme A (S/R = 2, NEI = 1, unjudged = 0):
   - Scheme C (NEI < unjudged): −0.007.
   - `label_gain` [0, 1, 7]: −0.0035.
   - Phân rã P(judged) × P(S/R | judged): **−0.021**.
   - Early stopping theo T1 thay cho NDCG@10: −0.0055.

   Kết luận: NEI mang tín hiệu "giống pool", và tín hiệu này đáng giá hơn mức phạt B-pref. Giữ scheme A và NDCG@10.
5. **Feature QPP và đồng thuận giữa scorer:** −0.005. **Regularization** (`num_leaves` 7, `min_data_in_leaf` 200, `path_smooth`, `extra_trees`, monotone): từ −0.005 đến +0.0025, không có cái nào có ý nghĩa. `monotone_constraints` **chạy được** với `lambdarank` (LightGBM 4.7.0).
6. **Convex combination tối ưu trực tiếp T1** (coordinate ascent, nested): 0.369, thấp hơn LTR 0.013 nhưng cao hơn `rrf_v2_qwen` (0.316) tới 0.053. Phần lớn mức lợi của LTR so với RRF đến từ việc cho MiniLM (mô hình đã dùng để tạo pool gold) trọng số đúng.
7. **Mọi cải tiến ở tầng LTR đều nhỏ hơn trần recall của pool.** Recall@280 chỉ 0.649 (AR) / 0.710 (DE). Thời gian GPU còn lại nên dồn cho recall và cho scorer mới. Tầng LTR chỉ cần (a) ghép ranker, (b) quyết định cross-language, (c) giao thức thống kê chặt hơn.

**Top-3 đề xuất** (chi tiết ở mục 8):
- **Đ1:** thêm ranker `blend` (LGBM + logreg).
- **Đ2:** hỏi ban tổ chức và chuẩn bị sẵn fusion cross-language. Nếu được phép, cân nhắc thêm hợp pool AR ∪ DE.
- **Đ3:** chuẩn hóa giao thức chọn mô hình: bootstrap ghép theo `claim_id` kèm t-test, nested CV cho tham số liên tục, rồi gỡ khỏi hàng đợi các biến thể đã cho kết quả âm.

---

## 1. Hiện trạng tầng LTR (đối chiếu repo)

### 1.1 Cài đặt [repo]

- `notebooks/archive/v3_src/09_features.py` tạo một dòng cho mỗi cặp (claim, abstract) trong pool 280. Mỗi claim train/test có đúng 280 dòng. `features.parquet` phiên 4 có 535,360 dòng = 1,912 truy vấn × 280.
  - Feature của mỗi scorer gồm điểm thô và ba biến đổi trong claim: `__z`, `__rk` (hạng phần trăm) và `__gap` (khoảng cách tới điểm cao nhất).
  - Feature bị thiếu (NaN) khi cặp nằm ngoài top-N của cascade: Qwen chỉ có ở top-60, NLI ở top-30, `bgeft` ở top-100.
  - Có kiểm tra chống rò nhãn: tỉ lệ thiếu của mỗi cột phải giống nhau giữa train và test.
- `notebooks/archive/v3_src/10_experiments.py` cài hai ranker:
  - LightGBM `lambdarank` (`ndcg@10`, early stopping trên fold kế tiếp, tối đa 1000 vòng).
  - `LogisticRegression(C=1, class_weight="balanced")` pointwise, target là S/R, có cột chỉ báo thiếu.
  - Cả hai chạy 5 fold theo `claim_id`; AR và DE của cùng claim luôn cùng fold. Model cho test là trung bình 5 model fold.
  - Mã đã có `paired_bootstrap` (CI 90%, 2,000 mẫu) theo từng ngôn ngữ.
- `06_pool.py::t1_report` là proxy của metric chính thức: R@2/5/10 chuẩn hóa theo min(R, K), B-pref trên top-10, rồi lấy trung bình bốn chỉ số.

### 1.2 Kết quả OOF mới nhất (phiên 4, view `nllb13`) [repo]

Nguồn: `outputs/results (1)/submissions/manifest-cc27-v3.0.0-20261215T114613098033Z.json`. Manifest này **chưa được ghi vào `PROGRESS.md`**. Các số OOF 0.311 → 0.361 nêu trong đề bài là của phiên 1 (`nllb600`).

| Thí nghiệm | OOF T1 AR | OOF T1 DE | TB |
|---|---:|---:|---:|
| `rrf_v2_qwen` | 0.3119 | 0.3193 | 0.316 |
| `ltr_qwen` | 0.3441 | 0.3705 | 0.357 |
| `ltr_all` | 0.3611 | 0.3880 | 0.375 |
| `logreg_all` | 0.3629 | 0.3872 | 0.375 |
| `ltr_ft` (+`bgeft`) | 0.3656 | 0.3914 | 0.379 |
| `ltr_ft_nliFT` (+`bgeft`, `nliFT`) | **0.3658** | **0.3952** | **0.381** |

- Số vòng tốt nhất của LightGBM là khoảng 40–90 (`ltr_all`: [75, 83, 38, 46, 79]). Với `learning_rate=0.05`, mô hình hiệu dụng rất nhỏ. Đây là dấu hiệu tín hiệu tập trung ở vài feature mạnh, và dữ liệu không đủ để học tương tác phức tạp.
- Feature importance (gain) của `ltr_ft`: `minilm_en__rk` 38.0k, `minilm_en__z` 11.7k, `bgeft_en__z` 2.7k, `minilm_en__gap` 2.0k, `bgeft_en__rk` 1.9k. Các feature còn lại đều < 1k.
- Recall của pool (train, scheme A) ở K = 280: AR 0.649, DE 0.710. Ở K = 600: AR 0.738, DE 0.795.

### 1.3 Quy mô dữ liệu học thực tế

- Có 780 claim train mỗi ngôn ngữ, trong đó 658 claim có ít nhất một nhãn S/R. Tổng cộng có khoảng 1,316 nhóm query có tín hiệu.
- Mỗi ngôn ngữ có 3,023 cặp có nhãn, tức khoảng 3.9 cặp mỗi claim. Chỉ khoảng 65–71% cặp S/R nằm trong pool.
- Như vậy LTR học từ vài nghìn dòng dương trên khoảng 437k dòng train. Quy mô này nhỏ hơn MSLR-WEB30K (khoảng 31k query, hàng trăm nghìn cặp có nhãn) **một đến hai bậc**. Khoảng cách đó quyết định hầu hết các lựa chọn bên dưới.

---

## 2. Câu hỏi 1: kiến trúc nào để gộp nhiều neural scorer khi chỉ có ~1.5k query?

### 2.1 Bằng chứng

| Nguồn | Bối cảnh | Kết quả | Mức kiểm |
|---|---|---|---|
| Pobrotyn et al. 2020, *Context-Aware LTR with Self-Attention* (allRank) | MSLR-WEB30K (khoảng 31k query, 136 feature) | Self-attention + ordinal loss đạt NDCG@5 **53.00 ± 0.35**, so với 51.21 của LightGBM NDCGLoss2++. Cùng kiến trúc nhưng dùng MLP thì chỉ 48.84 (Table 1 và 3) | [đọc] PDF |
| Qin et al. 2021 (ICLR), *Are Neural Rankers still Outperformed by GBDT?* | Web30K, Yahoo, Istella | Phần lớn neural LTR thua GBDT "by a large margin". DASALC (transform + augmentation + listwise context) chỉ **ngang** GBDT. NDCG@5 của DASALC so với λMART_GBM: Web30K 50.92 so với 49.67; Yahoo 73.76 so với 74.20; Istella 70.06 so với 71.20. Bản ensemble hơn λMART_GBM ở 4/9 chỉ số | [gián tiếp]: abstract trên trang Google Research. Các con số lấy từ Table 1 của DenoiseRank (arXiv 2604.20852, [đọc]); DASALC lấy từ bài gốc, còn λMART_GBM do DenoiseRank chạy lại |
| Pang et al. 2020, SetRank (SIGIR) | "Three large scale benchmarks" | Hơn baseline LTR truyền thống | [gián tiếp] abstract, chưa thấy bảng so với LambdaMART |
| XGBoost LTR tutorial | Hướng dẫn chính thức | "Small training data: use `rank:ndcg` or `rank:pairwise`, with the `mean` strategy to generate more effective pairs" | [đọc] |
| LightGBM Parameters | Hướng dẫn chính thức | `rank_xendcg` "is faster than and achieves the similar performance as lambdarank"; `lambdarank_truncation_level` nên đặt hơi lớn hơn k | [đọc] |
| Tax, Bockting, Hiemstra 2015 (IPM): so sánh 87 phương pháp LTR trên 20 benchmark | LETOR và các bộ nhỏ | Sáu phương pháp Pareto-optimal: ListNet, SmoothRank, FenchelRank, FSMRank, LRUF, LARF. Nhiều phương pháp trong số đó là **tuyến tính** | [gián tiếp] abstract và tóm tắt (PDF tải được nhưng không trích được bảng) |
| Metzler & Croft 2007, *Linear feature-based models* (Coordinate Ascent) | TREC | Tối ưu trực tiếp metric trên mô hình tuyến tính cho kết quả test tốt hơn các cách train không tối ưu metric | [gián tiếp] |
| Bruch et al. 2023 (TOIS) | Hybrid retrieval | CC đã chuẩn hóa thắng RRF; chỉ cần ít mẫu để tune | [gián tiếp], đã có trong `03_reranking…` mục 4 |
| Zhang et al. 2021 (SustaiNLP) / Hu 2022 (luận văn), *LTR in the Age of Muppets* | MS MARCO | Đưa điểm BERT vào làm feature của LTR truyền thống: hiệu quả "slightly higher" so với retrieve-then-rerank thuần | [gián tiếp] abstract luận văn |
| KDD Cup 2022 ESCI Task 1 (giải nhất, đội "www", NDCG 0.9043) | Hơn 1 triệu cặp query–sản phẩm | Ensemble cross-encoder bằng **tổng có trọng số** xác suất lớp. Không thấy dùng LightGBM stacker | [gián tiếp] arXiv 2208.02958 |
| TabPFN v2 (Nature 2025) | Bảng ≤ 10k mẫu, ≤ 500 feature | Thắng GBDT đã tune 4 giờ trên benchmark của tác giả | [gián tiếp] abstract PubMed |

### 2.2 Đánh giá cho ClimateCheck

1. **Neural listwise LTR trên feature (allRank, SetRank, DASALC, Rax) không đáng làm.** Với khoảng 31k query, self-attention chỉ hơn GBDT khoảng 1.8 điểm NDCG@5. Muốn đạt mức đó cần nhiều mẹo (transform, augmentation, ensemble). Còn MLP thường thì thua GBDT khoảng 2.4 điểm. Dữ liệu của mình ít hơn khoảng 20 lần query và ít hơn rất nhiều lần cặp có nhãn. Nhiều khả năng neural LTR sẽ ngang logreg mà phương sai cao hơn. Rax chỉ là thư viện loss/metric bằng JAX, bản thân nó không phải kiến trúc. Thứ đáng lấy từ Rax là ý tưởng "metric-driven loss" (mục 4.4).
2. **LambdaMART và logistic ngang nhau trên OOF là điều dễ hiểu.** Hai ranker hòa ở cả phiên 1 lẫn phiên 4: `logreg_all` 0.375 so với `ltr_all` 0.375. Có ba lý do:
   - Tín hiệu gần như **đơn điệu** theo các điểm cross-encoder.
   - LightGBM chỉ dùng 40–90 cây nông.
   - Feature `__rk`/`__z` đã chuẩn hóa sẵn theo claim, nên phần phi tuyến còn lại cho cây học rất ít.

   Kỳ vọng hợp lý: đổi ranker tăng không quá ±0.005 T1. **Ghép** hai ranker thì có thể giảm phương sai (mục 5). Probe ở mục 7: `rank_xendcg` +0.0001, logreg −0.0026, còn blend LGBM + logreg **+0.0044**.
3. **Stacking kiểu Kaggle** (tầng 1 là các scorer OOF, tầng 2 là GBDT/linear) đúng là thứ pipeline v3 đang làm: scorer fine-tune được chấm OOF theo fold (`bgeft`, `nliFT`). Thiếu một bước mà các lời giải Kaggle hay dùng: **trung bình nhiều tầng 2** (seed, ranker, label scheme). Bằng chứng ở ESCI cho thấy, khi tầng 1 đủ mạnh, cộng có trọng số đơn giản đã đủ để thắng.
4. **Convex combination tối ưu trực tiếp T1** (coordinate ascent trên 4–6 điểm đã chuẩn hóa) là mốc tuyến tính "metric-aware" rẻ nhất. Nó đáng có trong bảng so sánh vì đây là loại mô hình ít bậc tự do nhất mà vẫn tối ưu đúng metric (Metzler & Croft 2007).
5. **Bayesian/hierarchical** (ví dụ hệ số riêng AR/DE co về hệ số chung): về nguyên tắc phù hợp với 2 ngôn ngữ × ít dữ liệu. Thực tế, tương tác `lang_ar × feature` trong logreg có L2 đã cho phần lớn lợi ích đó, mà không cần bộ máy MCMC. Ưu tiên thấp.
6. **TabPFN**: pool có 437k dòng, vượt xa giới hạn 10k (50k với TabPFN-2.5). Muốn dùng phải lấy mẫu con, mà pointwise thì không tối ưu thứ hạng. Không đề xuất trong 19 ngày.

**Kết luận câu 1:** giữ LightGBM LambdaRank và logreg, **ghép chúng lại** thay vì chọn một. Thêm một mốc CC/coordinate-ascent tối ưu T1. Không đầu tư neural LTR. Mức chắc chắn: **cao** với phần "không neural LTR" (bằng chứng trực tiếp về quy mô dữ liệu); **trung bình** với mức lợi của việc ghép.

---

## 3. Câu hỏi 2: feature engineering cho feature từ cross-encoder

### 3.1 Chuẩn hóa trong query

- Hiện có raw, `__z`, `__rk`, `__gap`. `minilm_en__rk` thống trị importance. Điều này phù hợp với kinh nghiệm hybrid retrieval: điểm của các kiến trúc khác nhau có thang đo khác nhau (Hofstätter et al. 2020 [gián tiếp]; Bruch et al. 2023). Vì vậy thông tin hạng tương đối trong query thường bền hơn điểm thô.
- Có thể thêm hai biến đổi rẻ:
  - **Hạng tuyệt đối có cắt** `min(rank, 30)`: R@2/5/10 chỉ quan tâm tới ranh giới 2/5/10, còn `__rk` dạng phần trăm trên 280 lại nén phần đầu.
  - **Khoảng cách tới ứng viên thứ k** (`score − score@10`) thay cho khoảng cách tới top-1.
- Min-max và z cho kết quả gần như tương đương theo Bruch et al. Không cần thêm cả hai.

### 3.2 Feature dự đoán độ khó query (QPP) và mức đồng thuận giữa các scorer

- Markovits et al. 2012 (CIKM) [gián tiếp]: QPP cho fusion dựa trên **độ tương đồng giữa các danh sách thành phần** tốt hơn QPP chỉ tính trên danh sách cuối.
- Feature cấp claim, gắn vào mọi dòng của claim:
  - std/entropy của top-10 điểm Qwen và MiniLM.
  - Overlap@10 giữa MiniLM, BGE và Qwen (Jaccard hoặc RBO).
  - Số nhánh retrieval đưa abstract vào top-50 (`n_top50` đã có).
  - Độ dài claim.
- Cách hoạt động:
  - Trong LambdaRank, feature cấp claim chỉ có tác dụng qua **tương tác** với feature cấp tài liệu. Ví dụ: "khi Qwen và MiniLM bất đồng thì tin Qwen hơn".
  - Với logreg phải tạo tương tác tường minh. Gợi ý: `agree × qwen_z`, `agree × minilm_z`.
- Feature đồng thuận cấp tài liệu:
  - `max_rk − min_rk` giữa các scorer.
  - Số scorer xếp tài liệu vào top-10.
  - Đây là phiên bản học được của CombMNZ.
- Kỳ vọng ban đầu thấp đến trung bình (+0.000–0.005), vì 60 cây nông đã tự học được phần lớn tương tác này. **Probe (mục 7): bảy feature QPP/đồng thuận cho −0.0052 [−0.010, −0.000].** Có thể do thêm nhiễu, hoặc do early stopping dừng ở điểm khác. Không đề xuất.

### 3.3 Đặc trưng "giống pool 2025" (pool bias)

- Pool gold được tạo từ BM25 + cross-encoder MS MARCO / BGE của các đội 2025, rồi BM25 → MiniLM-L12 ([`../2026-12-11/README.md`](../2026-12-11/README.md) mục 2). Scorer `minilm_en` **chính là** `cross-encoder/ms-marco-MiniLM-L12-v2`. Việc `minilm_en__rk` áp đảo importance cho thấy LTR đang học phần lớn câu hỏi "tài liệu này có nằm trong pool đã chấm không".
  - Điều này **hợp lệ và có lợi** với metric: tài liệu unjudged bị tính là trượt.
  - Ở test, pool cũng được tạo theo cùng quy trình, nên tín hiệu này chuyển giao được.
- Có thể làm tín hiệu này rõ hơn bằng feature mô phỏng đúng quy trình tạo pool: hạng của abstract trong "BM25 top-k (view EN) → MiniLM rerank", với vài giá trị k (100/1000).
  - Hiện `minilm_en__rk` là hạng trong pool 280 do RRF tạo, không phải hạng trong danh sách BM25 → MiniLM.
  - Cần chấm MiniLM trên BM25 top-k, khoảng vài chục phút GPU. Nếu chỉ dùng phần giao với pool thì làm được bằng CPU.
- Bằng chứng: Buckley et al. 2007 [gián tiếp] cho thấy pool TREC 2005 thiên về tài liệu chứa từ trong tiêu đề topic. Cai et al. 2022 [gián tiếp] chỉ ra rằng pooling bias làm retriever mạnh gặp nhiều false negative hơn.

### 3.4 Feature bị thiếu (Qwen chỉ có ở top-60, NLI ở top-30)

- **LightGBM:** NaN đi theo nhánh mặc định học được. Cột chỉ báo thiếu chính là "nằm ngoài top-60 cascade", vốn là thông tin hợp lệ vì train và test dùng cùng quy tắc. Không cần sửa.
- **Logreg:** điền trung vị kèm cờ thiếu là đúng. Có một điểm tinh tế: trung vị của `qwen4__z` trên các dòng có điểm có thể lớn hơn điểm của nhiều dòng ngoài top-60. Cờ thiếu bù được phần chênh này, vì hệ số của cờ được học.
- **Rủi ro thật nằm ở chỗ khác:** độ sâu cascade quyết định tài liệu nào có điểm Qwen. Nếu đổi `QWEN_POOL`, phân phối feature đổi theo. Phải giữ nguyên độ sâu giữa train và test (đã có kiểm tra tỉ lệ thiếu ở 09).
- Một biến thể đáng thử khi còn GPU: chấm Qwen sâu hơn (top-100) **chỉ** để giảm thiếu, sau đó so OOF.

### 3.5 Chia sẻ thông tin giữa AR và DE của cùng một claim

- **Sự kiện [repo]:**
  - `03_data.py` buộc tập `claim_id` của AR và DE giống hệt nhau ở cả train lẫn test. Vì vậy ở test, mỗi claim AR có một bản DE song song.
  - Probe kiểm tra `data/raw/claims/*/train.parquet`: judgments (abstract và nhãn) của AR và DE **giống hệt nhau ở 780/780 claim**. Đây đúng là cùng một bài toán truy hồi với hai biến thể truy vấn.
  - Khoảng 50% abstract trong pool AR không có trong pool DE của cùng claim.
- **Trong train (hợp lệ, đã làm):** một mô hình chung cho AR+DE với `lang_ar`, fold theo `claim_id`.
- **Ở suy luận (vùng xám về luật):**
  - Có thể dùng điểm của bản DE để xếp hạng cho bản AR (và ngược lại), tức là fusion hai "biến thể truy vấn" (query variation).
  - Văn liệu về fusion nhiều biến thể truy vấn cho thấy fusion thường tăng hiệu quả và độ bền: Benham et al. TOIS 2019 [gián tiếp]; Braschler, IRJ 2004 [gián tiếp] về CLIR, nhiều nguồn dịch giúp ổn định hơn. Tuy nhiên, Jacob et al. 2023 [gián tiếp] thấy RRF giữa các run dịch không phải lúc nào cũng hơn run tốt nhất.
  - **Luật** (trang task 2027, [đọc]): "Systems must use only the Arabic or German claims as input", cấm "using the original English claims, or mapping translated claims back to them", và "Arabic and German are scored and ranked separately". Trang không nói gì về việc dùng claim của ngôn ngữ kia. Câu chữ không cấm dùng claim DE cho track AR, nhưng việc tách bảng xếp hạng cho thấy mục đích là đo năng lực trên từng ngôn ngữ. **Phải hỏi ban tổ chức trước khi nộp**, và nếu dùng thì phải công bố trong system paper.
  - OOF đo được không rò rỉ: AR và DE cùng fold, nên điểm OOF của bản song song cũng là OOF.
  - **Probe (mục 7):** fusion z-score với λ nested theo ngôn ngữ cho **+0.0088 TB**; AR +0.012 (CI > 0), DE +0.005 (CI chứa 0).

---

## 4. Câu hỏi 3: tối ưu trực tiếp metric Task 1 với judgment không đầy đủ

### 4.1 Metric thưởng và phạt gì (suy ra từ `t1_report`) [repo]

Xét một claim có R tài liệu relevant (S/R) và N tài liệu NEI. Đóng góp của **một** tài liệu relevant theo vị trí:

| Vị trí | R@2 | R@5 | R@10 | B-pref | Tổng (trước khi chia 4) |
|---|---|---|---|---|---|
| 1–2 | 1/min(R,2) | 1/min(R,5) | 1/min(R,10) | ≤ 1/R | lớn nhất |
| 3–5 | 0 | 1/min(R,5) | 1/min(R,10) | ≤ 1/R | |
| 6–10 | 0 | 0 | 1/min(R,10) | ≤ 1/R | |
| > 10 | 0 | 0 | 0 | 0 | 0 |

- Phân phối R trên train AR (658 claim có S/R, đếm từ `data/raw/claims/ar/train.parquet`): R = 1/2/3/4/5 có lần lượt 173/125/127/119/114 claim, trung vị 3. Với R = 2–3, trọng số theo ba dải vị trí là khoảng **4–4.5 : 3 : 2** (gồm cả B-pref). Discount của NDCG@10 là 1 : 0.5–0.39 : 0.36–0.29, dốc hơn T1. Vì vậy early stopping theo `ndcg@10` chỉ là xấp xỉ.
- **Bất đối xứng quan trọng:**
  - Một **NEI** trong top-10 vừa chiếm chỗ (giảm R@k) vừa bị trừ B-pref nếu đứng trên một relevant.
  - Một **unjudged** chỉ chiếm chỗ.
  - Như vậy, xét riêng theo metric, NEI **tệ hơn** unjudged. Scheme A hiện lại gán NEI = 1 > unjudged = 0.
  - Scheme A vẫn có lý: NEI là tài liệu "giống pool", nên nó giúp mô hình học đặc điểm của pool. Hai hiệu ứng này ngược chiều nhau. Probe ở mục 7 đo trực tiếp scheme C (S/R = 2, unjudged = 1, NEI = 0).
- Khi sắp lại thứ tự bên trong top-10, R@10 không đổi, chỉ R@2, R@5 và B-pref thay đổi. Đề xuất sắp lại theo P(evidentiary) đã có ở `03_reranking…` Đ1. Bản tổng quát hơn: nếu có các xác suất đã hiệu chỉnh p_SR(d), p_NEI(d), p_unj(d), thì giá trị kỳ vọng của việc đặt i trên j theo B-pref tỉ lệ với p_NEI(j)·p_SR(i) − p_NEI(i)·p_SR(j). Có thể dùng quy tắc này để hoán đổi từng cặp kề nhau trong top-10 (CPU, vài dòng mã).

### 4.2 Xử lý nhãn unjudged khi train

| Phương án | Bằng chứng | Áp dụng |
|---|---|---|
| Unjudged = negative (hiện tại) | Cách làm chuẩn. Buckley et al. 2007: pooling ngầm giả định unjudged là non-relevant | Ở **đây** lại đúng với metric, vì unjudged ở test cũng bị tính là trượt. Unjudged *thật sự* relevant không được thưởng điểm nào |
| Bỏ unjudged, chỉ train trên tài liệu đã chấm (condensed list) | Sakai 2007 (condensed list cho **đánh giá**) [gián tiếp]. Yilmaz & Robertson 2009: nhiều query nông tốt hơn ít query sâu [gián tiếp] | Mất tín hiệu "giống pool". Chỉ nên dùng cho mô hình con P(S/R \| judged) |
| Trọng số thấp cho unjudged | Kiểu PU-learning (Jacovi et al. 2019 [gián tiếp]) | Với metric này, giảm trọng số unjudged làm mô hình bớt học pool bias. Kỳ vọng âm hoặc bằng 0 |
| **Phân rã P(judged) × P(S/R \| judged)** | Cai et al. 2022 (CET): học đồng thời mô hình *selection* và mô hình *relevance* để sửa pooling bias [gián tiếp] | Mô hình 1 học "có được chấm không" (khớp R@k, vì unjudged là trượt). Mô hình 2 học S/R với NEI (khớp B-pref, dùng 3k cặp có nhãn). Rẻ, đo được bằng OOF (mục 7) |
| Unbiased LTR (IPS, `lambdarank_unbiased` của XGBoost) | Dành cho bias vị trí trong click log | **Không phù hợp:** bias ở đây là bias chọn tài liệu do pool, không phải bias vị trí. Hơn nữa metric chấm cũng thiên lệch theo đúng cách đó, nên "khử bias" sẽ làm lệch khỏi metric |

**Kết luận câu 3:**
- Không cố khử pooling bias, vì metric thưởng cho việc khớp pool.
- Ba hướng đã đo trong probe (mục 7) đều **âm**:
  - Đặt NEI dưới unjudged (nhãn C): −0.0069.
  - Phân rã selection × relevance: −0.021.
  - Early stopping theo T1: −0.0055.
- `label_gain` nhấn S/R ([0, 1, 7]) cũng −0.0035. Trong khi đó, scheme SR/B của phiên 4 kém scheme A khoảng 0.002–0.005 ở AR.
- Cách hiểu: với dữ liệu này, NEI là một "mức 1" hữu ích vì nó đánh dấu tài liệu nằm trong pool gold. **Giữ scheme A, gain mặc định, early stopping theo NDCG@10.**

### 4.3 Có nên "thưởng" tài liệu giống pool 2025 không?

Có, và mô hình **đang tự làm việc này** qua `minilm_en__rk`. Thêm feature mô phỏng quy trình tạo pool (mục 3.3) là cách tường minh và rẻ. Không nên thêm luật thủ công kiểu "boost nếu nằm trong BM25 top-k", vì LTR đã học trọng số này từ dữ liệu.

### 4.4 Loss tối ưu trực tiếp T1

- **LambdaLoss** (Wang et al., CIKM 2018) [gián tiếp]: LambdaRank là một trường hợp riêng. Loss dẫn xuất từ metric có thể cải thiện có ý nghĩa so với LambdaMART chuẩn.
- **LightGBM:** chỉ cấu hình được `label_gain` và `lambdarank_truncation_level` [đọc]. Discount của NDCG cố định.
- **Cài custom objective** (`fobj`) với |ΔT1| của từng cặp:
  - Mỗi vòng xét các cặp (i trong top-30 hiện tại) × (j khác nhãn), dùng numpy theo từng claim.
  - Ước lượng khoảng 1–3 s/vòng × khoảng 100 vòng × 5 fold, tức khoảng 10–25 phút CPU (chưa đo).
- **Rẻ hơn và nên làm trước:** `feval` = T1 proxy để early stopping. Khi đó số vòng được chọn theo đúng metric.
- Kỳ vọng nhỏ (+0.000–0.005). Lý do: discount của T1 và NDCG@10 khá gần nhau trong top-10, và bằng chứng ở mục 2 cho thấy mô hình đã gần trần của feature.
- **Probe:** `feval` T1 cho **−0.0055**; số vòng dao động 15–115. Trên khoảng 260 claim mỗi fold, T1 quá nhiễu để làm tín hiệu dừng. NDCG@10 mượt hơn nên tốt hơn. Vì vậy custom objective ΔT1 xuống **ưu tiên thấp**.

---

## 5. Câu hỏi 4: chống overfit, giảm phương sai, chọn mô hình

### 5.1 Giảm phương sai

- **Seed/fold bagging:** model test hiện đã là trung bình 5 model fold, tức là bagging theo fold. OOF thì mỗi dòng chỉ có một model. Thêm 3–5 seed (`bagging_fraction`/`feature_fraction` = 0.8 nên seed có tác dụng) giúp OOF phản ánh đúng model nộp và làm giảm phương sai. Bouthillier et al. (MLSys 2021) [gián tiếp]: phương sai do lấy mẫu dữ liệu, khởi tạo và siêu tham số làm thay đổi đáng kể kết luận benchmark.
- **Ghép nhiều ranker** (LGBM + logreg, hoặc LGBM với các label scheme A/SR/B): trung bình z-score trong claim. Các biến thể này hòa nhau trên OOF nhưng mắc lỗi khác nhau.
- **Regularization LightGBM** [đọc docs]:
  - `path_smooth` ("helps prevent overfitting on leaves with few samples").
  - `extra_trees`.
  - `min_data_in_leaf` lớn hơn (100–200).
  - `num_leaves` 7.
  - `monotone_constraints` (+1) cho các điểm cross-encoder thô và z.
  - Tài liệu LightGBM **không nói** monotone constraints có dùng được với `lambdarank` hay không. Probe xác nhận **chạy được** với LightGBM 4.7.0, OOF trung tính (−0.0013). Lợi ích chính của monotone là chống các nhánh vô lý khi phân phối điểm ở test lệch so với train (do view dịch hoặc độ dài), không hẳn là tăng OOF.
  - Probe các tùy chọn regularization khác: `num_leaves` 7 +0.0025; `path_smooth` 10 −0.0006; `min_data_in_leaf` 200 −0.0021; `extra_trees` −0.0047; bag 5 seed −0.0010. Không cái nào có ý nghĩa thống kê.
- **Logreg:** tune C ∈ {0.03, 0.1, 0.3, 1} bằng nested CV. Có thể thêm tương tác `lang_ar × top-feature`.

### 5.2 Nested CV và chọn mô hình

- Cawley & Talbot 2010 (JMLR) [gián tiếp]: overfit trong khâu chọn mô hình có thể **lớn ngang** chênh lệch giữa các thuật toán. Chọn nhiều biến thể trên cùng OOF rồi báo điểm OOF tốt nhất là ước lượng lạc quan.
- Thực hành cho v3:
  - Siêu tham số **liên tục** (λ của cross-language, trọng số blend, C): chọn bằng nested CV. Mỗi outer fold chọn λ trên 4 fold còn lại, rồi báo OOF của outer fold.
  - Lựa chọn **rời rạc** (dùng biến thể nào): đặt sẵn một quy tắc mặc định, ví dụ "giữ mô hình đơn giản hơn trừ khi CI90 của chênh lệch nằm hẳn trên 0 ở **cả hai** ngôn ngữ".

### 5.3 Kiểm định thống kê khi chênh lệch nhỏ hơn một claim

- Urbano, Lima, Hanjalic (SIGIR 2019) [đọc phần kết luận]:
  - "both the t-test and the permutation test maintain errors at the nominal α level remarkably well".
  - "we strongly recommend the use of the t-test … and the permutation test for others".
  - Bootstrap-shift "does not behave well unless the sample size is large".
- Với 658 claim mỗi ngôn ngữ, mẫu đủ lớn nên bootstrap CI vẫn dùng được. Nên báo **thêm** paired t-test hoặc permutation test để đối chiếu.
- **Không cộng gộp AR và DE như hai mẫu độc lập.** AR và DE là cùng claim, nên các chênh lệch tương quan với nhau. Kiểm định gộp phải ghép cặp theo `claim_id`, tức lấy trung bình chênh lệch AR và DE của mỗi claim. Probe ở mục 7 đã làm theo cách này.
- **Độ phân giải:**
  - Một claim với R = 2 đổi một hit ở R@2 làm T1 của claim đó đổi 0.125, tức trung bình ngôn ngữ đổi khoảng 0.00019.
  - Độ lệch chuẩn của chênh lệch theo claim giữa hai biến thể LTR thường khoảng 0.05–0.10, nên SE của trung bình khoảng 0.002–0.004.
  - Như vậy, chênh lệch dưới khoảng 0.004 gần như không thể phân biệt. Đó đúng là vùng của `ltr_all`, `logreg_all` và `ltr_all_SR`.
- **Quy tắc ra quyết định đề xuất:** chọn biến thể mới khi (a) chênh lệch gộp theo claim có CI90 > 0 **và** (b) không ngôn ngữ nào có Δ < −0.003. Nếu không đạt thì giữ mô hình ghép (ensemble), vì ghép hiếm khi tệ hơn thành phần tốt nhất.

---

## 6. Câu hỏi 5: có nên thay cả kiến trúc "pool → scorer → LTR"?

| Hướng | Bằng chứng | Đánh giá trong 19 ngày, 2×T4 |
|---|---|---|
| LLM listwise trên top-20 (có hoặc không có feature) | RankZephyr 7B ngang hoặc hơn RankGPT-4 trên DL19/20 [gián tiếp]. akiepura (ClimateCheck 2025) +0.047 với GPT-4.1 (`03_reranking…` mục 2.5). Chưa có số cho mô hình mở cỡ T4 trên bài toán claim khoa học xuyên ngữ | Chỉ thay đổi R@2/R@5 và B-pref (R@10 giữ nguyên nếu chỉ sắp lại top-10). Mô hình 7B chạy trên T4 với 176 × 2 claim test là khả thi, nhưng chấm OOF trên 1,560 claim train để **kiểm chứng** thì tốn nhiều GPU. Rủi ro: model này không học pool bias. **P2** |
| Distill LTR (hoặc ensemble) vào một cross-encoder | Margin-MSE (Hofstätter et al. 2020) [gián tiếp]; Rank-DistiLLM (`03_reranking…` Đ4) | Teacher là LTR OOF: nhãn mềm phủ cả cặp unjudged. Nhưng student chỉ lặp lại những gì LTR đã biết. Lợi ích chính là có thêm một feature đa dạng cho chính LTR. Tốn một phiên GPU. **P2**, chỉ nên làm nếu fine-tune BGE theo công thức đội thắng (P1.2 cũ) không kịp |
| Tăng độ sâu pool hoặc thêm view | Recall pool@280 0.649/0.710, @600 0.738/0.795 [repo] | Đây là **trần** của mọi LTR: khoảng 35% (AR) cặp S/R không bao giờ vào được top-10. Ngoài phạm vi file này, nhưng mọi đề xuất trong file này đều tăng ít hơn nâng trần recall |
| Thay LTR bằng LLM pointwise trên toàn pool | Qwen3-Reranker-4B đã là feature | Không. LLM đã nằm trong feature, và LTR ghép nó tốt hơn dùng riêng (`rrf_v2_qwen` 0.316 so với `ltr_qwen` 0.357) |

**Kết luận câu 5:** không thay kiến trúc. Khung "pool → scorer → LTR" đang tăng đều theo mỗi scorer mới: `ltr_qwen` → `ltr_all` → `ltr_ft` → `ltr_ft_nliFT`, TB 0.357 → 0.375 → 0.379 → 0.381. Thời gian còn lại nên dùng cho (a) recall của pool, (b) scorer mới tốt hơn, (c) các cải tiến CPU ở mục 8.

---

## 7. Probe OOF cục bộ trên dữ liệu thật (phiên 4)

### 7.1 Thiết lập

- **Trạng thái:** kiểm chứng sơ bộ trên dữ liệu thật, chạy **ngoài notebook**. Chưa cài vào `v3_src`, chưa nộp.
- **Dữ liệu:**
  - `outputs/results (1)/v3_store/features.parquet` (phiên 4, view `nllb13`, 535,360 dòng; train có 436,800 dòng).
  - Judgments đầy đủ từ `data/raw/claims/{ar,de}/train.parquet` để tính đúng R (gồm cả các cặp S/R nằm ngoài pool).
- **Fold:** giữ cột `fold` có sẵn (5 fold theo `claim_id`, SEED 27). Early stopping trên fold (f+1) mod 5, giống `10_experiments.py`.
- **Môi trường:** LightGBM 4.7.0, scikit-learn 1.9.1 (venv tạm qua `uv`, không đụng môi trường của dự án). Script nằm trong scratchpad của phiên, không lưu vào repo.
- **Tái lập:**

  | | Probe | Manifest |
  |---|---|---|
  | `ltr_all` | 0.3596 / 0.3888 | 0.3611 / 0.3880 |
  | `logreg_all` | 0.3625 / 0.3860 | 0.3629 / 0.3872 |
  | `ltr_ft_nliFT` | 0.3688 / 0.3948 | 0.3658 / 0.3952 |

  Sai lệch ≤ 0.003, nhiều khả năng do khác phiên bản LightGBM hoặc số luồng. **Mốc so sánh ở mục này là bản chạy lại `ltr_ftn` = 0.3818 TB.**
- **Kiểm định:**
  - Paired bootstrap 2,000–4,000 mẫu, CI 90%, tính riêng cho AR và DE.
  - Thêm cột "gộp" ghép cặp theo `claim_id` (lấy trung bình chênh lệch AR và DE của mỗi claim), kèm paired t.
  - Khoảng 20 biến thể được thử, nên ở mức CI90 có thể có khoảng 2 kết quả dương giả. Vì vậy chỉ tin những kết quả có |t| ≳ 2.5 hoặc nhất quán qua nhiều cấu hình.

### 7.2 Kết quả

| Biến thể | TB | Δ AR [CI90] | Δ DE [CI90] | Δ gộp theo claim [CI90], t |
|---|---:|---|---|---|
| **Mốc `ltr_ftn`** (LGBM, ALL + bgeft + nliFT, 59 feature) | 0.3818 | — | — | — |
| `lr_ftn` (logreg, cùng feature) | 0.3792 | −0.0021 [−0.009, +0.005] | −0.0031 [−0.012, +0.006] | −0.0026 [−0.009, +0.004], −0.70 |
| logreg C = 0.1 | 0.3791 | | | −0.0027, −0.72 |
| `rank_xendcg` | 0.3819 | | | +0.0001, 0.03 |
| LGBM bag 5 seed (1–5, trung bình hạng) | 0.3808 | −0.0032 | +0.0012 | −0.0010 [−0.005, +0.003], −0.42 |
| **Blend LGBM + logreg** (z + z trong claim) | **0.3862** | +0.0033 [−0.001, +0.008] | +0.0055 [+0.000, +0.011] | **+0.0044 [+0.0006, +0.0083], 1.94** |
| `label_gain` [0, 1, 7] | 0.3783 | −0.0005 | −0.0065 [−0.013, −0.000] | −0.0035 [−0.008, +0.001], −1.34 |
| Nhãn C (S/R = 2, unjudged = 1, NEI = 0) | 0.3749 | −0.0038 | −0.0099 | −0.0069 [−0.015, +0.001], −1.44 |
| Phân rã P(J)·P(S/R \| J), logreg | 0.3608 | −0.0161 | −0.0260 | **−0.0210 [−0.030, −0.012], −3.81** |
| `num_leaves` = 7 | 0.3844 | +0.0038 | +0.0013 | +0.0025 [−0.002, +0.007], 0.96 |
| `min_data_in_leaf` = 200 | 0.3798 | | | −0.0021, −0.77 |
| `path_smooth` = 10 | 0.3813 | | | −0.0006, −0.20 |
| `extra_trees` | 0.3771 | −0.0070 | −0.0024 | −0.0047 [−0.010, +0.001], −1.46 |
| `lambdarank_truncation_level` = 12 | 0.3808 | | | −0.0010, −0.34 |
| Monotone (+1 cho 22 cột điểm/z, −1 cho `__gap`) | 0.3806 | | | −0.0013 [−0.005, +0.003], −0.50 |
| + 7 feature QPP/đồng thuận | 0.3767 | −0.0083 | −0.0020 | −0.0052 [−0.010, −0.000], −1.73 |
| Early stopping theo T1 (`feval`) | 0.3763 | −0.0054 | −0.0057 | −0.0055 [−0.010, −0.001], −2.27 |
| CC 7 z-score, coordinate ascent tối ưu T1 (nested) | 0.3691 | −0.0114 | −0.0141 | −0.0128 [−0.020, −0.005], −2.85 |
| **Cross-language** `ltr_ftn` + λ·z(bản song song), λ chọn nested theo ngôn ngữ | **0.3906** | **+0.0124 [+0.004, +0.021]** | +0.0051 [−0.003, +0.013] | **+0.0088 [+0.003, +0.015], 2.42** |
| Cross-language, λ cố định 0.25 | 0.3908 | +0.0129 [+0.007, +0.019] | +0.0052 [−0.003, +0.013] | +0.0091 [+0.004, +0.014], 2.94 |
| **Cross-language trên blend**, λ nested | **0.3909** | **+0.0159 [+0.007, +0.025]** | +0.0022 [−0.004, +0.009] | **+0.0091 [+0.003, +0.015], 2.49** |

Ghi chú:

- **Cross-language:**
  - λ được chọn ở AR là {0.5, 0.75, 1, 1.5}, ở DE là {0, 0.25}. Nghĩa là ngôn ngữ yếu (AR) hưởng lợi nhiều từ ngôn ngữ mạnh (DE), còn chiều ngược lại gần như không.
  - Khoảng **50%** abstract trong pool AR không có trong pool DE (hai pool khác nhau vì truy hồi qua bản dịch khác nhau). Trong probe, các tài liệu này nhận z bằng min của claim.
  - R@2 của AR tăng 0.289 → 0.303–0.312; R@10 của AR tăng 0.444 → 0.460.
- **Seed:** bag 5 seed khác (0.3808) so với seed 27 (0.3818) cho thấy nhiễu do seed khoảng ±0.001–0.003. Không có lợi ích trung bình trên OOF. Model test thì vốn đã là trung bình 5 fold.
- **Early stopping theo T1** dừng ở 15–115 vòng, dao động mạnh. T1 trên fold kế tiếp nhiễu hơn NDCG@10, nên số vòng bị chọn theo nhiễu.
- **Phân rã P(J) × P(S/R | J):** P(S/R | J) chỉ học từ khoảng 3k cặp, và lỗi của hai mô hình nhân lên. Thứ hạng vì thế kém hơn một mô hình học trực tiếp với nhãn có thứ tự.
- **CC:** trọng số học được gần như chỉ có `minilm_en__z` (1–2), cùng `bgeft_en__z`, `qwen4__z`, `nliFT_evid__z` mỗi cái khoảng 0.25. Đây là một mốc mạnh và dễ diễn giải cho system paper.

### 7.3 Điều chỉnh nhận định ở các mục trên theo probe

- Mục 3.2 (QPP/đồng thuận): kỳ vọng ban đầu là +0.000–0.005, đo được **−0.005**. Bỏ.
- Mục 4.1–4.2 (đặt NEI dưới unjudged, phân rã): đo được **âm**. Giữ scheme A.
- Mục 4.4 (`feval` T1): **âm**. Không nên viết custom objective ΔT1 trừ khi còn thừa thời gian. Lý do: metric T1 trên khoảng 260 claim mỗi fold quá nhiễu để làm tín hiệu chọn mô hình hoặc tối ưu trực tiếp.
- Mục 5.1 (monotone): chạy được với `lambdarank`, OOF trung tính. Chỉ dùng nếu lo phân phối điểm ở test bị lệch.

---

## 8. Đề xuất áp dụng (xếp theo ưu tiên)

Kỳ vọng ghi theo OOF T1 trung bình AR/DE, so với `ltr_ft_nliFT`. Mọi kiểm chứng làm trên OOF bằng paired bootstrap ghép theo `claim_id` (Đ3). **Không chọn cấu hình bằng điểm Codabench.**

### Đ1. Ranker `blend`: LightGBM LambdaRank + logreg, cộng z-score trong claim — **P0**

- **Căn cứ:** probe +0.0044 [+0.0006, +0.0083], dương ở cả AR và DE. Bằng chứng ngoài: ghép các mô hình hòa nhau nhưng mắc lỗi khác nhau thường giảm phương sai (mục 2.2, 5.1).
- **Kỳ vọng:** +0.002 đến +0.005.
- **Chi phí:** CPU, dưới 1 phút; không tốn GPU.
- **Độ khó:** thấp.
- **Cách sửa:** `notebooks/archive/v3_src/10_experiments.py`.
  - Thêm `ranker="blend"`, gọi lại `run_learned` cho hai thành phần.
  - Lấy `z` trong claim (theo `GIDS`) của điểm OOF và của điểm test, rồi cộng lại (trọng số 1 : 1, không tune).
  - `01_config.py`: thêm thí nghiệm `blend_ft_nliFT`.
- **Rủi ro:** t ≈ 1.9 trong khoảng 20 biến thể, nên có thể là dương giả. Không có rủi ro rò nhãn, vì hai thành phần đều là OOF theo cùng fold.
- **Kiểm chứng:**
  - Chạy lại với 3 seed LGBM (27, 1, 2). Giữ blend khi CI90 gộp theo claim > 0 ở ít nhất 2/3 seed và không ngôn ngữ nào có Δ < −0.003.
  - Nếu không đạt, vẫn có thể giữ blend vì nó không tệ hơn thành phần tốt nhất, nhưng phải ghi rõ trong `PROGRESS.md` là "không khác biệt".

### Đ2. Fusion cross-language (AR ↔ DE cùng `claim_id`) — **P0 để hỏi ban tổ chức và đo; chỉ nộp khi được phép**

- **Căn cứ:**
  - Judgments AR và DE giống hệt nhau (780/780 claim). Tập `claim_id` test trùng nhau (kiểm tra trong `03_data.py`).
  - Probe: λ nested cho +0.0088 [+0.003, +0.015]; AR +0.012 đến +0.016 (CI > 0); DE +0.002 đến +0.005.
  - Văn liệu về fusion nhiều biến thể truy vấn và nhiều nguồn dịch (mục 3.5).
- **Kỳ vọng:** +0.008 đến +0.010 TB, chủ yếu ở AR.
- **Chi phí:** CPU, vài giây.
- **Độ khó:** thấp.
- **Cách sửa:** `10_experiments.py` (hậu xử lý điểm sau `run_learned`: merge theo `(claim_id, abstract_id)` với ngôn ngữ còn lại, điền min z của claim khi bản song song không có tài liệu đó; λ riêng cho mỗi ngôn ngữ, chọn bằng nested CV). Có thể cần sửa `12_export.py` để ghi rõ trong manifest là đã dùng bản song song.
- **Rủi ro:**
  1. **Luật.** Trang task chỉ cấm claim tiếng Anh. Hai ngôn ngữ được "scored and ranked separately", nên ban tổ chức có thể coi việc dùng claim DE cho track AR là trái tinh thần cuộc thi. Phải gửi câu hỏi cho ban tổ chức (Codabench forum hoặc email) và ghi câu trả lời vào `PROGRESS.md`. Nếu không có câu trả lời trước khoảng 2026-12-30, **không nộp** biến thể này làm lần nộp cuối.
  2. Model test được train trên cả hai ngôn ngữ, nên không có rò nhãn test. Ở OOF, điểm của bản song song cũng là OOF (cùng fold).
- **Mở rộng nếu được phép:**
  - Khoảng 50% pool AR khác pool DE. Hợp pool AR ∪ DE có thể nâng trần recall của AR.
  - Đo trước bằng CPU: lấy `candidate_recall_curve` trên pool hợp (cần `POOL` của cả hai ngôn ngữ trong `06_pool.py`). Sau đó mới quyết định có chấm scorer thêm cho phần tài liệu mới hay không (GPU).
- **Kiểm chứng:**
  - Nested CV cho λ (đã làm trong probe).
  - Báo cáo riêng AR và DE.
  - Kiểm tra không có claim nào bị kéo xuống quá 0.1 so với mốc. Đây là phân tích rủi ro theo query, theo tinh thần risk-reward của Benham & Culpepper.

### Đ3. Giao thức chọn mô hình và dọn hàng đợi — **P1**

- **Căn cứ:** Urbano et al. 2019 (t-test và permutation test đáng tin; bootstrap-shift chỉ ổn khi mẫu lớn). Cawley & Talbot 2010 (overfit khi chọn mô hình). Probe: phần lớn biến thể nằm trong ±0.005.
- **Thay đổi:** sửa `10_experiments.py::paired_bootstrap`.
  - Thêm chế độ "gộp theo `claim_id`" (trung bình chênh lệch AR và DE của mỗi claim) và paired t-test.
  - Ghi vào manifest cả số lượng biến thể đã so sánh.
  - Tham số liên tục (λ của Đ2, trọng số blend nếu có) chỉ được chọn bằng nested CV.
- **Gỡ khỏi hàng đợi** (đã có bằng chứng âm hoặc hòa):
  - Nhãn `SR`/`B`/C, `label_gain` tùy biến, phân rã P(J)·P(S/R | J).
  - `feval` T1 và custom objective ΔT1.
  - Feature QPP/đồng thuận.
  - `extra_trees`, `min_data_in_leaf` 200, bag seed (đứng riêng).
  - `ltr_no_ret`.
- **Chi phí:** dưới 1 giờ code; CPU không đáng kể. **Độ khó:** thấp. **Rủi ro:** không.
- **Kiểm chứng:** chạy lại bảng mục 7.2 trong notebook và đối chiếu Δ với probe (sai lệch ≤ 0.003).

### Đ4. `num_leaves` = 7 + monotone cho blend — **P2**

- **Căn cứ:** `num_leaves` 7 cho +0.0025 (không có ý nghĩa); monotone trung tính. Cả hai giảm bậc tự do, có ích nếu phân phối điểm ở test lệch (ví dụ khi đổi view hoặc độ sâu cascade).
- **Kỳ vọng:** 0 đến +0.003.
- **Chi phí:** CPU. **Độ khó:** thấp.
- **Cách sửa:** `01_config.py` (`LGBM_PARAMS`) và `10_experiments.py`: tự sinh `monotone_constraints` từ tên cột (+1 cho điểm thô và `__z` của scorer, −1 cho `__gap`, 0 cho phần còn lại).
- **Rủi ro:** ràng buộc sai dấu với feature `__rk`. Lưu ý `__rk` là hạng phần trăm, nhỏ là tốt, nên dấu phải là −1.
- **Kiểm chứng:** như Đ1. Chỉ giữ nếu không làm giảm blend.

### Đ5. Feature "mô phỏng pool 2025": hạng BM25 → MiniLM trên view EN — **P2**

- **Căn cứ:** `minilm_en__rk` áp đảo importance. Pool gold được tạo bằng BM25 → MiniLM-L12. CC thu được gần hết lợi ích của LTR chỉ nhờ MiniLM.
- **Kỳ vọng:** 0 đến +0.005 (chưa đo).
- **Chi phí:** GPU, chấm MiniLM trên BM25 top-1000 của khoảng 1,912 truy vấn, ước lượng khoảng 30–60 phút trên T4 (chưa đo). Hoặc làm bằng CPU nếu chỉ dùng phần giao với pool.
- **Độ khó:** trung bình.
- **Cách sửa:** `07_scorers.py` (thêm scorer, cache theo shard), `09_features.py` (thêm cột `poolsim_rank`, `ELIGIBLE_DEPTH`).
- **Rủi ro:** trùng thông tin với `minilm_en__rk`; tốn GPU trong lúc GPU đang dành cho recall và fine-tune.
- **Kiểm chứng:** OOF, so với blend.

### Đ6. LLM listwise trên top-20 / distill LTR vào cross-encoder — **P3**

- **Căn cứ:** mục 6. Chỉ tác động tới R@2/R@5/B-pref. Kiểm chứng trên 1,560 claim OOF tốn nhiều GPU.
- **Khuyến nghị:** chỉ làm khi GPU rảnh, sau các việc tăng recall. Nếu làm, đưa điểm LLM vào LTR như **một feature nữa** (như Qwen hiện nay), không dùng nó để thay LTR.

### Bảng tóm tắt

| # | Việc | Kỳ vọng ΔT1 TB | Chi phí | Độ khó | File | Rủi ro chính | Trạng thái |
|---|---|---|---|---|---|---|---|
| Đ1 | Ranker `blend` LGBM + logreg | +0.002 đến +0.005 | CPU < 1 phút | Thấp | `10_experiments.py`, `01_config.py` | Dương giả (t ≈ 1.9) | Đề xuất; probe ngoài notebook |
| Đ2 | Fusion cross-language AR ↔ DE | +0.008 đến +0.010 (AR +0.012 đến +0.016) | CPU vài giây | Thấp | `10_experiments.py`, `12_export.py` | **Luật**: phải hỏi ban tổ chức | Đề xuất; probe ngoài notebook |
| Đ3 | Giao thức thống kê + dọn hàng đợi | 0 (tránh chọn nhầm) | < 1 giờ code | Thấp | `10_experiments.py` | Không | Đề xuất |
| Đ4 | `num_leaves` 7 + monotone | 0 đến +0.003 | CPU | Thấp | `01_config.py`, `10_experiments.py` | Sai dấu ràng buộc | Đề xuất; probe trung tính |
| Đ5 | Feature mô phỏng pool BM25 → MiniLM | 0 đến +0.005 | GPU khoảng 30–60 phút | Trung bình | `07_scorers.py`, `09_features.py` | Trùng tín hiệu, tốn GPU | Đề xuất |
| Đ6 | LLM listwise top-20 / distill | Chưa rõ | GPU lớn | Cao | Mới | Không kiểm chứng kịp | Đề xuất, ưu tiên thấp |

---

## 9. Không nên làm

- Neural LTR trên feature (allRank, SetRank, DASALC, transformer listwise): dữ liệu ít hơn benchmark mà ở đó chúng chỉ ngang hoặc hơn nhẹ GBDT (mục 2).
- Unbiased LTR kiểu IPS hoặc `lambdarank_unbiased`: sai loại bias, và metric chấm cũng thiên lệch theo đúng cách đó (mục 4.2).
- Giảm trọng số hoặc bỏ hẳn unjudged trong ranker chính: làm mất tín hiệu "giống pool" mà metric thưởng.
- Chọn giữa `ltr_all`, `logreg_all`, `ltr_all_SR`, `ltr_no_ret` bằng điểm Codabench: OOF không phân biệt được các biến thể này. Chênh lệch trên test (ví dụ +0.009 của `ltr_no_ret`) là nhiễu, như mục 14-12 của `PROGRESS.md` đã ghi.
- TabPFN hoặc AutoML trên 437k dòng: vượt giới hạn mẫu, và mô hình pointwise trên tập con không tối ưu thứ hạng.
- Các biến thể đã cho kết quả âm trong probe (mục 7):
  - Nhãn C (NEI < unjudged).
  - Phân rã P(judged) × P(S/R | judged).
  - Early stopping theo T1.
  - Feature QPP/đồng thuận.
  - `extra_trees`.
  - Custom objective ΔT1, vì `feval` T1 đã thất bại.
- Nộp fusion cross-language làm lần nộp cuối khi chưa có xác nhận của ban tổ chức.

---

## 10. Tài liệu tham khảo

Ký hiệu: [đọc] đã đọc trực tiếp; [gián tiếp] chỉ đọc abstract, metadata hoặc bài trích dẫn lại.

1. Pobrotyn, P. et al. (2020). *Context-Aware Learning to Rank with Self-Attention.* SIGIR eCom'20. https://arxiv.org/abs/2005.10084 [đọc PDF: Table 1, 3]
2. Qin, Z. et al. (2021). *Are Neural Rankers still Outperformed by Gradient Boosted Decision Trees?* ICLR 2021. https://research.google/pubs/are-neural-rankers-still-outperformed-by-gradient-boosted-decision-trees/ [gián tiếp: abstract; con số 4/9 trích lại từ DenoiseRank https://arxiv.org/abs/2604.20852]
3. Pang, L. et al. (2020). *SetRank: Learning a Permutation-Invariant Ranking Model for Information Retrieval.* SIGIR 2020. https://arxiv.org/abs/1912.05891 [gián tiếp]
4. Jagerman, R. et al. (2022). *Rax: Composable Learning-to-Rank using JAX.* KDD 2022. https://research.google/pubs/rax-composable-learning-to-rank-using-jax/ ; https://github.com/google/rax [gián tiếp]
5. Wang, X., Li, C., Golbandi, N., Bendersky, M., Najork, M. (2018). *The LambdaLoss Framework for Ranking Metric Optimization.* CIKM 2018. https://research.google/pubs/the-lambdaloss-framework-for-ranking-metric-optimization/ [gián tiếp]
6. Bruch, S. (2021). *An Alternative Cross Entropy Loss for Learning-to-Rank.* WWW. https://arxiv.org/abs/1911.09798 [gián tiếp: abstract]
7. LightGBM Parameters (`lambdarank_truncation_level`, `label_gain`, `rank_xendcg`, `monotone_constraints`, `path_smooth`, `extra_trees`). https://lightgbm.readthedocs.io/en/latest/Parameters.html [đọc]
8. XGBoost, *Learning to Rank* tutorial. https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html [đọc]
9. Tax, N., Bockting, S., Hiemstra, D. (2015). *A cross-benchmark comparison of 87 learning to rank methods.* IPM 51(6). https://research.utwente.nl/en/publications/a-cross-benchmark-comparison-of-87-learning-to-rank-methods/ [gián tiếp]
10. Metzler, D., Croft, W. B. (2007). *Linear feature-based models for information retrieval.* Information Retrieval 10. https://link.springer.com/doi/10.1007/s10791-006-9019-z [gián tiếp]
11. Bruch, S., Gai, S., Ingber, A. (2023). *An Analysis of Fusion Functions for Hybrid Retrieval.* TOIS. (đã dẫn trong `../2026-12-11/03_reranking_and_verification.md`)
12. Zhang, Y., Hu, C., Liu, Y., Fang, H., Lin, J. (2021). *Learning to Rank in the Age of Muppets.* SustaiNLP. https://aclanthology.org/2021.sustainlp-1.8 ; Hu, C. (2022), luận văn, https://uwspace.uwaterloo.ca/handle/10012/18183 [gián tiếp]
13. Team "www" (2022). *A Semantic Alignment System for Multilingual Query-Product Retrieval* (KDD Cup 2022 ESCI). https://arxiv.org/abs/2208.02958 [gián tiếp]
14. Hollmann, N. et al. (2025). *Accurate predictions on small data with a tabular foundation model.* Nature 637. https://pubmed.ncbi.nlm.nih.gov/39780007/ [gián tiếp]
15. Markovits, G., Shtok, A., Kurland, O., Carmel, D. (2012). *Predicting query performance for fusion-based retrieval.* CIKM. https://dblp.org/rec/conf/cikm/MarkovitsSKC12.html [gián tiếp]
16. Hofstätter, S. et al. (2020). *Improving Efficient Neural Ranking Models with Cross-Architecture Knowledge Distillation* (Margin-MSE). https://arxiv.org/abs/2010.02666 [gián tiếp: abstract]
17. Buckley, C., Dimmick, D., Soboroff, I., Voorhees, E. (2007). *Bias and the limits of pooling for large collections.* Information Retrieval. https://www.nist.gov/publications/bias-and-limits-pooling-large-collections [gián tiếp]
18. Büttcher, S., Clarke, C., Yeung, P., Soboroff, I. (2007). *Reliable information retrieval evaluation with incomplete and biased judgements.* SIGIR. https://www.nist.gov/publications/reliable-information-retrieval-evaluation-incomplete-and-biased-judgements [gián tiếp]
19. Sakai, T. (2007). *Alternatives to Bpref.* SIGIR. https://doi.org/10.1145/1277741.1277756 [gián tiếp]
20. Aslam, J. et al. (2009). *Document selection methodologies for efficient and effective learning-to-rank.* SIGIR. https://khoury.northeastern.edu/home/vip/teach/IRcourse/6_ML/slides/sigir09.slides.pdf [gián tiếp: slide]
21. Yilmaz, E., Robertson, S. (2009). *Deep versus shallow judgments in learning to rank.* SIGIR. https://dblp.uni-trier.de/rec/conf/sigir/YilmazR09.html [gián tiếp]
22. Cai, Y. et al. (2022). *Hard Negatives or False Negatives: Correcting Pooling Bias in Training Neural Ranking Models.* https://arxiv.org/abs/2209.05072 [gián tiếp: abstract]
23. Jacovi, A. et al. (2019). *Scalable Evaluation and Improvement of Document Set Expansion via Neural Positive-Unlabeled Learning.* https://arxiv.org/abs/1910.13339 [gián tiếp]
24. Arabzadeh, N., Vtyurina, A., Yan, X., Clarke, C. (2021). *Shallow pooling for sparse labels.* https://arxiv.org/abs/2109.00062 [gián tiếp]
25. Benham, R., Mackenzie, J., Moffat, A., Culpepper, J. S. (2019). *Boosting Search Performance Using Query Variations.* TOIS. https://arxiv.org/abs/1811.06147 [gián tiếp]
26. Braschler, M. (2004). *Combination approaches for multilingual text retrieval.* Information Retrieval 7. https://link.springer.com/content/pdf/10.1023/B:INRT.0000009444.89549.90.pdf [gián tiếp]
27. Jacob, V. et al. (2023). *Simple Yet Effective Neural Ranking and Reranking Baselines for Cross-Lingual Information Retrieval.* https://arxiv.org/abs/2304.01019 [gián tiếp]
28. Urbano, J., Lima, H., Hanjalic, A. (2019). *Statistical Significance Testing in Information Retrieval: An Empirical Analysis of Type I, Type II and Type III Errors.* SIGIR. https://arxiv.org/abs/1905.11096 [đọc: phần kết luận]
29. Cawley, G., Talbot, N. (2010). *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation.* JMLR 11. https://www.jmlr.org/papers/v11/cawley10a.html [gián tiếp: abstract]
30. Bouthillier, X. et al. (2021). *Accounting for Variance in Machine Learning Benchmarks.* MLSys. https://arxiv.org/abs/2103.03098 [gián tiếp]
31. Pradeep, R., Sharifymoghaddam, S., Lin, J. (2023). *RankZephyr.* https://arxiv.org/abs/2312.02724 [gián tiếp]
32. *DenoiseRank: Learning to Rank by Diffusion Models* (2026), Table 1 (NDCG@5/10 của λMART_GBM và DASALC trên Web30K/Yahoo/Istella). https://arxiv.org/html/2604.20852v1 [đọc: Table 1]
33. ClimateCheck shared task, NSLP-SDP 2027 (quy tắc đầu vào và bảng xếp hạng tách theo ngôn ngữ). https://nfdi4ds.github.io/nslp-sdp-2027/docs/climatecheck_shared_task.html [đọc]

Dữ liệu và artefact trong repo đã dùng: `outputs/results (1)/submissions/manifest-cc27-v3.0.0-20261215T114613098033Z.json`, `outputs/results (1)/v3_store/features.parquet`, `data/raw/claims/{ar,de}/train.parquet`, `notebooks/archive/v3_src/{01_config,03_data,06_pool,09_features,10_experiments}.py`.
