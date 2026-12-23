# Đề xuất phiên 4: tăng recall của pool ứng viên

- **Ngày:** 17-12-2026.
- **Trạng thái:** phân tích offline trên dữ liệu thật (train, CV 5 fold theo `claim_id`). Đã đo recall của pool. **Chưa cài đặt vào notebook, chưa đo Task 1, chưa nộp.**
- **Mã và kết quả thô:** [`scripts/pool_recall/`](../../scripts/pool_recall/). JSON kết quả nằm trong `scripts/pool_recall/results/`.

## 1. Bối cảnh

Ở phiên 3 (`nllb13`), pool 280 ứng viên chỉ chứa 64.8% (AR) và 71.0% (DE) cặp gold S/R của train. Ranker không thể đưa một tài liệu lên top 10 nếu tài liệu đó không có trong pool. Đây là giới hạn lớn nhất hiện thấy của v3.

Đổi view từ `nllb600` sang `nllb13` tăng recall của pool khoảng +0.03. Trên test, mức này đi kèm Task 1 tăng khoảng +0.015.

## 2. Cách đo

- Dựng lại 4 nhánh truy hồi của phiên 3 trên máy local, từ cache Kaggle: chỉ mục BM25, vector e5 của corpus và bản dịch `nllb13`. Mỗi nhánh lấy tới độ sâu 2000.
- Corpus local khớp thứ tự với cache: cosine giữa vector encode lại và vector trong cache ≈ 1.0000.
- Tái tạo đúng số của manifest phiên 3: pool@280 AR 0.6481 (manifest 0.6489), DE 0.7101 (0.7101); @600 AR 0.7381 (0.7381), DE 0.7955 (0.7951). Chênh lệch nhỏ đến từ fp32 trên CPU so với fp16 trên T4.
- Thước đo: recall scheme A (S/R là relevant), trung bình theo claim, trên 658 claim train có S/R mỗi ngôn ngữ.
- Mọi lựa chọn đều làm bằng CV 5 fold theo `claim_id` trên train (seed 27). Không dùng test hay Codabench.

## 3. Kết quả

### 3.1 Tài liệu bị trượt nằm ở đâu

Recall khi lấy **hợp** của 4 nhánh ở cùng độ sâu d:

| d | 100 | 280 | 600 | 1000 | 2000 |
|---|---:|---:|---:|---:|---:|
| AR | 0.637 | 0.768 | 0.849 | 0.894 | 0.940 |
| DE | 0.687 | 0.807 | 0.880 | 0.923 | 0.954 |
| Số tài liệu duy nhất (TB) | 317 | 861 | 1,801 | 2,945 | 5,717 |

Phân loại các cặp gold theo việc có vào pool hiện tại (@280) hay không:

| | Trong pool | Ngoài pool, nhưng hạng ≤ 280 ở ít nhất một nhánh | Hạng tốt nhất 281–600 | 601–2000 | Ngoài top 2000 của mọi nhánh |
|---|---:|---:|---:|---:|---:|
| AR | 1,181 | **232** | 152 | 175 | 110 |
| DE | 1,286 | **197** | 135 | 145 | 87 |

Số claim không có cặp gold nào trong pool: AR 102/658, DE 77/658.

**Kết luận:** phần lớn tài liệu bị trượt đã được ít nhất một nhánh tìm thấy, nhưng bị bước gộp nhánh loại ra. Đây là lỗi của cách gộp (RRF k=40 cộng quota 35), không phải lỗi của truy hồi.

Một điểm yếu riêng: nhánh `dense_orig` (e5 trên claim gốc) của AR chỉ đạt recall@600 = 0.277, so với 0.492 ở DE.

### 3.2 So sánh các cách gộp (recall của pool, CV 5 fold)

| Cách gộp | AR @280 | DE @280 | AR @400 | DE @400 | AR @600 | DE @600 |
|---|---:|---:|---:|---:|---:|---:|
| Hiện tại (RRF k=40, trọng số cố định, quota 35) | 0.648 | 0.710 | 0.691 | 0.741 | 0.738 | 0.795 |
| RRF, grid trọng số/k/quota chọn bằng CV | 0.693 | 0.729 | — | — | — | — |
| + nhánh BM25-PRF (RM3, 10 từ từ top-10) | 0.662 | 0.730 | — | — | 0.757 | 0.811 |
| + Rocchio cho `dense_orig` (m=10, β=1) | 0.662 | 0.731 | — | — | 0.759 | 0.810 |
| **Logistic regression trên feature nhánh** (union độ sâu 1000) | **0.728** | **0.761** | **0.764** | **0.802** | **0.799** | **0.835** |
| Logreg + nhánh PRF và Rocchio | 0.724 | 0.766 | 0.763 | 0.805 | 0.807 | 0.843 |
| Logreg, mô hình riêng từng ngôn ngữ | 0.723 | 0.761 | 0.760 | 0.802 | 0.800 | 0.837 |
| GBDT (HistGradientBoosting) | 0.695 | 0.734 | 0.732 | 0.782 | 0.766 | 0.809 |

- **Feature của logreg:** với mỗi nhánh, gồm log hạng, cờ có mặt, điểm, khoảng cách tới điểm top 1 và 1/(41+hạng). Thêm cờ thiếu nhánh rare, log độ dài abstract và cờ ngôn ngữ. Feature được chuẩn hóa z-score.
- **Độ sâu union:** 600 cho 0.717/0.758 @280, 2000 cho 0.724/0.749, còn 1000 là tốt nhất. Thêm feature tương tác (số nhánh chứa, hạng tốt nhất, tương tác với ngôn ngữ) không thay đổi kết quả.
- **Grid RRF:** CV chọn các giá trị nằm ở biên grid (không quota, k=60, `dense_orig` 0.1, `bm25` 0.45), và chọn giống nhau ở cả 5 fold. Grid rộng hơn có thể tăng thêm chút ít, nhưng logreg vẫn hơn rõ.
- **PRF và Rocchio:** giúp RRF khoảng +0.015–0.02. Khi đã dùng logreg thì gần như không thêm gì, nên không đề xuất.
- **Claim không có gold nào trong pool (logreg):** @280 AR 75, DE 67 (hiện tại 102, 77). @400 AR 66, DE 52.

Logreg @280 (0.728/0.761) đã cao hơn pool hiện tại @400 (0.691/0.741). So với hiện tại, mức tăng ở cùng K = 280 là **+0.080 (AR) / +0.051 (DE)**. Mức này gần gấp 2–3 lần mức tăng do chuyển sang `nllb13`.

## 4. Đề xuất cho phiên 4

### Đ1 (P0). Gộp pool bằng logistic regression cross-fit

- **Thay đổi trong `06_pool`:** sau khi lấy các nhánh tới `BRANCH_K = 1000`, gộp union của 4 nhánh, tính feature như mục 3.2, rồi xếp hạng bằng logreg. Pool là top `POOL_K`. Thêm cờ `POOL_FUSION = "logreg"` và giữ `"rrf"` để chạy lại được phiên 3.
- **Cross-fitting bắt buộc:** claim train thuộc fold f lấy pool từ model học trên 4 fold còn lại (dùng chính `FOLD` của notebook). Claim test lấy pool từ model học trên toàn bộ train. Nếu không cross-fit, pool của train sẽ chứa gold nhiều hơn pool của test. Khi đó LTR học trên một phân phối khác với lúc chạy test, và các feature `pool_rank`/`pool_rrf` bị lộ nhãn.
- `pool_rrf` trong `09_features` nên thay bằng xác suất của logreg (OOF với train).
- **Chi phí:** chỉ CPU, vài phút. Truy hồi BM25 ở độ sâu 1000 có thể chậm hơn độ sâu 600 một chút.
- **Kỳ vọng:** recall@280 khoảng 0.73 (AR) / 0.76 (DE). Mức tăng Task 1 **chưa biết**. Nếu tỷ lệ giữa recall và Task 1 giống như khi chuyển `nllb13` (khoảng một nửa), Task 1 có thể tăng khoảng +0.02–0.04. Đây là ngoại suy, chưa kiểm chứng.

### Đ2 (P0). Dùng lại điểm theo cặp, không theo shard

- **Vấn đề:** tên shard của score store là hash của toàn bộ danh sách cặp trong shard (`07_scorers.plan_scorer`). Khi pool đổi, mọi shard đổi tên, nên toàn bộ `bge0`, `minilm`, `qwen4`, `nli0`, `bgeft`, `nliFT` bị chấm lại. Phiên 3, phần `07_scorers` mất khoảng 7.8 giờ, chưa tính fine-tune.
- **Thay đổi:**
  - Trước khi chấm, dựng lại pool và cascade cũ của phiên 3 (`POOL_FUSION="rrf"`, `BRANCH_K=600`). Nạp các shard cũ đúng theo tên đã có, rồi gom thành bảng điểm `(claim, doc_id) → điểm` cho từng scorer.
  - Với pool mới, chỉ chấm các cặp chưa có điểm. Ghi các cặp này vào shard mới theo cùng cơ chế như hiện tại.
  - Shard npz hiện chỉ lưu `doc_id`, không lưu claim. Vì vậy phải ghép lại qua payload dựng từ pool cũ. Nên thêm trường `claim` vào npz cho các shard mới.
- **Lượng phải chấm** (trung bình mỗi claim, đo trên train): pool logreg @280 có 118 cặp mới so với pool hiện tại; @400 có 205; @600 có 380. Pool hiện tại có 280 cặp mỗi claim. Như vậy `bge0` (2 view) và `minilm` chỉ phải chấm khoảng 42% (@280) hoặc 73% (@400) lượng của phiên 3. Phần `qwen4`/`nli`/`bgeft`/`nliFT` chỉ phải chấm những cặp mới lọt vào top-N của cascade; số này chưa đo.
- **Thời gian thực trên T4:** chưa biết, vì manifest không ghi thời gian riêng của từng scorer. Nên thêm thời gian từng scorer vào `SCORER_INFO`.

### Chọn `POOL_K`

- **Đề xuất: `POOL_K = 400`.** Recall đạt 0.764/0.802, hơn @280 thêm +0.036/+0.041. Khi có Đ2, lượng chấm `bge0`/`minilm` vẫn ít hơn phiên 3.
- Nếu Đ2 chưa xong, giữ `POOL_K = 280` với Đ1. Như vậy phải chấm lại toàn bộ, khoảng 8–9 giờ GPU như phiên 3.
- Dừng vì hết ngân sách vẫn an toàn, vì cache theo shard chạy tiếp được ở phiên sau.

### Không đề xuất lúc này

- BM25-PRF, Rocchio, mô hình riêng từng ngôn ngữ, GBDT: không hơn logreg 4 nhánh (mục 3.2).
- Tăng `POOL_K` mà vẫn giữ RRF: @400 chỉ đạt 0.691/0.741, thấp hơn logreg @280, trong khi tốn hơn.

### Hướng tiếp theo (P1, sau phiên 4)

- Khoảng 110 (AR) / 87 (DE) cặp gold nằm ngoài top 2000 của mọi nhánh. Chỉ một tín hiệu truy hồi mới mới lấy được các cặp này: dense mạnh hơn như Qwen3-Embedding-0.6B (đề xuất 4 trong `docs/research/2026-12-11/02_crosslingual_first_stage_retrieval.md`), hoặc fine-tune e5. Cả hai đều phải encode lại 394k abstract.
- `dense_orig` của AR rất yếu (recall@600 0.277). Logreg đã tự giảm trọng số của nhánh này, nhưng có thể thay bằng một model đa ngữ tốt hơn cho tiếng Ả Rập.

## 5. Cách kiểm chứng ở phiên 4

1. Log `06_pool` in recall@K của train với pool logreg đã cross-fit. Số phải khớp bảng mục 3.2 (khoảng 0.73/0.76 @280, 0.76/0.80 @400).
2. Log `07_scorers` cho thấy số cặp phải chấm thấp hơn pool (nhờ Đ2).
3. So OOF T1 của `ltr_ft_nliFT` với phiên 3 (AR 0.3658, DE 0.3952) bằng paired bootstrap. Cùng claim và cùng fold, nên ghép cặp được.
4. Chỉ nộp Codabench sau khi đã chọn theo OOF.
