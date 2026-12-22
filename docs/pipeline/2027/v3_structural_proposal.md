# Đề xuất tái cấu trúc pipeline ClimateCheck 2027 (v3)

- **Trạng thái:** đề xuất. Cập nhật 11-12-2026: S1–S5 đã được cài đặt và mock-test trong [`notebooks/archive/climatecheck-2027-v3.ipynb`](../../../notebooks/archive/climatecheck-2027-v3.ipynb) (xem [`v3_notebook.md`](../../experiments/v3_notebook.md)). Chưa chạy trên dữ liệu thật. S6 và LoRA cho Qwen chưa cài đặt.
- **Ngày lập:** 10-12-2026. Hạn nộp hệ thống là 04-01-2027, tức còn khoảng 3,5 tuần.
- **Dựa trên:** mã [`climatecheck-2027-ablation.ipynb`](../../../notebooks/archive/climatecheck-2027-ablation.ipynb) (v2.2.0), [`PROGRESS.md`](../../../PROGRESS.md), [`architecture.md`](architecture.md), [`ablation_plan.md`](../../experiments/ablation_plan.md).
- **Không thay thế** hai mốc đối chứng V2.0.0 (1093128) và V2.1.0-baseline (1094812). Mọi thay đổi nằm trong notebook và module mới.

## 1. Tóm tắt

Cách làm hiện tại là đổi một model trong một pipeline cố định, rồi chạy lại toàn bộ notebook. Cách này đã gần hết dư địa. Trong 8 lần nộp kể từ V2.0.0, chỉ `qwen4` tăng rõ (+0.0169 AR Task 1). Các lần đổi model khác (`e5_large`, ba biến thể Qwen-0.6B) đều giảm điểm.

Đề xuất đổi **cấu trúc**, không đổi model:

1. **Score store và fusion học được (LTR).** Cố định pool ứng viên. Mỗi model chấm điểm một lần và lưu thành một cột. Việc kết hợp các cột do một mô hình learning-to-rank đảm nhận, huấn luyện bằng cross-validation trên train. Khi đó mỗi ablation chạy trên CPU trong vài giây, không cần thêm phiên GPU.
2. **Mục tiêu huấn luyện khớp với Task 1.** Hiện reranker chỉ học phân biệt Supports/Refutes với NEI trong các cặp đã có annotation. Nó không bao giờ thấy khoảng 270 ứng viên chưa có annotation, mà tách nhóm này khỏi nhóm có annotation mới là việc chính của Task 1.
3. **Lớp truy vấn nhiều view.** Hiện năm thành phần (BM25, dense tiếng Anh, BGE view tiếng Anh, MiniLM, NLI) dùng chung một bản dịch NLLB-600M. Đề xuất tạo nhiều bản dịch và bản viết lại truy vấn, mỗi bản là một nhánh truy hồi và một nhóm feature.
4. **Đánh giá bằng 5-fold theo `claim_id`** thay cho một dev 15%. Dev hiện tại quá nhỏ để thấy được chênh lệch 0.010.

Task 2 bị giới hạn chủ yếu bởi truy hồi (mục 2.1), nên các thay đổi 1–3 cũng nâng Task 2.

## 2. Chẩn đoán: vì sao ablation từng model chạm trần

### 2.1 Bằng chứng từ kết quả đã nộp

| Quan sát | Số liệu (theo `PROGRESS.md`) | Hệ quả |
|---|---|---|
| Điểm dao động hẹp | 7 lần nộp v2.x nằm trong khoảng 0.3622–0.3911 (AR Task 1); V3.1 rescoring 0.3700 | Đổi một model trong pipeline cố định chỉ tạo khác biệt nhỏ |
| Chỉ model reranker lớn mới tăng | `qwen4` +0.0169; `e5_large` −0.0045; Qwen-0.6B từ −0.0023 đến −0.0120 | Giới hạn nằm ở **chất lượng xếp hạng**, không nằm ở dense retriever |
| Task 2 bị chặn bởi Task 1 | `qwen4`: macro-F1 trên cặp đã truy hồi 0.612 (AR) / 0.619 (DE), nhưng end-to-end chỉ 0.432 / 0.454; Recall@10 0.412 / 0.453 | Khoảng 0.18 macro-F1 mất do không truy hồi được gold. Cải thiện NLI riêng lẻ không bù được |
| B-Pref thấp nhất | AR 0.358, DE 0.378 | Các cặp có annotation nhưng không relevant đang đứng trên cặp relevant trong top 10 |

### 2.2 Vấn đề cấu trúc trong mã (suy ra từ mã, chưa đo)

| # | Vấn đề | Vị trí | Vì sao quan trọng |
|---|---|---|---|
| P1 | Reranker BGE fine-tune với positive = Supports/Refutes, negative = **chỉ NEI đã có annotation** | `08_adaptation`, `adapt_ranker()` | Model không học tách cặp có annotation khỏi ~270 ứng viên còn lại. Nếu scorer chính thức coi NEI là relevant, mục tiêu này còn **ngược chiều** với metric |
| P2 | Fusion là RRF lồng nhau. Trọng số chọn từ lưới 4 giá trị (sparse) và 6 tổ hợp (rerank) | `07_fusion`, `09_reranking` | RRF bỏ biên độ điểm. Lưới nhỏ không tìm được tổ hợp tốt. Mỗi model mới cần thêm cờ và mã ensemble riêng |
| P3 | Một dev 15% dùng cho 5 lần chọn (sparse weight, rank weights, Qwen weight, hiệu chỉnh NLI, NLI rerank weight) | `07`–`10` | Dev khoảng 117 claim mỗi ngôn ngữ, nếu train có 780 claim như sơ đồ. Với độ lệch chuẩn theo claim khoảng 0.3 (giả định, cần đo từ `dev_per_claim_t1`), sai số chuẩn khoảng 0.03, lớn hơn ngưỡng 0.010 trong `ablation_plan.md` |
| P4 | Notebook nguyên khối: mỗi `EXPERIMENT` chạy lại từ dịch đến NLI | toàn notebook | Với một tài khoản Kaggle, mỗi ngày chỉ chạy được vài run. Muốn gộp hai biến thể thắng lại phải viết thêm cờ kết hợp |
| P5 | Một bản dịch beam-3 nuôi 5 thành phần | `04_translation` | AR Levantine yếu hơn DE ở mọi lần nộp có điểm tách ngôn ngữ. Lỗi dịch lan sang toàn bộ nhánh tiếng Anh |
| P6 | Qwen-4B chỉ chấm top 60 của ensemble, zero-shot, trọng số cố định 0.35 | `09_reranking` | Thành phần mạnh nhất không được fine-tune, không thấy ứng viên ngoài top 60, và trọng số không được học |
| P7 | NLI DeBERTa-base chấm trên bản dịch, độc lập với reranker | `10_nli` | Task 2 phụ thuộc lỗi dịch. Lỗi chủ yếu nằm ở truy hồi (mục 2.1) |

## 3. Kiến trúc v3 đề xuất

```mermaid
flowchart TD
    subgraph Q["S1 · Lớp truy vấn (GPU, chạy một lần)"]
        C["Claim AR/DE gốc"] --> T1["NLLB-600M"]
        C --> T2["NLLB-1.3B/3.3B"]
        C --> T3["LLM dịch + viết lại truy vấn<br/>(từ khóa khoa học, HyDE)"]
    end
    subgraph R["S2 · Pool ứng viên cố định (một lần)"]
        Q --> BR["BM25 × mỗi view<br/>Dense gốc + dense × mỗi view"]
        BR --> POOL["Union ~300–500 / claim<br/>candidates.parquet<br/>(mọi claim train + test)"]
    end
    subgraph S["S3 · Score store (mỗi scorer một lần, một cột)"]
        POOL --> F1["Feature truy hồi: rank/score từng nhánh,<br/>số nhánh đồng thuận, metadata"]
        POOL --> F2["Cross-encoder: BGE zero-shot / fine-tune OOF,<br/>MiniLM"]
        POOL --> F3["LLM reranker: Qwen3-4B (zero-shot, LoRA OOF)"]
        POOL --> F4["NLI: P(Supports), P(Refutes), P(NEI)"]
    end
    subgraph L["S4 · Fusion học được (CPU, local)"]
        F1 & F2 & F3 & F4 --> LTR["LightGBM LambdaRank<br/>5-fold GroupKFold theo claim_id"]
        LTR --> TOP["Top 10 / claim (Task 1)"]
    end
    subgraph V["S5 · Verification"]
        TOP --> CLS["Phân loại 3 lớp trên top 10<br/>(multilingual cross-encoder hoặc LLM)"]
        CLS --> OUT["ZIP: predictions_ar.csv, predictions_de.csv"]
    end
```

### S1 — Lớp truy vấn nhiều view

- **Thay đổi:** mỗi claim sinh N view tiếng Anh: NLLB-600M (hiện có), NLLB lớn hơn (cờ `mt_nllb13b` đã cài đặt), và LLM. LLM tạo hai loại view: (a) bản dịch, (b) truy vấn khoa học gồm thực thể, đại lượng, đơn vị, hướng tác động, cùng một "abstract giả định" kiểu HyDE cho dense.
- **Vì sao rẻ:** chỉ cần dịch claim (176 test và vài trăm train mỗi ngôn ngữ), không phải encode lại corpus. Vector corpus e5-base lấy lại từ cache.
- **Ràng buộc:** prompt chỉ được dịch hoặc diễn đạt lại claim đã cho. Không yêu cầu LLM tìm hay nhớ lại claim tiếng Anh gốc, và không tra cứu ngoài. Phải giữ nguyên phủ định, số liệu và đơn vị. Theo trang task, model đóng được phép, nhưng trước khi gửi claim test tới API bên ngoài cần kiểm tra license dữ liệu. Mặc định dùng model mở chạy trên Kaggle, ví dụ LLM khoảng 7–8B lượng tử 4-bit trên một T4. Thông lượng chưa đo.
- **Gate:** `candidate_recall_curve` của AR tăng ở K = 100/280 trên 5-fold.

### S2 — Pool ứng viên cố định cho mọi claim

- Pool là hợp các nhánh S1, kích thước khoảng 300–500, chọn theo đường cong recall. Ghi `candidates.parquet` với các cột `lang, claim_id, split, abstract_id` và rank/score của từng nhánh.
- **Khác hiện tại:** pool được tạo cho **toàn bộ claim train**, không chỉ test và dev, vì LTR cần dữ liệu huấn luyện.

### S3 — Score store

- Mỗi scorer là một notebook Kaggle ngắn. Notebook đọc `candidates.parquet` và ghi `scores/<scorer>@<revision>.parquet` (`lang, claim_id, abstract_id, score`), rồi lưu output thành Kaggle Dataset để các bước sau mount lại.
- **Scorer zero-shot** (BGE gốc, MiniLM, Qwen-4B) chấm thẳng, không lo leakage.
- **Scorer fine-tune** (BGE, NLI, LoRA Qwen) dùng cross-fitting. Mỗi fold fine-tune trên 4/5 claim train và chấm 1/5 còn lại, nên điểm train đều là out-of-fold. Test dùng trung bình 5 model fold, nên không cần huấn luyện lại trên toàn bộ train.
- **Cascade theo chi phí:** LTR tầng 1 chỉ dùng feature rẻ để chọn top 100. Qwen-4B và LLM chỉ chấm top 100 này (hiện là top 60 cố định). Sau đó LTR tầng 2 dùng toàn bộ feature.
- **Chi phí cần đo trước:** Qwen-4B trên top 100 của mọi claim train và test. Chưa có số thông lượng trên T4. Chạy pilot 20 claim để ước lượng trước khi chạy hết.

### S4 — Fusion học được

- **Mô hình:** LightGBM `lambdarank` theo nhóm claim. Baseline đối chứng là logistic regression và RRF hiện tại, cùng chạy trên score store, nên so sánh được trực tiếp.
- **Feature:** điểm thô của từng scorer; điểm chuẩn hóa trong claim (z-score, rank, khoảng cách tới top 1); rank từng nhánh truy hồi; số nhánh đưa abstract vào top 50; `citation_count`, năm, độ dài abstract; ngôn ngữ.
- **Nhãn:** graded relevance. Cần chạy song song hai phương án cho tới khi biết định nghĩa relevant chính thức (mục 5):
  - A: Supports/Refutes = 2, NEI = 1, chưa annotation = 0.
  - B: mọi cặp có annotation = 1, chưa annotation = 0.
- **Lợi ích cho quy trình:** ablation chỉ còn là bỏ một cột rồi huấn luyện lại LTR trên máy local. `rank_noft`, trọng số Qwen, NLI rerank weight… trở thành phép bỏ/giữ feature, không cần thêm phiên GPU. Gộp nhiều biến thể thắng cũng chỉ là dùng nhiều cột.
- **Rủi ro:** train nhỏ, nên giữ ít feature (dưới khoảng 30), cây nông, early stopping theo fold. Báo cáo feature importance để viết bài.

### S2b — Huấn luyện reranker khớp với Task 1

Phần này thay `adapt_ranker()` hiện tại, dùng trong S3 dưới dạng scorer fine-tune OOF.

- **Negative:** thêm ứng viên chưa có annotation trong pool. Để giảm false negative, lấy mẫu từ hạng 30–200 thay vì top đầu, và bỏ các ứng viên mà Qwen-4B zero-shot chấm rất cao.
- **Loss:** listwise hoặc pairwise theo claim, thay cho BCE theo cặp.
- **Fine-tune sâu hơn:** BGE-reranker-v2-m3 toàn bộ hoặc 6 layer cuối. Pilot LoRA cho Qwen3-Reranker-4B (fp16, gradient checkpointing, chuỗi 512) trên một T4. Độ khả thi về bộ nhớ và thời gian chưa đo.
- **Gate:** feature mới làm tăng Task 1 OOF của LTR, không chỉ tăng điểm của riêng scorer đó.

### S5 — Verification

- Nhờ S1–S4, Recall@10 tăng thì Task 2 end-to-end tăng theo. Đây là hướng có lợi nhất cho Task 2.
- Phân loại trên top 10: thử cross-encoder đa ngữ 3 lớp trên claim gốc (bỏ phụ thuộc vào bản dịch), dùng chung backbone BGE-m3 đã fine-tune ở S2b. So với DeBERTa hiện tại theo macro-F1 OOF trên các cặp có annotation. LLM verification chỉ chạy khi còn quota GPU.
- Hiệu chỉnh prior nhãn riêng cho từng ngôn ngữ trên OOF (tương ứng `nli_lang_cal`).

### S6 (vùng xám, mặc định KHÔNG làm) — Dùng claim song song giữa AR và DE

- `03_data` đã kiểm tra rằng `claim_id` test của AR và DE trùng nhau, tức đây là cặp claim song song. Nếu dùng bản DE khi dự đoán cho AR (và ngược lại), AR có thể tiến gần mức DE.
- Notebook hiện ghi "Không gộp query từ hai ngôn ngữ". Trang task không nói rõ việc này có được phép không, và hai ngôn ngữ được xếp hạng riêng để đo khả năng cross-lingual của từng ngôn ngữ. **Chỉ làm khi ban tổ chức xác nhận bằng văn bản.** Nếu được, nó trở thành một nhóm feature trong S4.

## 4. Quy trình đánh giá mới

- **5-fold GroupKFold theo `claim_id`** trên toàn bộ train. Bản AR và DE của cùng claim luôn nằm cùng fold.
- **Metric:** Task 1 proxy (`r@2`, `r@5`, `r@10`, `bpref`, `mean`) tính trên out-of-fold, riêng AR và DE, theo cả hai định nghĩa relevant A/B. Task 2: macro-F1 end-to-end và macro-F1 trên cặp có annotation.
- **Quy tắc chọn:** paired bootstrap theo claim trên OOF. Một thay đổi được giữ khi khoảng tin cậy 90% của mức tăng `mean` nằm trên 0 ở ngôn ngữ đang xét. Quy tắc này thay ngưỡng cố định 0.010.
- **Codabench chỉ dùng để đánh giá cuối.** Không chọn tham số hay feature theo điểm Codabench, đúng quy tắc trong `CLAUDE.md`.
- **Lưu ý:** sau hạn nộp, gold test được mở rộng bằng cách đánh giá tự động các abstract đã truy hồi nhưng chưa có annotation. Vì vậy tín hiệu relevance thật (cross-encoder, LLM) có giá trị lâu dài hơn các feature chỉ bắt chước cách ban tổ chức tạo pool annotation.

## 5. Câu hỏi phải trả lời trước

1. **NEI có tính là relevant trong Task 1 không?** Câu trả lời quyết định nhãn LTR (A hay B) và mục tiêu S2b. Cần hỏi ban tổ chức hoặc đọc scorer của ClimateCheck 2025 nếu đã công khai. Không dò bằng submission.
2. **Dùng claim song song AR↔DE có được phép không?** (S6)
3. **Gửi claim test tới API LLM bên ngoài có vi phạm license dữ liệu không?** (S1)
4. **Quota GPU Kaggle mỗi tuần còn bao nhiêu?** Câu trả lời quyết định có chạy được scorer Qwen-4B trên toàn bộ train hay phải giảm pool.

## 6. Lộ trình đến 04-01-2027

| Giai đoạn | Thời gian | Việc | Gate để đi tiếp |
|---|---|---|---|
| P0 | 11–15/12 | Sửa bản sao notebook ablation để xuất `candidates.parquet` cho mọi claim train và test, cùng điểm zero-shot BGE/MiniLM/Qwen-4B. Viết module local `fusion/ltr.py` và `eval/cv.py` (5-fold, bootstrap). | LTR OOF ≥ RRF hiện tại trên cùng score store. Nếu không đạt, dừng S4 và giữ RRF |
| P1 | 15–19/12 | S1: thêm view NLLB-1.3B và LLM, tạo lại pool, đo recall curve | Recall@100/280 của AR tăng trên OOF |
| P2 | 18–24/12 | S2b: BGE fine-tune có hard negative (5-fold OOF). Pilot LoRA Qwen-4B | Task 1 OOF của LTR tăng có ý nghĩa |
| P3 | 24–28/12 | S5: classifier 3 lớp đa ngữ và hiệu chỉnh theo ngôn ngữ | Task 2 end-to-end OOF tăng |
| P4 | 28–31/12 | Chốt cấu hình riêng cho từng ngôn ngữ, chạy lại toàn bộ, nộp. Ghi `PROGRESS.md` | Schema ZIP đúng; pipeline chạy lại được từ score store |
| P5 | 01–03/01 | Công khai repo: kiểm tra secret và dữ liệu, viết README tái lập | Repo public trước 04-01-2027 |

P1 và P2 có thể xen nhau: trong lúc chờ phiên Kaggle của một bước, làm phần CPU local của bước kia.

## 7. Xử lý kế hoạch ablation hiện tại

| Mục trong `ablation_plan.md` | Đề xuất |
|---|---|
| R1 `baseline`, A10 `qwen4` | Giữ, nhưng chạy bản có xuất score store (P0), để kết quả dùng lại được |
| A1 `mt_nllb13b` | Chuyển thành một view trong S1 |
| A2 `rank_noft`, A9 trọng số Qwen, NLI rerank weight | Không cần run riêng: chỉ là bỏ/giữ feature trong S4 |
| A3 `bge_m3`, A5 `e5_large` | Dừng. Test cho thấy dense không phải chỗ nghẽn, mà encode lại corpus rất tốn. Chỉ mở lại nếu recall curve ở P1 cho thấy pool thiếu gold |
| A4 `nli_large`, A6, A8 | Gộp vào S5 |
| A7 `rerank_k400` | Thay bằng kích thước pool chọn ở S2 |

Nếu `SWEEP` hiện tại đã chạy, cứ để nó xong; manifest vẫn có ích làm mốc dev. Nếu chưa chạy, nên làm P0 trước để phiên GPU đó sinh luôn score store.

## 8. Tệp dự kiến (chưa tạo)

- `notebooks/v3/S10_candidates.ipynb`: S1 + S2, xuất `candidates.parquet`.
- `notebooks/v3/S20_score_<scorer>.ipynb`: mỗi scorer một notebook, tham số hóa theo model và fold.
- `src/climatecheck/fusion/ltr.py`: đọc score store, huấn luyện LTR, xuất top 10.
- `src/climatecheck/eval/cv.py`: chia fold theo `claim_id`, metric Task 1/Task 2, paired bootstrap.
- `configs/v3.yaml`: danh sách scorer, revision, fold, kích thước pool.

Notebook `climatecheck-2027.ipynb` và notebook ablation hiện tại không bị sửa.
