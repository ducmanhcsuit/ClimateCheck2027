# Nghiên cứu: các kỳ ClimateCheck trước và các shared task liên quan

- Ngày thực hiện: 2026-12-11
- Phạm vi: ClimateCheck 2025 (SDP 2025 @ ACL), ClimateCheck 2026 (NSLP 2026 @ LREC), quy tắc ClimateCheck 2027, và các task liên quan (SemEval-2025 Task 7, CLEF CheckThat! 2025 Task 4b và 2026 Task 1, SciFact-Open, Climate-FEVER, CONCRETE, MultiClimate).
- Nguồn: đã đọc toàn văn PDF của overview 2025, overview 2026, 4 paper hệ thống 2025 (Ant Bridge, akiepura_jlam, AlexUNLP-FMT, EFC), paper ClimateSense 2026, DFKI-IML 2026, overview SemEval-2025 Task 7, overview CheckThat! 2025 Task 4 và 2026 Task 1, paper Claim2Source 2026. Trang Codabench 2027 được đọc qua API công khai (`/api/competitions/18711/`).
- Quy ước: số liệu lấy trực tiếp từ nguồn. Chỗ nào chưa kiểm chứng được thì ghi **"chưa xác minh"**. Các con số "ước lượng" về chi phí trên 2×T4 là ước lượng thô của người viết, chưa đo.

---

## 1. Tóm tắt các điểm chính

1. **Cả hai lead đều đúng.**
   - Wang et al. 2025 (đội **Ant Bridge**) thắng cả hai subtask năm 2025. Hệ thống: BM25 top-5000, rồi ensemble 5 cross-encoder BGE fine-tune (4× `bge-reranker-large`, 1× `bge-reranker-v2-m3`) gộp bằng RRF; Gemini 2.5 Pro gán nhãn.
   - Ehrhart et al. 2026 (đội **ClimateSense**) sao chép gần như nguyên pipeline đó: 5 BGE reranker, RRF k=6, và `gpt-oss-120b` zero-shot để kiểm chứng. Đội đạt điểm cao nhất năm 2026 ở Task 1.1 (0.466) và Task 1.2 (1.183).
2. **Định nghĩa relevance đã rõ:** abstract chỉ được tính là relevant khi gold gán **Supports hoặc Refutes**. Abstract gán **NEI** được tính là *judged non-relevant*. Abstract chưa được chấm (*unjudged*) bị bỏ qua trong B-pref. Quy tắc này có trong overview 2025, overview 2026 và trang Evaluation 2027.
3. **Cách tính điểm 2027 khác 2025/2026.** Mỗi metric được chia cho `min(R, K)` (B-pref dùng K=10), nên hệ thống hoàn hảo đạt 1.0. Hệ quả: với claim có R ≥ K, Recall@2 và Recall@5 thực chất là **precision@2 và precision@5**. Ban tổ chức đã chấm lại các hệ thống tiếng Anh tốt nhất theo cách mới: Ant Bridge đạt Task1 **0.596** (R@10 0.687, B-pref 0.482), ClimateSense đạt **0.584**. Đây là "trần tham chiếu" khi claim là tiếng Anh.
4. **Theo công thức, B-pref ≤ Recall@10**, vì chỉ abstract relevant đã được truy hồi mới đóng góp vào B-pref. Ở lần nộp hiện có trên leaderboard (AR 0.3742), tỉ lệ B-pref/R@10 là 0.3464/0.4102 = **0.84** (DE: 0.83). Tỉ lệ này của Ant Bridge chỉ là 0.482/0.687 = **0.70**. Vậy thứ tự giữa evidentiary và NEI của chúng ta đã khá tốt. **Nút thắt của B-pref là Recall@10**, không phải thứ tự trong top-10.
5. **Pool gold bị lệch về các pipeline năm 2025.** Tập test 2027 dùng lại đúng 176 claim test của 2025/2026 với 1.904 cặp gold. Trong số đó, 671 cặp đến từ pooling của ban tổ chức: BM25 top-1000, rồi `ms-marco-MiniLM-L-12-v2` lấy top-20, rồi 6 mô hình bỏ phiếu. 1.233 cặp còn lại được chấm thêm từ run của các đội 2025 (Ant Bridge, AlexUNLP-FMT, akiepura_jlam, EFC, …). Abstract unjudged bị tính là không relevant trong Recall@K, nên tín hiệu BM25 và MiniLM-L12 có giá trị "khớp pool".
6. **Mọi đội top 2025 đều fine-tune contrastive** (cross-encoder hoặc dense) và dùng NEI hoặc hard negative làm negative. Retrieval sâu là yếu tố then chốt: Ant Bridge rerank 5.000 ứng viên mỗi claim; akiepura_jlam đo được hybrid R@600 = 0.958 so với R@100 = 0.842. Hiện chúng ta chỉ đưa 280 ứng viên vào reranker.
7. **LLM listwise rerank có ích trên ClimateCheck.** akiepura_jlam dùng RankGPT với GPT-4.1 trên top-20: R-score tăng từ 0.3920 lên 0.4386. Riêng LLM (α=0) cho B-pref tốt nhất (0.5016). Ở CheckThat! 2026 (claim EN/DE/FR, paper EN):
   - `Qwen3-Reranker-8B` tăng MRR@5 thêm +0.099 đến +0.103;
   - `Qwen3-Reranker-0.6B` giảm −0.006, khớp với phát hiện âm của chúng ta;
   - `bge-reranker-v2-m3` zero-shot giảm −0.109.
8. **Về dịch:**
   - CheckThat! 2026: dùng bản dịch tiếng Anh tốt hơn claim gốc với mọi mô hình zero-shot. Riêng mô hình đã fine-tune thì biểu diễn song ngữ (gốc + dịch) tốt nhất.
   - SemEval-2025 Task 7: "dịch sang EN" và "mô hình đa ngữ trên bản gốc" cho kết quả gần như ngang nhau. QUST_NLP còn thấy rằng ghép gốc + dịch *hại* trong track crosslingual.
   - Các đội mạnh dùng LLM để dịch (Qwen3-8B, Aya-expanse-8B), không dùng NLLB-600M.
9. **Task 2:** LLM zero-shot đứng đầu cả 2025 (Gemini 2.5 Pro, GPT-4.1, Qwen3-14B) lẫn 2026 (`gpt-oss-120b`). Tuy vậy, EFC cho thấy DeBERTa-v3-large (NLI) fine-tune bám sát: Subtask II 1.257 so với Qwen3-14B reasoning 1.291. Hai mẹo hiệu chỉnh NEI có báo cáo hiệu quả: Ant Bridge yêu cầu "NEI ≥ 30%"; ClimateSense dặn "khi phân vân thì chọn NEI". **Refutes là nhãn khó nhất** ở mọi hệ thống năm 2026.
10. **Quy tắc 2027:**
    - Cho phép mô hình đóng và tài nguyên ngoài.
    - Cấm dùng claim tiếng Anh gốc hoặc ánh xạ ngược về claim đó.
    - Bắt buộc công bố code trước 2027-01-04.
    - Codabench cho tối đa 100 lượt nộp mỗi ngày, leaderboard chỉ hiển thị lần nộp cuối.
    - Abstract unjudged sẽ được chấm tự động sau hạn chót nhưng báo cáo riêng, **không ảnh hưởng xếp hạng**.

---

## 2. Bảng các hệ thống và paper

### 2.1. ClimateCheck (cùng tập test 176 claim)

Lưu ý: điểm năm 2025 là trung bình R@2, R@5, R@10 và B-pref, chia cho R. Điểm năm 2026 là (R@5 + B-pref)/2, chỉ tính top-5. Điểm năm 2027 chia cho min(R, K). **Không so sánh trực tiếp các năm với nhau.**

| Hệ thống / paper | Năm | Link | Pipeline Task 1 | Task 2 | Điểm chính thức | Hạng |
|---|---|---|---|---|---|---|
| Ant Bridge — Wang et al. | 2025 | [ACL 2025.sdp-1.25](https://aclanthology.org/2025.sdp-1.25/) | BM25 top-5000, rồi 5 CE fine-tune (`bge-reranker-large` ×4, `bge-reranker-v2-m3` ×1), gộp RRF | Gemini 2.5 Pro, theo lô khoảng 50 cặp, ràng buộc NEI ≥ 30% | T1 0.45727; T2 1.39004 | 1/10 (T1), 1/3 (T2) |
| akiepura_jlam — Kiepura & Lam | 2025 | [ACL 2025.sdp-1.28](https://aclanthology.org/2025.sdp-1.28/) | BM25 + SPLADE-v3 + BGE-M3 (fine-tune, NEI làm negative) gộp RRF k=60 lấy top-600; MiniLM-L6 CE fine-tune 2 pha lấy top-20; RankGPT (GPT-4.1, few-shot); fusion α=0.4 | GPT-4.1 zero-shot "hybrid" | T1 0.43863; T2 1.29634 | 2 (T1), 2 (T2) |
| AlexUNLP-FMT — Fathallah et al. | 2025 | [ACL 2025.sdp-1.27](https://aclanthology.org/2025.sdp-1.27/) | BM25 top-50 ∪ Stella-400M fine-tune top-50; MiniLM-L12 CE (không fine-tune); rerank thích ứng trên đồ thị corpus | — | T1 0.41521 | 3 (T1) |
| EFC — Upravitelev et al. | 2025 | [ACL 2025.sdp-1.26](https://aclanthology.org/2025.sdp-1.26/) | BM25 top-1500; e5-large-v2 fine-tune lấy top-150; MiniLM-L12 CE | Qwen3-14B reasoning (đã nộp); DeBERTa-v3-large NLI fine-tune (thử nghiệm) | T1 0.41178; T2 1.29107 | 4 (T1), 3 (T2) |
| Baseline 2025 (ban tổ chức) | 2025 | [ACL 2025.sdp-1.24](https://aclanthology.org/2025.sdp-1.24/) | BM25 top-1000; msmarco-MiniLM-L12-v3 bi-encoder lấy top-20; ms-marco-MiniLM-L6-v2 CE | Yi-1.5-9B-Chat zero-shot | T1 0.28525; T2 0.97507 | (thứ 7 nếu xếp chung) |
| ClimateSense — Ehrhart et al. | 2026 | [ACL 2026.nslp-1.7](https://aclanthology.org/2026.nslp-1.7/) | BM25 top-5000; 5 BGE CE fine-tune (cấu hình như Ant Bridge, 1 epoch), mỗi CE giữ top-500; RRF **k=6**; nộp top-10 | `gpt-oss-120b` zero-shot, JSON guided decoding | T1.1 0.466; T1.2 1.183 | Cao nhất 2026 ở T1.1 và T1.2 |
| DFKI-IML — Liang et al. | 2026 | [ACL 2026.nslp-1.25](https://aclanthology.org/2026.nslp-1.25/) | BM25 + ms-marco-MiniLM-L6-v2 | GPT-4o-mini (giải thích trước rồi mới gán nhãn) | T1.1 0.377; T1.2 0.972 | Dưới baseline |
| Baseline 2026 (dựa trên EFC) | 2026 | [arXiv 2603.26449](https://arxiv.org/abs/2603.26449) | BM25 1500, e5-large-v2 fine-tune 150, MiniLM-L12 | DeBERTa-v3-large NLI fine-tune | T1.1 0.431; T1.2 1.082 | — |
| Ant Bridge chấm lại theo thước đo 2026 | 2026 | như trên | — | — | T1.1 0.473; T1.2 1.176 | Chỉ để tham chiếu |
| **Ant Bridge chấm lại theo thước đo 2027** (claim EN) | 2027 | [Codabench 18711](https://www.codabench.org/competitions/18711/) | — | — | Task1 0.596 (R@2 0.607, R@5 0.608, R@10 0.687, B-pref 0.482); Task2 0.595 | Tham chiếu |
| **ClimateSense chấm lại theo thước đo 2027** (claim EN) | 2027 | như trên | — | — | Task1 0.584 (R@2 0.601, R@5 0.596, R@10 0.662, B-pref 0.476); Task2 0.607 | Tham chiếu |
| Baseline 2027 (ban tổ chức) | 2027 | như trên | BGE-M3 dense top-100, rồi `bge-reranker-v2-m3` (zero-shot), không dịch | mDeBERTa-v3-base fine-tune trên AR + DE | Leaderboard ngày 2026-12-11: AR 0.1726 / DE 0.2425 (Task1) | — |

Ảnh chụp leaderboard công khai 2027 vào ngày 2026-12-11 (chỉ hiện lần nộp cuối của mỗi tài khoản):

| Tài khoản | AR Task1 | DE Task1 | AR Task2 | DE Task2 |
|---|---|---|---|---|
| Lần nộp hiện tại của nhóm (trùng V2.1.0-baseline) | 0.3742 | 0.4046 | 0.4311 | 0.4519 |
| Một đội khác | 0.3675 | 0.4072 | 0.4383 | 0.4517 |
| Một đội khác | 0.2495 | 0.2585 | 0.3686 | 0.3828 |
| Ban tổ chức (baseline) | 0.1726 | 0.2425 | 0.3399 | 0.3366 |

### 2.2. Các task và benchmark liên quan

| Task / paper | Năm | Link | Thiết lập | Kỹ thuật tốt nhất | Điểm |
|---|---|---|---|---|---|
| SemEval-2025 Task 7 (MultiClaim) | 2025 | [arXiv 2505.10740](https://arxiv.org/abs/2505.10740) | Post mạng xã hội → fact-check đã có; monolingual và crosslingual (14 ngôn ngữ post); S@10 | PINGAN AI dẫn đầu (không có paper). TIFIN India: dịch sang EN bằng Aya-expanse-8B, Stella-400M lấy top-50, rerank bằng Qwen2.5-72B, RRF. RACAI: BGE-Multilingual-Gemma2-9B + LoRA trên bản gốc | Crosslingual S@10: PINGAN AI 0.85875, PALI 0.82675, RACAI 0.82450, TIFIN 0.81025 |
| CLEF CheckThat! 2025 Task 4b | 2025 | [CEUR Vol-4038 paper 54](https://ceur-ws.org/Vol-4038/paper_54.pdf) | Tweet → paper CORD-19 (chỉ EN); MRR@5 | Dense (E5-large fine-tune) + CE (SciBERT); thêm 1 hard negative đào từ BM25 giúp đáng kể | Tốt nhất 0.68; BM25 0.43 |
| CLEF CheckThat! 2026 Task 1 | 2026 | [CEUR Vol-4283 paper 51](https://ceur-ws.org/Vol-4283/paper51.pdf) | Tweet EN/DE/FR → 10k paper EN; MRR@5 | Claim2Source: claim song ngữ (gốc + bản dịch Qwen3-8B), GritLM-7B (fine-tune LoRA riêng cho DE), Qwen3-Reranker-8B, rồi LLM kiểm chứng listwise (Kimi-K2.6) | Claim2Source 0.763 (DE 0.715); Outsider 0.758 (DE 0.723); Boyes Boys 0.746 |
| Claim2Source — Schreieder et al. | 2026 | [arXiv 2607.04043](https://arxiv.org/abs/2607.04043) | như trên | Có ablation chi tiết theo ngôn ngữ (xem mục 3.6) | — |
| SciFact-Open — Wadden et al. | 2022 | [arXiv 2210.13777](https://arxiv.org/abs/2210.13777) | 500K abstract y sinh; pooling từ 4 mô hình | Hệ thống phát triển trên corpus nhỏ giảm ít nhất 15 F1 khi chuyển sang open-domain | — |
| Climate-FEVER — Diggelmann et al. | 2020 | [arXiv 2012.00614](https://arxiv.org/abs/2012.00614) | 1.535 claim, 7.675 cặp claim–câu bằng chứng từ Wikipedia | Một trong các nguồn claim của ClimateCheck | — |
| CONCRETE — Huang et al. | 2022 | [ACL 2022.coling-1.86](https://aclanthology.org/2022.coling-1.86/) | Fact-checking cross-lingual (X-FACT) | Retriever cross-lingual tự giám sát (X-ICT, dựa trên mDPR) | +2.23% F1 tuyệt đối (zero-shot cross-lingual) |
| MultiClimate — Wang et al. | 2024 | [ACL 2024.nlp4pi-1.27](https://aclanthology.org/2024.nlp4pi-1.27/) | Stance đa phương thức trên video YouTube về khí hậu | Không liên quan tới retrieval claim → abstract | — |
| ClimaBench | — | — | — | **Chưa xác minh** (không tra cứu trong phiên này) | — |

---

## 3. Chi tiết từng paper quan trọng

### 3.1. Overview ClimateCheck 2025 (Abu Ahmad, Usmanova, Rehm — SDP 2025)

- Có 10 đội nộp Subtask I và 3 đội nộp Subtask II. 6 đội vượt baseline ở Subtask I.
- **Relevance:** "We considered a retrieved abstract to be relevant if it was annotated as evidentiary (i. e., supports or refutes)". B-pref là metric "how many judged non-relevant documents are retrieved before judged relevant ones".
- **Pooling của gold test:**
  - Ban đầu có 671 cặp (176 claim), sinh từ BM25 top-1000, `ms-marco-MiniLM-L-12-v2` lấy top-20, và 6 mô hình phân loại (cặp nào có ≥ 3 phiếu evidentiary thì đưa vào annotate).
  - Trong pha test, ban tổ chức chấm thêm **1.233 cặp** từ run của các đội:
    - Tuần 1: Ant Bridge + AlexUNLP-FMT, cần ≥ 2 đội đồng ý.
    - Tuần 2: Ant Bridge, AlexUNLP-FMT, akiepura_jlam; cần ≥ 2 đội và rank ≤ 8.
    - Tuần 3: Ant Bridge, AlexUNLP-FMT, akiepura_jlam, gmguarino, salarmohtaj, nicolauduran45, EFC; cần ≥ 3 hệ thống.
  - Tổng cộng 1.904 cặp gold. Ban tổ chức thừa nhận cách làm này "favouring early participants".
- **Nhận định của ban tổ chức:** ensemble cross-encoder fine-tune gộp bằng RRF (Ant Bridge) thắng các hướng phức tạp hơn (LLM rerank, graph). Truy hồi sâu (5.000) là quan trọng. Khác biệt chính giữa các đội nằm ở cách chọn negative.

### 3.2. Ant Bridge — Wang et al. 2025 (hạng 1 cả hai subtask)

- **BM25:** chuyển chữ thường, bỏ dấu câu, tách token, bỏ stopword NLTK; lấy top 5.000 mỗi claim để tối đa recall.
- **Dữ liệu train reranker:** triplet (claim, d+, d−). Mỗi positive đi kèm **10 random negative + 5 hard negative**. Hard negative được đào như sau: BM25 top-1000, chấm lại bằng `bge-reranker` gốc, bỏ các positive, lấy top-500 làm kho rồi lấy mẫu ngẫu nhiên. Theo nguồn thì d+ là "relevant abstract"; paper không nói rõ NEI có bị loại khỏi kho hard negative hay không (chưa xác minh).
- **Fine-tune:** margin ranking loss. 5 cấu hình (bảng 1 của paper): `bge-reranker-large` với (bs 8, margin 0.2), (16, 0.2), (8, 0.25), (16, 0.25); `bge-reranker-v2-m3` với (16, 0.2).
- **Fusion:** RRF `1/(k + rank)` cộng dồn trên M mô hình, mỗi mô hình rerank toàn bộ 5.000 ứng viên. Paper không ghi giá trị k (chưa xác minh). Năm 2026, ClimateSense dùng k=6.
- **Task 2:** Gemini 2.5 Pro, persona "climate change expert", nhập theo lô khoảng 50 cặp. Prompt yêu cầu tỉ lệ nhãn NEI ≥ 30%. Tác giả viết rằng khi hỏi từng cặp riêng lẻ, xác suất mô hình trả NEI "less than 1%".
- **Ablation:** paper chỉ khẳng định định tính rằng hard negative "significantly improved" và ensemble tốt hơn mô hình đơn lẻ. Không có bảng số. Tác giả cũng thừa nhận chưa dùng được LLM hiệu quả cho Subtask I.

### 3.3. akiepura_jlam — Kiepura & Lam 2025 (hạng 2)

Đây là paper có ablation đầy đủ nhất trên ClimateCheck. Tất cả số dưới đây đo trên tập test 2025, chia cho R.

| Cấu hình | R@2 | R@5 | R@10 | B-pref | R-score |
|---|---|---|---|---|---|
| BM25 | 0.0717 | 0.1233 | 0.1803 | 0.1481 | 0.1309 |
| Dense (BGE-M3 fine-tune) | 0.0638 | 0.1123 | 0.1660 | 0.1591 | 0.1253 |
| SPLADE-v3 | 0.0647 | 0.1452 | 0.2190 | 0.1909 | 0.1550 |
| BM25 + CE | 0.0647 | 0.1452 | 0.2190 | 0.5044 | 0.2333 |
| SPLADE + CE | 0.1882 | 0.3511 | 0.5336 | 0.4014 | 0.3686 |
| BM25 + SPLADE + Dense (RRF) | 0.1447 | 0.2693 | 0.3840 | 0.3102 | 0.2771 |
| + CE (MiniLM-L6 fine-tune) | 0.1882 | 0.3884 | 0.5643 | 0.4270 | 0.3920 |
| + LLM (RankGPT GPT-4.1, α=0.4) | 0.2309 | 0.4413 | 0.6006 | 0.4818 | 0.4386 |

Ghi chú về bảng:
- Một số dòng có vẻ bị lệch cột trong PDF gốc: dòng "BM25 + CE" có R@k trùng hệt dòng SPLADE nhưng B-pref = 0.5044. Nên trích các dòng này một cách thận trọng.
- **Fusion α** (bảng 5 của paper):
  - α=0 (chỉ LLM): R-score 0.4236, **B-pref 0.5016** (cao nhất).
  - α=0.4: R-score 0.4386 (cao nhất).
  - α=1 (chỉ CE): R-score 0.3920.
- **Few-shot so với zero-shot RankGPT:** 0.4387 so với 0.4334.
- **Recall stage 1** (bảng 7):

  | Cấu hình | R@100 | R@200 | R@400 | R@600 | R@800 |
  |---|---|---|---|---|---|
  | Hybrid 3 nhánh | 0.8417 | 0.8667 | 0.9250 | 0.9583 | 0.9667 |
  | BM25 đơn | 0.3583 | — | — | 0.8000 | — |
- **Negatives:**
  - Dense: triplet với NEI làm negative (margin 0.3, 3 epoch, lr 5e-5).
  - CE: pha 1 lấy hard negative là các abstract NEI xếp cao trong top-200 hybrid, easy negative là NEI ngẫu nhiên; pha 2 đào lại hard negative bằng chính mô hình pha 1. Loss BCE, 3 + 2 epoch, lr 2e-5.
- **Task 2:** GPT-4.1 zero-shot hybrid (gộp hai bước "có phải evidentiary?" rồi "Supports hay Refutes?" vào một prompt) đạt F1 0.6957, nhỉnh hơn few-shot 0.6811. DeBERTa/RoBERTa fine-tune với encoder bị đóng băng chỉ đạt ≤ 0.5365.

### 3.4. AlexUNLP-FMT (hạng 3) và EFC (hạng 4) — 2025

- **AlexUNLP-FMT:**
  - Trên tập validation tự tách (50 claim), `ms-marco-MiniLM-L12-v2` zero-shot (score 0.4099) **thắng** `bge-reranker-v2-m3` fine-tune bằng MNRL (0.2643).
  - Hybrid BM25 + Stella fine-tune đạt 0.4260. Rerank thích ứng trên đồ thị corpus (đồ thị all-MiniLM-L6, k=10, 20 vòng) thêm khoảng +2.6%.
  - Kết quả trên test: R@2 0.2099, R@5 0.3962, R@10 0.5911, B-pref 0.4634.
  - Nhận xét của người viết (giả thuyết): MiniLM-L12 chính là CE dùng để tạo pool gold, nên nó được lợi từ độ lệch pool.
- **EFC** (bảng 1 trong paper của họ):

  | Cấu hình | Score |
  |---|---|
  | BM25 → e5-large-v2 fine-tune → MiniLM-L12 | 0.411 |
  | Giống trên nhưng e5 không fine-tune | 0.401 |
  | Thay CE bằng `bge-reranker-large` | 0.360 |
  | Thay CE bằng jina-reranker-v2-multilingual | 0.346 |
  | Bỏ BM25 | 0.370 |
  | Bỏ reranker | 0.273 |

  - Task 2: DeBERTa-v3-large-mnli-fever-anli-ling-wanli fine-tune trên ClimateCheck đạt Subtask II score 1.257 với 0.032 s/claim trên H100. Qwen3-14B reasoning đạt 1.291 với 12.229 s/claim. Mô hình dừng sau 8 epoch, chọn checkpoint theo min-accuracy từng lớp.

### 3.5. Overview ClimateCheck 2026 và ClimateSense 2026

- **Dữ liệu 2026:** train mở rộng thành 3.023 cặp (Supports 1.399 / Refutes 451 / NEI 1.173). Test **giữ nguyên**: 1.904 cặp (Supports 749 / Refutes 266 / NEI 889). Đây chính là số cặp train/test của 2027.
- **Metric 2026:** Score1.1 = (R@5 + B-pref)/2. Công thức B-pref được ghi trong phụ lục B: `Bpref = (1/R) Σ_r (1 − |n ranked higher than r| / R)`, trong đó n là các tài liệu judged non-relevant nằm trong R tài liệu non-relevant đầu tiên.
- **Ev2R (chấm abstract unjudged):**
  - Thành phần reference-based dùng Gemini 2.5 Pro để tách atomic fact.
  - Thành phần proxy dùng DeBERTa-v3-large fine-tune trên FEVER, VitaminC, HoVer, AVeriTeC và ClimateCheck. Checkpoint công khai: `rausch/deberta-climatecheck-2463191-step26000`.
  - Điểm Ev2R được báo cáo riêng, không vào leaderboard.
  - Phát hiện của ban tổ chức: đội xếp chót leaderboard (ytsoneva) lại có Ev2R cao nhất, vì hơn 4/5 abstract họ truy hồi là unjudged. Ban tổ chức kết luận "systems optimising directly for gold annotations may be learning retrieval biases introduced by the annotation process".
- **ClimateSense:**
  - BM25 Okapi top-5000 (tiền xử lý NLTK).
  - Tách 15% claim làm validation, phân tầng theo nhãn đa số.
  - Hard negative: dùng `bge-reranker-large` gốc chấm ứng viên BM25, lấy tối đa 500 abstract non-gold điểm cao nhất trong top-1000. Mỗi cặp train tạo 10 random + 5 hard triplet.
  - Fine-tune 5 CE (cấu hình như Ant Bridge, lr 1e-5): 1 epoch, MarginRankingLoss, max_len 512, chọn checkpoint theo accuracy trên triplet.
  - Mỗi CE rerank 5.000 ứng viên và giữ top-500. Gộp bằng RRF k=6.
  - Nộp 10 abstract thay vì 5 thì điểm tăng; đội cho rằng nguyên nhân là B-pref.
  - Task 2: `gpt-oss-120b` chạy cục bộ bằng vLLM trên A100-80GB, JSON guided decoding. Khi đầu ra lỗi thì thử lại với temperature 0.0/0.2/0.3; sau 3 lần thất bại thì trả NEI. DeBERTa-v3-large NLI fine-tune (label smoothing 0.1, tối đa 20 epoch) kém hơn trên validation.
  - Phân bố nhãn dự đoán: Supports 44.7%, NEI 43.1%, Refutes 12.2%.
- **Phân tích lỗi 2026:**
  - Refutes là nhãn khó nhất: tỉ lệ đúng trên đường chéo dao động 0.05–0.68 tùy hệ thống. Lỗi phổ biến nhất là đoán NEI thành Supports (baseline 29%, ClimateSense 27%).
  - Claim thuộc nhóm narrative 4 (giải pháp) và 5 (khoa học không đáng tin) khó bị bác bỏ bằng abstract nhất.
  - Chỉ đúng 1 claim có R@5 = 0 với mọi hệ thống: "NOAA has adjusted past temperatures…". Ban tổ chức cho rằng do lệch từ vựng.

### 3.6. CheckThat! 2026 Task 1 và Claim2Source (bài học cross-lingual gần nhất)

Thiết lập của task này gần với ClimateCheck 2027 nhất trong các nguồn tìm được: claim DE/FR, tài liệu EN. Khác biệt: đây là known-item retrieval, mỗi claim có 1 paper đúng, corpus 10k paper.

- **Claim2Source, bảng 2 (MRR@5 first-stage trên validation):**

  | Mô hình | Claim gốc DE | Claim dịch DE | Ghi chú |
  |---|---|---|---|
  | BM25 | 0.0719 | 0.2844 | |
  | GritLM-7B zero-shot | 0.5163 | 0.5670 | |
  | GritLM-F (fine-tune LoRA) | 0.5808 | 0.5895 | Song ngữ: 0.5974 |

  Với mô hình zero-shot, bản dịch luôn tốt nhất. Với mô hình đã fine-tune, biểu diễn song ngữ tốt nhất. Fine-tune giúp DE +0.063 nhưng làm EN −0.122.
- **Bảng 3 (reranker trên top-100, MRR@5 trung bình):**

  | Reranker | MRR@5 |
  |---|---|
  | Baseline (GritLM-(F)) | 0.6394 |
  | Qwen3-Reranker-8B | 0.7380 |
  | Qwen3-8B, prompt instruction tùy biến | 0.7419 |
  | Nemotron-rerank-1B | 0.6930 |
  | Jina-v3 | 0.6634 |
  | Qwen3-Reranker-0.6B | 0.6330 |
  | `bge-reranker-v2-m3` (zero-shot) | **0.5301** |
- **Bảng 4:** rerank kiểm chứng listwise trên top-10 (LLM chọn 1 nguồn "best supports", cộng thêm +1 điểm) tăng thêm +0.013 đến +0.023.
- **Các đội khác:**
  - Outsider đứng nhất phần DE dù chỉ fine-tune retriever (Harrier-OSS-v1-27B) và reranker (Qwen3-VL-Reranker-8B) trên dữ liệu EN.
  - Boyes Boys dùng BM25 + dense, gộp bằng Random Forest, rồi rerank top-30 bằng Qwen3-Reranker-8B.
  - Overview nhận xét DE luôn kém EN và FR một chút.

### 3.7. SemEval-2025 Task 7 (claim → fact-check đã có, đa ngữ)

- Chiến lược phổ biến và thành công nhất (3 trong top-5 hệ thống có mô tả) là fine-tune embedding theo kiểu contrastive với in-batch negatives, rồi thêm hard negative.
- UniBuc-AE thấy hard negative giúp **nhiều hơn** trong track crosslingual. TIFIN India thấy 20 negative mỗi post là tốt nhất.
- Hai hướng "dịch sang EN + mô hình EN" (TIFIN) và "mô hình đa ngữ trên bản gốc" (RACAI) cho khác biệt "negligible".
- Ghép gốc + bản dịch giúp ở track monolingual nhưng thường **hại** ở track crosslingual (QUST_NLP).
- Pipeline nhiều tầng (rerank, weighted voting) giúp trong một số trường hợp, nhưng overview viết "results do not provide a conclusive evidence".

### 3.8. SciFact-Open và Climate-FEVER

- **SciFact-Open:** pool từ 4 mô hình. Hệ thống phát triển trên corpus nhỏ giảm ít nhất 15 F1 khi chuyển sang corpus 500K. Bài học áp dụng cho ta: đánh giá dựa trên pool có thể đánh giá thấp một retriever "khác kiểu" so với các hệ thống đã tạo ra pool.
- **Climate-FEVER:** là nguồn claim của ClimateCheck; bằng chứng là câu Wikipedia nên không dùng trực tiếp được cho retrieval abstract. Có thể dùng làm dữ liệu NLI bổ trợ. Đây là dữ liệu ngoài, được phép theo quy tắc. Tuy vậy, cần kiểm tra trùng lặp với claim test: claim test có thể bắt nguồn từ Climate-FEVER, và việc tìm chuỗi tiếng Anh trùng với claim test có thể bị coi là vi phạm luật "mapping back" (chưa xác minh với ban tổ chức).

---

## 4. Quy tắc 2027 tìm được

Nguồn: [trang task](https://nfdi4ds.github.io/nslp-sdp-2027/docs/climatecheck_shared_task.html) và [Codabench 18711](https://www.codabench.org/competitions/18711/) (các trang Overview, Data, Evaluation, Baselines và cấu hình phase, đọc qua API công khai ngày 2026-12-11).

| Hạng mục | Nội dung | Nguồn |
|---|---|---|
| Đầu vào | "Systems must use only the German or Arabic claims as input: using the original English claims, or mapping translated claims back to them (e.g. via the public ClimateCheck dataset), is not allowed." | Codabench Overview, Data |
| Mô hình ngoài và LLM | "Open-source models are encouraged, but closed-source models are allowed"; được dùng tài nguyên ngoài để train. Không có giới hạn riêng cho LLM. | Trang task |
| Công bố code | Bắt buộc; phải gửi link repo trước 2027-01-04, nếu không sẽ bị loại khỏi bảng xếp hạng cuối | Cả hai trang |
| Giới hạn nộp | Phase "Testing" từ 2026-11-24 đến 2027-01-04: `max_submissions_per_day = 100`, `max_submissions_per_person = 0` (có vẻ là không giới hạn tổng; chưa xác minh ý nghĩa của giá trị 0), `execution_time_limit = 600` s cho bước chấm điểm. Leaderboard chỉ hiện **lần nộp cuối**. File zip phải luôn có cả `predictions_ar.csv` và `predictions_de.csv`. | API phase 31598, trang Evaluation |
| Relevance của Task 1 | Evidentiary = Supports hoặc Refutes. **NEI = judged non-evidentiary**, bị tính phạt trong B-pref nếu xếp trên một abstract evidentiary | Trang Evaluation |
| B-pref và unjudged | "unjudged abstracts are ignored, and each retrieved evidentiary abstract is penalised by the judged non-evidentiary abstracts ranked above it"; chia cho min(R, 10); chỉ tính top-10 | Trang Evaluation |
| Chuẩn hóa | Mỗi metric chia cho min(R, K) (thay đổi so với 2025/2026). Trung bình trên các claim có ít nhất 1 abstract evidentiary; claim không được nộp gì thì nhận 0 | Trang Evaluation |
| Task 2 | Task2-Score = macro-F1 end-to-end trên **mọi** cặp gold; cặp gold không nằm trong top-10 bị tính là dự đoán NEI. Hệ thống hoàn hảo đạt khoảng 0.98. Macro-F1 và weighted-F1 trên các cặp đã judged chỉ để phân tích | Trang Evaluation |
| Unjudged sau hạn chót | "evaluated automatically and reported as additional scores", không vào leaderboard. Trang task viết "added to the gold data", mâu thuẫn nhẹ với Codabench (chưa xác minh) | Hai trang |
| Dữ liệu | 956 claim (780 train, 176 test), dịch máy rồi được 2 người bản ngữ mỗi ngôn ngữ hậu chỉnh theo giao thức ESA; 3.023 cặp train, 1.904 cặp test; cùng `claim_id` ở AR và DE | Codabench Data |
| Baseline 2027 | BGE-M3 top-100, `bge-reranker-v2-m3` (cả hai đều zero-shot), mDeBERTa-v3-base fine-tune trên AR + DE gộp chung. Dev tách 10% claim (78 claim) **giữ cùng claim ở cả AR và DE** để tránh rò rỉ qua bản dịch song song | Codabench Baselines |
| Ghi chú khác | 4 `claim_id` gốc từng chứa 2 claim khác nhau nên bị loại khỏi phép so sánh, khiến bảng tham chiếu chỉ tính 168/176 claim | Codabench Evaluation |

---

## 5. Đề xuất áp dụng cho hệ thống của chúng ta

Trạng thái của mọi đề xuất dưới đây: **đề xuất** (chưa cài đặt). Theo quy tắc dự án, mọi lựa chọn tham số phải dựa trên dev (tách theo claim, giữ cùng claim ở AR và DE). Không dùng Codabench để chọn tham số.

Nhận xét nền tảng trước khi đi vào từng đề xuất:
- B-pref ≤ R@10, và tỉ lệ B-pref/R@10 của chúng ta (khoảng 0.83–0.84) đã cao hơn Ant Bridge (0.70).
- R@2 và R@5 theo thước đo 2027 gần như là precision@2 và precision@5.

Vì vậy **ưu tiên số 1 là đưa thêm abstract evidentiary *đã được judged* vào top-10**, không phải tinh chỉnh thứ tự NEI. Ước lượng chi phí dưới đây là ước lượng thô, chưa đo trên T4.

### Đ1. Mở rộng độ sâu ứng viên trước reranker fine-tune (280 → 500–1000) — Ưu tiên: CAO

- **Căn cứ:**
  - akiepura_jlam: hybrid R@100 = 0.842, R@200 = 0.867, R@600 = 0.958.
  - Ant Bridge và ClimateSense rerank toàn bộ 5.000 ứng viên BM25. Overview 2025 nhấn mạnh "high recall in retrieval is effective".
- **Thay đổi:**
  - Trước hết, đo recall@{100, 280, 500, 1000} của tập ứng viên RRF 4 nhánh trên dev, riêng AR và DE.
  - Nếu recall@1000 cao hơn recall@280 đáng kể, nâng quota mỗi nhánh (ví dụ top-150 đến 250 mỗi nhánh) và cho `bge-reranker-v2-m3` fine-tune chấm toàn bộ. Giữ nguyên top-60 cho Qwen3-Reranker-4B.
- **Chi phí 2×T4:** cứ 1.000 ứng viên thì có 176k cặp mỗi view mỗi ngôn ngữ. Giả định khoảng 30–60 cặp/s fp16 ở max_len 512 (chưa đo) thì mất khoảng 50–100 phút mỗi view trên một GPU, giảm khoảng một nửa khi chia 2 GPU. Có thể cắt max_len xuống 384 hoặc cache điểm theo (claim, abstract).
- **Rủi ro:** reranker có thể đưa lên các abstract unjudged nhưng giống chủ đề (không được tính trong Recall@K); thời gian chạy vượt phiên 9 giờ nếu chạy cả 2 view × 2 ngôn ngữ × dev + test.

### Đ2. Ensemble reranker fine-tune theo kiểu Ant Bridge/ClimateSense — Ưu tiên: CAO

- **Căn cứ:**
  - Hướng này thắng cả 2025 (T1 0.457) lẫn 2026 (T1.1 0.466). Theo thước đo 2027 trên claim EN, Ant Bridge đạt 0.596.
  - Cấu hình đã công bố: margin ranking loss, 10 random + 5 hard negative cho mỗi positive, 5 biến thể (batch size và margin), gộp RRF với k nhỏ (ClimateSense dùng k=6).
- **Thay đổi so với hiện tại** (đang fine-tune 2 lớp cuối, 2 epoch, BCE với Supports/Refutes làm positive và NEI làm negative):
  - (a) Thêm 2–4 biến thể khác seed, margin hoặc base: `bge-reranker-v2-m3` trên claim gốc, `bge-reranker-v2-m3` trên bản dịch EN, và `bge-reranker-large` (chỉ EN) trên bản dịch.
  - (b) Thử margin ranking loss với hard negative là tổ hợp NEI đã judged + top-500 non-gold của BM25/CE, kèm random negative.
  - (c) Gộp các CE bằng RRF; tune k trong {6, 20, 40, 60} trên dev.
- **Chi phí:** khoảng 2.700 cặp train mỗi ngôn ngữ × 15 triplet ≈ 40k triplet. Mỗi mô hình mất khoảng 1–2 giờ trên một T4 nếu fine-tune toàn bộ ở max_len 512 (chưa đo). 3–4 mô hình chiếm khoảng 1 phiên Kaggle, chạy 2 GPU song song.
- **Rủi ro:**
  - Dev chỉ khoảng 78 claim nên phương sai lớn.
  - 4/5 mô hình của ClimateSense cùng một base, nên tính đa dạng thấp.
  - AlexUNLP thấy `bge-reranker-v2-m3` fine-tune bằng MNRL thua MiniLM-L12 zero-shot (validation 2025, dữ liệu ít hơn). Không được bỏ MiniLM-L12 khỏi fusion.

### Đ3. Fine-tune retriever dense (multilingual-e5-base) với hard negative — Ưu tiên: CAO

- **Căn cứ:**
  - Mọi đội top-4 năm 2025 đều fine-tune contrastive. EFC: e5 fine-tune 0.411 so với không fine-tune 0.401.
  - CheckThat! 2026: GritLM-F tăng MRR@5 phần DE thêm +0.063.
  - SemEval-2025 Task 7: hard negative giúp nhiều hơn ở crosslingual.
  - Thực tế "e5-large zero-shot hại" của ta không loại trừ việc *e5-base fine-tune* sẽ giúp.
- **Thay đổi:** fine-tune `multilingual-e5-base` bằng MNRL. Query là claim AR/DE (thêm một view là bản dịch EN), positive là abstract Supports/Refutes, hard negative gồm NEI đã judged + BM25 top-k non-gold (khoảng 5–20 mỗi query theo TIFIN). Encode lại corpus rồi thay nhánh dense hiện tại (hoặc thêm làm nhánh thứ 5).
- **Chi phí:** train dưới 1 giờ. Encode lại 394k abstract bằng e5-base mất khoảng 30–60 phút trên một T4 (chưa đo).
- **Rủi ro:**
  - Overfit với 702 claim train.
  - Như Claim2Source, fine-tune có thể làm một ngôn ngữ tốt lên nhưng ngôn ngữ kia kém đi; cần đo riêng AR và DE và cân nhắc giữ cả nhánh zero-shot trong RRF.
  - Rò rỉ nếu dev không giữ cùng claim ở cả hai ngôn ngữ.

### Đ4. Cải thiện bản dịch AR (và DE): dịch bằng LLM, nhiều bản dịch, ghép bằng RRF — Ưu tiên: TRUNG BÌNH–CAO

- **Căn cứ:**
  - Claim2Source, bảng 2: BM25 trên claim DE gốc đạt 0.0719, trên bản dịch đạt 0.2844. Mọi mô hình zero-shot đều tốt hơn với bản dịch.
  - Các đội mạnh dịch bằng LLM: Claim2Source dùng Qwen3-8B, TIFIN dùng Aya-expanse-8B.
  - Ở hệ thống của ta, AR yếu hơn DE.
  - Theo paper NLLB, dữ liệu `ajp_Arab` (South Levantine) được tạo bằng cách dịch từ tiếng Anh. Pipeline hiện dùng `apc_Arab` (North Levantine).
- **Thay đổi:**
  - (a) Thử thêm `ajp_Arab` và `arb_Arab` làm `src_lang` cho NLLB (gần như miễn phí).
  - (b) Thử NLLB-200-3.3B (khoảng 6.6 GB fp16, vừa một T4) hoặc LLM 7–9B (Qwen2.5-7B-Instruct hoặc Aya-expanse-8B) để dịch.
  - (c) Dùng nhiều bản dịch làm các truy vấn BM25/dense riêng rồi gộp bằng RRF, thay vì chọn một bản.
  - Chọn trên dev bằng recall của tập ứng viên, không dùng BLEU.
- **Chi phí:** 956 claim × vài bản dịch, khoảng 10–30 phút trên một T4.
- **Rủi ro:**
  - LLM có thể "chuẩn hóa" phương ngữ sai hoặc thêm nội dung không có trong claim.
  - SemEval-2025 (QUST_NLP) cảnh báo việc ghép gốc + dịch có thể hại ở crosslingual, nên đo từng nhánh riêng.
  - Tuyệt đối không dùng bản dịch để tra cứu claim EN gốc.

### Đ5. LLM rerank mạnh hơn ở đỉnh danh sách — Ưu tiên: TRUNG BÌNH

- **Căn cứ:**
  - akiepura_jlam: RankGPT top-20 tăng R-score từ 0.3920 lên 0.4386 (+0.047). Riêng LLM cho B-pref 0.5016, so với 0.4270 khi chỉ dùng CE.
  - Claim2Source: `Qwen3-Reranker-8B` +0.099 MRR@5 trong khi bản 0.6B −0.006, nghĩa là cỡ mô hình quan trọng. Điều này nhất quán với việc 0.6B hại còn 4B giúp ở hệ thống của ta.
- **Thay đổi (chọn một):**
  - (a) Tune trọng số Qwen3-Reranker-4B (hiện cố định 0.35) và độ sâu (top-60 so với top-100) trên dev.
  - (b) Thử `Qwen3-Reranker-8B` ở 8-bit/4-bit, hoặc tensor-parallel trên 2 T4 bằng vLLM (fp16, khoảng 16 GB trọng số).
  - (c) Thêm bước listwise trên top-20 bằng LLM instruct 14B lượng tử hóa (ví dụ Qwen2.5-14B-Instruct-AWQ hoặc Qwen3-14B-AWQ). Prompt định nghĩa "evidentiary bất kể Supports hay Refutes" như akiepura_jlam. Fusion α·CE + (1−α)·LLM, tune α trên dev.
- **Chi phí:** khoảng 176 claim × 20 abstract × 300 token ≈ 1M token prefill mỗi ngôn ngữ, khoảng 0.5–2 giờ trên T4 (chưa đo). T4 không hỗ trợ bf16 nên phải chạy fp16 hoặc AWQ.
- **Rủi ro:** thiên vị vị trí của listwise; lỗi parse; tràn VRAM; mô hình 14B lượng tử hóa trên claim AR có thể kém hơn khi dùng bản dịch EN (cần thử cả hai).

### Đ6. Thêm nhánh SPLADE-v3 trên bản dịch EN — Ưu tiên: TRUNG BÌNH

- **Căn cứ:** akiepura_jlam:
  - SPLADE là retriever đơn tốt nhất (R@10 0.2190, so với BM25 0.1803 và dense 0.1660).
  - Với CE phía sau: SPLADE + CE đạt R-score 0.3686, so với 0.3389 của Dense + CE.
- **Thay đổi:** encode corpus bằng `naver/splade-v3`, truy vấn bằng bản dịch EN, rồi đưa vào RRF thành nhánh thứ 5.
- **Chi phí:** encode 394k abstract khoảng 1–2 giờ trên T4 (chưa đo). Chỉ mục sparse cần vài GB RAM.
- **Rủi ro:** giấy phép SPLADE-v3 là non-commercial (chấp nhận được cho nghiên cứu, cần ghi rõ khi công bố code); trùng tín hiệu với BM25.

### Đ7. Task 2: hiệu chỉnh cho macro-F1 end-to-end và nâng cấp verifier — Ưu tiên: TRUNG BÌNH

- **Căn cứ:**
  - Task2-Score 2027 là macro-F1, nên Refutes (khoảng 14–15%) có trọng số bằng hai lớp còn lại.
  - Refutes là nhãn khó nhất năm 2026. Lỗi phổ biến nhất là NEI bị đoán thành Supports.
  - Ant Bridge ràng buộc NEI ≥ 30%; ClimateSense dặn "khi phân vân thì chọn NEI".
  - EFC: DeBERTa-v3-large NLI fine-tune đạt 1.257, so với Qwen3-14B reasoning 1.291.
  - ClimateSense: `gpt-oss-120b` tốt hơn DeBERTa-large trên validation của họ.
- **Thay đổi:**
  - (a) Trên dev, mô phỏng đúng Task2-Score (cặp gold ngoài top-10 tính là NEI) rồi tối ưu bias logit từng lớp hoặc ngưỡng cho DeBERTa hiện tại.
  - (b) Thay DeBERTa-v3-base bằng `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, fine-tune trên (bản dịch EN của claim, abstract).
  - (c) Tùy chọn: ensemble với LLM 14B AWQ zero-shot, prompt nghiêm ngặt kiểu ClimateSense, đầu ra JSON.
  - Quy tắc cho phép mô hình đóng (Gemini hoặc GPT) nếu nhóm có API.
- **Chi phí:**
  - (a) không đáng kể.
  - (b) khoảng 1–2 giờ T4.
  - (c) khoảng 1.760 cặp mỗi ngôn ngữ; với 14B AWQ trên T4 khoảng 1–2 giờ mỗi ngôn ngữ (chưa đo).
- **Rủi ro:**
  - Dev nhỏ làm hiệu chỉnh ngưỡng không ổn định.
  - **Không** dùng các checkpoint đã train trên claim EN của ClimateCheck (`xplainlp/DeBERTa-v3-large-…-climatecheck`, `xplainlp/e5-large-v2-climatecheck`, `rausch/deberta-climatecheck-…`) khi chưa hỏi ban tổ chức. Luật cấm "using the original English claims", và các mô hình này đã học từ claim EN (của tập train, không phải test). Đây là vùng xám.

### Đ8. Giữ các tín hiệu "khớp pool" (BM25, MiniLM-L12) — Ưu tiên: TRUNG BÌNH (nguyên tắc, không tốn chi phí)

- **Căn cứ:**
  - Khoảng 65% cặp gold test (1.233/1.904) đến từ run của các đội 2025: BM25 kết hợp BGE hoặc MiniLM CE. 671 cặp còn lại đến từ BM25 → MiniLM-L12.
  - Trong Recall@K, abstract unjudged bị tính là không relevant.
  - Ban tổ chức 2026 xác nhận leaderboard thưởng cho hệ thống bám pool.
- **Thay đổi:** không loại BM25 hay MiniLM-L12 khỏi fusion ngay cả khi một retriever "ngữ nghĩa hơn" có vẻ tốt. Khi thêm nhánh mới, đo thêm "tỉ lệ abstract đã judged trong top-10" trên dev. Lưu ý dev dùng gold của train, nơi pool gốc chủ yếu đến từ BM25 + MiniLM-L12 nên có thể lệch khác pool test.
- **Rủi ro:** tối ưu theo artifact của pool thay vì chất lượng thật. Điểm Ev2R báo cáo riêng sau hạn chót có thể phản ánh khác. Giả thuyết "e5-large hại vì kéo về abstract unjudged" **chưa được kiểm chứng**.

### Đ9. Rerank thích ứng trên đồ thị corpus — Ưu tiên: THẤP

- **Căn cứ:** AlexUNLP-FMT tăng khoảng +2.6% trên validation (đồ thị all-MiniLM-L6, k=10, 20 vòng).
- **Thay đổi:** dựng đồ thị kNN từ embedding e5 sẵn có. Sau khi rerank, bổ sung láng giềng của top-p vào tập ứng viên rồi rerank lại.
- **Chi phí:** kNN 394k × 10 bằng FAISS trên GPU khoảng 10–20 phút, cộng thêm các vòng rerank.
- **Rủi ro:** kéo về các abstract unjudged; lợi ích nhỏ.

### Những điều không nên làm hoặc cần tránh

- Không quay lại Qwen3-Reranker-0.6B: hai nguồn độc lập cùng cho thấy nó không giúp (dữ liệu của ta và Claim2Source −0.006).
- Không dùng `bge-reranker-v2-m3` zero-shot làm reranker chính: Claim2Source −0.109; baseline 2027 chỉ đạt AR 0.1726.
- Không dùng điểm Codabench để chọn tham số (quy tắc dự án). Leaderboard chỉ hiện lần nộp cuối, nên lần nộp chính thức cuối cùng phải là cấu hình tốt nhất trên dev.
- Không dùng bất kỳ cơ chế nào ánh xạ claim AR/DE về claim EN gốc, kể cả gián tiếp như tìm chuỗi gần nhất trong Climate-FEVER hay MultiFC.

### Thứ tự thực hiện gợi ý

1. Đo recall ứng viên (Đ1, chỉ đo, gần như miễn phí).
2. Thử bias/ngưỡng Task 2 (Đ7a) và các `src_lang` NLLB (Đ4a), đều rẻ.
3. Fine-tune e5 (Đ3) và ensemble CE (Đ2), mỗi việc một phiên.
4. Thử dịch bằng LLM (Đ4b/c) và LLM rerank (Đ5).
5. SPLADE (Đ6), graph rerank (Đ9).

---

## 6. Tài liệu tham khảo

ClimateCheck:

1. Abu Ahmad, R., Usmanova, A., Rehm, G. (2025). *The ClimateCheck Shared Task: Scientific Fact-Checking of Social Media Claims about Climate Change.* SDP 2025, tr. 263–275. https://aclanthology.org/2025.sdp-1.24/ (PDF: https://aclanthology.org/2025.sdp-1.24.pdf)
2. Abu Ahmad, R., Usmanova, A., Rehm, G. (2025). *The ClimateCheck Dataset: Mapping Social Media Claims About Climate Change to Corresponding Scholarly Articles.* SDP 2025. https://aclanthology.org/2025.sdp-1.5/
3. Wang, J., Chen, K., Chen, Z., He, P., Zheng, W. (2025). *Winning ClimateCheck: A Multi-Stage System with BM25, BGE-Reranker Ensembles, and LLM-based Analysis for Scientific Abstract Retrieval.* SDP 2025, tr. 276–280. https://aclanthology.org/2025.sdp-1.25/; code: https://github.com/cklcklcklckl/climatecheck_1st_solution
4. Upravitelev, M. et al. (2025). *Comparing LLMs and BERT-based Classifiers for Resource-Sensitive Claim Verification in Social Media.* SDP 2025, tr. 281–287. https://aclanthology.org/2025.sdp-1.26/; code: https://github.com/XplaiNLP/climatecheck-submission
5. Fathallah, M., ElMakky, N., Torki, M. (2025). *AlexUNLP-FMT at ClimateCheck Shared Task: Hybrid Retrieval with Adaptive Similarity Graph-based Reranking…* SDP 2025, tr. 288–292. https://aclanthology.org/2025.sdp-1.27/; code: https://github.com/Mahmoud-Mohammed-Fathallah/climatecheck-shared-task
6. Kiepura, A., Lam, J. (2025). *ClimateCheck2025: Multi-Stage Retrieval Meets LLMs for Automated Scientific Fact-Checking.* SDP 2025, tr. 293–306. https://aclanthology.org/2025.sdp-1.28/; code: https://github.com/annamkiepura/ClimateCheck
7. Abu Ahmad, R., Upravitelev, M., Usmanova, A., Solopova, V., Rehm, G. (2026). *ClimateCheck 2026: Scientific Fact-Checking and Disinformation Narrative Classification of Climate-related Claims.* NSLP 2026 @ LREC 2026. https://arxiv.org/abs/2603.26449 (Anthology: https://aclanthology.org/2026.nslp-1.6/)
8. Ehrhart, T., Burel, G., Troncy, R. (2026). *ClimateSense at ClimateCheck 2026.* NSLP 2026, tr. 66–77. https://aclanthology.org/2026.nslp-1.7/; code: https://github.com/climatesense-project/climatesense-climatecheck2026
9. Liang, S., Adjali, O., Sonntag, D. (2026). *Towards Efficient Self-Explainable Climate-Related Claim Verification with Generative Models.* NSLP 2026, tr. 255–260. https://aclanthology.org/2026.nslp-1.25/
10. Proceedings NSLP 2026: https://aclanthology.org/volumes/2026.nslp-1/; Proceedings SDP 2025: https://aclanthology.org/volumes/2025.sdp-1/
11. Trang task ClimateCheck 2026: https://nfdi4ds.github.io/nslp2026/docs/climatecheck_shared_task.html
12. Trang task ClimateCheck 2027: https://nfdi4ds.github.io/nslp-sdp-2027/docs/climatecheck_shared_task.html
13. Codabench ClimateCheck 2027: https://www.codabench.org/competitions/18711/ (API: https://www.codabench.org/api/competitions/18711/, leaderboard: https://www.codabench.org/api/phases/31598/get_leaderboard/)
14. Baseline 2026: https://github.com/XplaiNLP/ClimateCheck-2026-Baseline/; Ev2R của ClimateCheck: https://github.com/ryabhmd/climatecheck/tree/master/automatic_eval
15. Dữ liệu: https://huggingface.co/datasets/rabuahmad/climatecheck-cl; https://huggingface.co/datasets/rabuahmad/climatecheck_publications_corpus

Task liên quan:

16. Peng, Q., Moro, R., Gregor, M., Srba, I. et al. (2025). *SemEval-2025 Task 7: Multilingual and Crosslingual Fact-Checked Claim Retrieval.* https://arxiv.org/abs/2505.10740
17. Devadiga, P. J. et al. (2025). *TIFIN India at SemEval-2025: Harnessing Translation to Overcome Multilingual IR Challenges in Fact-Checked Claim Retrieval.* https://arxiv.org/abs/2504.16627
18. Liu et al. (2025). *QUST_NLP at SemEval-2025 Task 7: A Three-Stage Retrieval Framework…* https://arxiv.org/abs/2506.17272
19. Hafid, S. et al. (2025). *Overview of the CLEF-2025 CheckThat! Lab Task 4 on Scientific Web Discourse.* CEUR-WS Vol-4038. https://ceur-ws.org/Vol-4038/paper_54.pdf
20. *Overview of the CLEF-2026 CheckThat! Lab Task 1 on Source Retrieval for Scientific Web Claims.* CEUR-WS Vol-4283. https://ceur-ws.org/Vol-4283/paper51.pdf
21. Schreieder, T., Khandelwal, H., Zhong, Y.-L., Färber, M. (2026). *Claim2Source at CheckThat! 2026: Improving Multilingual Scientific Claim–Source Retrieval with Verification-based Re-Ranking.* https://arxiv.org/abs/2607.04043
22. *The CLEF-2026 CheckThat! Lab: Advancing Multilingual Fact-Checking.* https://arxiv.org/abs/2602.09516
23. Wadden, D. et al. (2022). *SciFact-Open: Towards open-domain scientific claim verification.* Findings of EMNLP 2022. https://arxiv.org/abs/2210.13777
24. Diggelmann, T. et al. (2020). *CLIMATE-FEVER: A Dataset for Verification of Real-World Climate Claims.* https://arxiv.org/abs/2012.00614
25. Huang, K.-H., Zhai, C., Ji, H. (2022). *CONCRETE: Improving Cross-lingual Fact-checking with Cross-lingual Retrieval.* COLING 2022. https://aclanthology.org/2022.coling-1.86/
26. Wang, J., Zuo, L., Peng, S., Plank, B. (2024). *MultiClimate: Multimodal Stance Detection on Climate Change Videos.* NLP4PI @ EMNLP 2024. https://aclanthology.org/2024.nlp4pi-1.27/
27. NLLB Team (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation.* https://arxiv.org/abs/2207.04672
28. Buckley, C., Voorhees, E. (2004). *Retrieval evaluation with incomplete information.* SIGIR 2004 (định nghĩa B-pref; trích qua overview 2025/2026, không đọc trực tiếp).
