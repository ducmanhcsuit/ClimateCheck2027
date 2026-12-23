# Kiến trúc pipeline ClimateCheck 2027 (v2.1.0 baseline)

Tài liệu này mô tả pipeline đang dùng trong [`notebooks/archive/climatecheck-2027.ipynb`](../../../notebooks/archive/climatecheck-2027.ipynb) (v2.1.0). Với `EXPERIMENT="baseline"`, pipeline đạt **Task 1 AR = 0.3742** trên Codabench (xem [`PROGRESS.md`](../../../PROGRESS.md)). Notebook ablation [`climatecheck-2027-ablation.ipynb`](../../../notebooks/archive/climatecheck-2027-ablation.ipynb) giữ nguyên pipeline này, chỉ bổ sung đo lường và các cờ ablation mới.

Thiết kế đề xuất trong `ClimateCheck_2027_Proposed_Architecture.drawio` và `execution_plan.md` là thiết kế nghiên cứu chưa benchmark. Pipeline mô tả dưới đây là pipeline đã thực sự chạy và nộp.

## 1. Quy định cuộc thi (đã đối chiếu nguồn)

| Nội dung | Quy định | Nguồn |
|---|---|---|
| Task 1 | Cho claim AR hoặc DE và corpus bài báo tiếng Anh, truy hồi top 10 abstract liên quan nhất. | [Trang task][task] |
| Task 2 | Phân loại từng cặp claim–abstract đã truy hồi thành `Supports`, `Refutes` hoặc `Not Enough Information`. Có thể chỉ làm Task 1, hoặc làm cả hai (end-to-end). | [Trang task][task] |
| Metric Task 1 | Recall@2, @5, @10 và B-Pref trên top 10; xếp hạng theo trung bình bốn chỉ số. Mỗi chỉ số được chuẩn hóa để hệ thống hoàn hảo đạt 1.0. | [Trang task][task] |
| Metric Task 2 | Macro-F1 end-to-end trên mọi cặp gold; cặp gold không được truy hồi tính là NEI. Có báo cáo thêm macro/weighted-F1 trên các cặp đã truy hồi và có annotation. | [Trang task][task] |
| Ngôn ngữ | AR (Levantine) và DE được chấm và xếp hạng riêng. | [Trang task][task] |
| Gold sau hạn nộp | Các abstract được truy hồi nhưng chưa có annotation sẽ được đánh giá tự động và thêm vào gold; điểm cuối cùng tính trên gold mở rộng. | [Trang task][task] |
| Dữ liệu | Corpus gồm 394,269 abstract (OpenAlex + S2ORC). Train có 3,023 cặp claim–abstract; test có 1,904 cặp, nhãn giữ phía Codabench. | [Trang task][task], [claims HF][cl], [corpus HF][corpus] |
| Đầu vào | Chỉ dùng claim AR/DE. Cấm dùng claim tiếng Anh gốc và cấm ánh xạ ngược về claim gốc (ví dụ qua bộ ClimateCheck tiếng Anh công khai). | [Trang task][task] |
| Tài nguyên ngoài | Khuyến khích model mã nguồn mở, model đóng vẫn được phép. Được dùng thêm tài nguyên ngoài để huấn luyện. | [Trang task][task] |
| Mã nguồn | Bắt buộc công bố mã nguồn (ví dụ repo GitHub công khai) trước hạn system submission. Nếu không, bài nộp không được xếp hạng cuối. | [Trang task][task] |
| Lịch | Hạn nộp hệ thống 04-01-2027; hạn nộp bài báo 11-01-2027. | [Trang task][task] |
| Kaggle | Một người chỉ được có một tài khoản; T4×2 là hai GPU 16 GB riêng biệt. | [Kaggle Terms][kterms], `execution_plan.md` |

**Chưa xác minh được** (trang Codabench trả về rỗng khi đọc tự động ngày 10-12-2026):

- Số lượt nộp mỗi ngày và tổng số lượt.
- Tên và ngày của từng phase.
- Schema file nộp chính thức.
- Công thức B-Pref, cách chuẩn hóa Recall@K, và quy tắc xử lý điểm bằng nhau.
- **Abstract có nhãn NEI có được coi là "relevant" trong Task 1 hay không.**

Schema đang dùng là ZIP chứa `predictions_ar.csv` và `predictions_de.csv` với các cột `claim_id, abstract_id, rank, label`, mỗi claim 10 dòng. Codabench đã chấp nhận schema này (theo notebook) nhưng chưa đối chiếu với tài liệu chính thức.

[task]: https://nfdi4ds.github.io/nslp-sdp-2027/docs/climatecheck_shared_task.html
[cl]: https://huggingface.co/datasets/rabuahmad/climatecheck-cl
[corpus]: https://huggingface.co/datasets/rabuahmad/climatecheck_publications_corpus
[kterms]: https://www.kaggle.com/terms

## 2. Sơ đồ pipeline

```mermaid
flowchart TD
    C["Claim AR / DE<br/>(176 test mỗi ngôn ngữ + train)"] --> MT["04 Dịch NLLB-200-600M<br/>apc_Arab / deu_Latn → eng_Latn, beam 3"]
    CORP["Corpus 394,269 abstract<br/>title + abstract, NFKC"] --> BM25IDX["05 Chỉ mục BM25 SQLite FTS5<br/>porter unicode61"]
    CORP --> DIDX["06 Encode corpus multilingual-e5-base<br/>320 token, mean pool, FAISS IP"]

    MT -->|claim tiếng Anh| B1["BM25 đầy đủ<br/>title ×2, top 600"]
    MT -->|claim tiếng Anh| B2["BM25 từ hiếm<br/>≤8 từ, title ×3, top 600"]
    C -->|claim gốc| D1["Dense claim gốc, top 600"]
    MT -->|claim tiếng Anh| D2["Dense claim dịch, top 600"]
    BM25IDX --> B1 & B2
    DIDX --> D1 & D2

    B1 & B2 & D1 & D2 --> F["07 RRF k=40, sparse weight chọn trên dev<br/>quota top-35 mỗi nhánh → 280 ứng viên"]

    TR["Train chính thức<br/>(dev = 15% claim_id, seed 27)"] -.-> FT["08 Fine-tune bge-reranker-v2-m3<br/>2 layer cuối, 2 epoch"]
    F --> R1["09 BGE view gốc"] & R2["09 BGE view tiếng Anh"] & R3["09 MiniLM-L12 tiếng Anh"]
    FT -.-> R1 & R2
    R1 & R2 & R3 & F --> E["RRF ensemble k=20<br/>rank weights chọn trên dev"]
    E -->|tùy chọn qwen*| Q["Qwen3-Reranker 0.6B/4B<br/>top 60 hoặc 280, RRF weight 0.35"]
    E --> P["Top 30 (NLI_POOL)"]
    Q --> P

    TR -.-> NFT["10 Fine-tune DeBERTa-v3-base NLI<br/>2 layer cuối"]
    P --> NLI["10 NLI: abstract đầy đủ + cửa sổ bằng chứng<br/>window weight / neutral bias chọn trên dev"]
    NFT -.-> NLI
    NLI --> RR["Rerank nhẹ theo P(non-neutral)<br/>weight ∈ {0, .06, .12, .20} chọn trên dev"]
    RR --> OUT["11 Top 10 + nhãn → ZIP<br/>predictions_ar.csv, predictions_de.csv"]
```

## 3. Bảng stage

Thời gian và bộ nhớ trên T4 **chưa được đo**: chưa có log Kaggle hay manifest nào trong repo. Notebook ablation ghi `stage_seconds` và `gpu_peak_allocated_gb` vào manifest để điền vào bảng này.

| Stage | Model (revision) | Tham số chính | Đầu ra | Thời gian / bộ nhớ T4 |
|---|---|---|---|---|
| 01 config | — | `SEED=27`, `DEV_FRACTION=0.15`, `TRAIN_EPOCHS=2` | hằng số | — |
| 02 imports | — | 2 GPU nếu có; resolve revision `main` sang SHA | — | chưa đo |
| 03 data | — | tự nhận diện schema; kiểm tra 394,269 abstract và 176 claim test mỗi ngôn ngữ; train/test không trùng `claim_id` | `documents`, `claims`, `judgments` | chưa đo |
| 04 dịch | `facebook/nllb-200-distilled-600M` (`f8d333a`) | beam 3, `max_new_tokens=192`, batch 8; cache theo nội dung | `english` | chưa đo |
| 05 BM25 | SQLite FTS5 | top 600 mỗi nhánh; mở rộng từ đồng nghĩa (CO2, CH4…) | `lexical` | chưa đo (build index một lần mỗi phiên) |
| 06 dense | `intfloat/multilingual-e5-base` (`ea6fe3b`) | 320 token, batch 24/GPU, khối 4096, vector fp16 trên đĩa | `dense`, `dense_en` | chưa đo; **ứng viên bottleneck** vì phải encode 394k abstract mỗi phiên |
| 07 fusion | — | RRF k=40; sparse weight ∈ {.25, .40, .55, .70} chọn theo recall@280 trên dev | `candidates` (280) | CPU, nhanh |
| 08 adaptation | `BAAI/bge-reranker-v2-m3` (`953dc6f`) | 2 layer cuối, lr 1e-5, batch 4, chọn epoch theo BCE trên dev | `tuned_weights` | chưa đo |
| 09 rerank | BGE (2 view) + `cross-encoder/ms-marco-MiniLM-L12-v2` (`d1ad1e3`); tùy chọn `Qwen/Qwen3-Reranker-0.6B` (`6e9e698`) hoặc `-4B` (`f16fc5d`) | 512 token; rank weights chọn trong 6 tổ hợp; Qwen 768 token | `base_rankings`, `pre_rankings` (top 30) | chưa đo; **ứng viên bottleneck**: 280 × 2 view × (352 claim test + dev) cặp BGE |
| 10 NLI | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (`6f5cf0a`), fp32 | 512 token; window weight ∈ {0, .25, .5}, neutral bias ∈ {-.5, 0, .5}, NLI rerank weight chọn trên dev | `rankings`, `pair_labels` | chưa đo |
| 11 submission | — | kiểm tra lại schema và CRC của ZIP; ghi manifest JSON | ZIP + manifest | nhanh |

## 4. Bottleneck và rủi ro

Các bottleneck dưới đây được suy ra từ mã; chưa có số đo.

1. **Encode lại corpus ở mỗi phiên.** `CACHE_DIR=/kaggle/temp` mất khi phiên kết thúc, nên mọi run đều dịch, build BM25 và encode 394k abstract lại từ đầu. Với một tài khoản Kaggle và quota GPU có hạn, chi phí này lặp lại ở mọi ablation. Notebook ablation có `CACHE_IMPORT`/`CACHE_EXPORT` để dùng lại cache.
2. **Cross-encoder trên 280 ứng viên × 2 view.** Đây là phần GPU lớn nhất sau encode corpus. Qwen 4B hoặc `qwen06_full` làm phần này tăng thêm nhiều.
3. **Mọi nhánh tiếng Anh phụ thuộc vào chất lượng dịch.** BM25, dense nhánh dịch, BGE view tiếng Anh, MiniLM và NLI đều dùng bản dịch NLLB-600M. Dịch tiếng Ả Rập Levantine (`apc_Arab`) có thể kém hơn tiếng Đức. Điểm DE chưa biết nên chưa so được.

Rủi ro:

1. **Nhãn NEI có tính là relevant hay không.** Dev metric và mục tiêu fine-tune reranker đều giả định relevant = Supports/Refutes, còn NEI là non-relevant. Nếu scorer chính thức coi mọi cặp có annotation là relevant, dev metric sẽ lệch khỏi điểm test. Cần xác minh trên Codabench hoặc diễn đàn.
2. **Dev nhỏ và bị dùng lại nhiều lần.** Dev dùng cho 5 lượt lựa chọn: sparse weight, rank weights, Qwen weight, NLI calibration và NLI rerank weight. Vì vậy điểm dev lạc quan và nhiễu; phải so theo cặp trên cùng dev split.
3. **Recall@K và B-Pref tự tính chỉ là xấp xỉ.** Công thức chính thức chưa được công bố đầy đủ. Ngoài ra, gold test sẽ được mở rộng sau hạn nộp, nên B-Pref cục bộ (chỉ dùng cặp đã có annotation) có thể khác điểm cuối cùng.
4. **Tính tái lập.** Các cờ `e5_large`, `bge_m3` và `mt_nllb13b` resolve `main` lúc chạy; SHA thực tế được ghi trong manifest. Qwen-0.6B dùng SHA rút gọn `6e9e698`. Notebook v2.1.0 chưa được commit vào git.
5. **Hạ tầng.** Chỉ có một người điều khiển, nên chỉ dùng một tài khoản Kaggle (theo Kaggle Terms) và các run phải xếp hàng tuần tự. Quota GPU theo tuần và giới hạn thời gian mỗi phiên cần kiểm tra trong tài khoản Kaggle; chưa ghi nhận số cụ thể.
6. **Bắt buộc công bố mã nguồn.** Repo nộp phải công khai trước 04-01-2027.

## 5. Notebook liên quan

- `notebooks/archive/ClimateCheck2027_V3_1_LAERV.ipynb`: lớp rescoring hậu kỳ trên ZIP V2, chỉ đổi thứ tự và giữ nguyên nhãn. Chưa có kết quả benchmark; không nằm trong kế hoạch ablation đợt 1.
- `notebooks/archive/climatecheck-2027-ablation.ipynb`: notebook chạy ablation (v2.2.0). Xem [`docs/experiments/ablation_plan.md`](../../experiments/ablation_plan.md).
