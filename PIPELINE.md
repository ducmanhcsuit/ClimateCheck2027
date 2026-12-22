# Pipeline ClimateCheck 2027 (V5)

Hệ thống nhận một claim tiếng Ả Rập hoặc tiếng Đức, trả về 10 abstract khoa học tiếng Anh liên quan nhất (Task 1), mỗi abstract kèm nhãn Supports / Refutes / Not Enough Information (Task 2).

```mermaid
flowchart TD
    D[("Dữ liệu cuộc thi<br/>394.269 abstract, 780 + 176 claim mỗi ngôn ngữ")] --> P["00 · Shared Preprocessing<br/>chuẩn hóa, một bản dịch, 5 fold"]
    P --> S["01 · Sparse<br/>BM25, RM3, SPLADE"]
    P --> E["02 · Dense<br/>e5, jina, Qwen3"]
    P --> G["03 · Graph<br/>PageRank trên thực thể"]
    P --> C["04 · ColBERT<br/>MaxSim"]
    P --> H["05 · Generative<br/>HyDE, multi-query"]
    S --> B[("branches/*.parquet<br/>cùng một định dạng")]
    E --> B
    G --> B
    C --> B
    H --> B
    B --> F["06 · Candidate Fusion<br/>pool V44, E0–E4"]
    F --> A{"07 · Adaptive Agent<br/>đủ bằng chứng?"}
    A -- "Cần tìm thêm" --> R["Additional Retrieval<br/>truy vấn mới, BM25 + dense"]
    R --> A
    A -- "Đủ" --> X[("Final Candidate Pool<br/>E5, E5_control")]
    F -. "E0–E4 không qua agent" .-> K
    X --> K["08 · Reranking"]
    K --> V["08 · Verification<br/>Supports / Refutes / NEI"]
    V --> Z["File nộp ZIP"]
```

| Bước | Notebook | Mã nguồn |
|---|---|---|
| Dữ liệu dùng chung | `00` | `src/climatecheck/preprocessing/build_shared.py` |
| Năm nhánh truy hồi | `01`–`05` | `src/climatecheck/retrieval/` |
| Gộp ứng viên | `06` | `src/climatecheck/fusion/fuse.py`, `pooling.py` |
| Agent | `07` | `src/climatecheck/fusion/agent.py` |
| Rerank, gán nhãn, nộp bài | `08` | `src/climatecheck/rerank/` |

## Hợp đồng dữ liệu

Mỗi nhánh xuất `branches/<retriever>.parquet`, tối đa 600 abstract cho mỗi claim:

| Cột | Ý nghĩa |
|---|---|
| `claim_id`, `lang` | claim |
| `abstract_id` | abstract |
| `score`, `rank` | điểm (không tăng theo hạng) và hạng từ 1 |
| `retriever` | tên nhánh |

- Tệp mang `shared_key` của notebook 00. Notebook 06 từ chối nhánh được tính trên dữ liệu hoặc bản dịch khác.
- Một nhánh lỗi hoặc chưa chạy không làm hỏng phần còn lại: notebook 06 bỏ qua thí nghiệm cần nhánh đó. Chỉ `01` và `02` là bắt buộc, vì chúng dựng lại pool V4.4 làm mốc.
- Nhánh học từ nhãn train phải xuất dự đoán OOF. Năm nhánh hiện tại đều không dùng nhãn; bước gộp ở notebook 06 có dùng và chạy ngoài fold.

## Thí nghiệm

| Pool | Nhánh | Câu hỏi |
|---|---|---|
| `V44` | đúng 6 nhánh của V4.4 | mốc |
| `E0` | sparse + dense | SPLADE, RM3, Qwen3 có thêm gì so với V4.4? |
| `E1` / `E2` / `E3` | E0 + graph / colbert / generative | từng nhánh đóng góp gì? |
| `E4` | tất cả | |
| `E5` | E4 + agent | so với `E5_control`: cùng số ứng viên thêm, không có agent |

**Nguyên tắc đánh giá:** chọn cấu hình bằng T1 OOF 5-fold theo claim trên train (notebook 08). Recall của pool chỉ để chẩn đoán. Codabench chỉ dùng để đánh giá cuối.

Cách chạy: [`docs/experiments/v5_notebooks.md`](docs/experiments/v5_notebooks.md). Kết quả: [`PROGRESS.md`](PROGRESS.md). Phiên bản trước (V4.4): [`docs/experiments/v4_notebook.md`](docs/experiments/v4_notebook.md).
