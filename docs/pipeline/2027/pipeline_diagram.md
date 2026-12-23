# Sơ đồ pipeline ClimateCheck 2027

- **Ngày xuất:** 11-12-2026.
- **Nguồn đối chiếu:** mã trong [`notebooks/archive/climatecheck-2027.ipynb`](../../../notebooks/archive/climatecheck-2027.ipynb) (v2.1.0), [`architecture.md`](architecture.md), [`v3_structural_proposal.md`](v3_structural_proposal.md), [`PROGRESS.md`](../../../PROGRESS.md).
- Bản xem trên trình duyệt: [`pipeline_diagram.html`](pipeline_diagram.html).

## 1. Pipeline đang chạy (v2.1.0)

Sơ đồ dưới đây là pipeline đã nộp. Nhánh Qwen3-Reranker-4B (nét đứt) chỉ bật với `EXPERIMENT="qwen4"`.

| Mốc | Submission | Task 1 AR |
|---|---|---|
| V2.1.0-baseline (không Qwen) | 1094812 | 0.3742 |
| v2.1.0 `qwen4` (cao nhất hiện tại) | 1097284 | 0.3911 |

```mermaid
flowchart TD
    subgraph IN["Đầu vào"]
        C["Claim AR / DE<br/>176 test mỗi ngôn ngữ + train"]
        CORP["Corpus 394,269 abstract<br/>title + abstract, NFKC"]
        TR["Train chính thức<br/>dev = 15% claim_id, seed 27"]
    end

    subgraph S04["04 · Dịch"]
        MT["NLLB-200-distilled-600M<br/>apc_Arab / deu_Latn → eng_Latn, beam 3"]
    end

    subgraph IDX["05–06 · Chỉ mục corpus"]
        BIDX["BM25 SQLite FTS5<br/>porter unicode61"]
        DIDX["multilingual-e5-base<br/>320 token → FAISS IP"]
    end

    subgraph S07["05–07 · Truy hồi + fusion"]
        B1["BM25 đầy đủ<br/>title ×2, top 600"]
        B2["BM25 từ hiếm<br/>≤8 từ, title ×3, top 600"]
        D1["Dense claim gốc<br/>top 600"]
        D2["Dense claim dịch<br/>top 600"]
        F["RRF k=40, sparse weight 0.40 (chọn trên dev)<br/>quota top-35 mỗi nhánh → 280 ứng viên"]
    end

    subgraph S09["08–09 · Rerank"]
        FT["Fine-tune bge-reranker-v2-m3<br/>2 layer cuối, 2 epoch"]
        R1["BGE view gốc"]
        R2["BGE view tiếng Anh"]
        R3["MiniLM-L12 view tiếng Anh"]
        E["RRF ensemble k=20<br/>rank weights chọn trên dev"]
        Q["Qwen3-Reranker-4B<br/>top 60, RRF weight 0.35"]
        P["Top 30 (NLI_POOL)"]
    end

    subgraph S10["10 · NLI (Task 2)"]
        NFT["Fine-tune DeBERTa-v3-base NLI<br/>2 layer cuối"]
        NLI["NLI: abstract đầy đủ + cửa sổ bằng chứng<br/>window weight / neutral bias chọn trên dev"]
        RR["Rerank nhẹ theo P(non-neutral)<br/>weight ∈ {0, .06, .12, .20}"]
    end

    OUT["11 · Top 10 + nhãn → ZIP<br/>predictions_ar.csv, predictions_de.csv"]

    C --> MT
    CORP --> BIDX & DIDX
    MT -->|claim tiếng Anh| B1 & B2 & D2
    C -->|claim gốc| D1
    BIDX --> B1 & B2
    DIDX --> D1 & D2
    B1 & B2 & D1 & D2 --> F

    TR -.-> FT
    F --> R1 & R2 & R3
    FT -.-> R1 & R2
    R1 & R2 & R3 & F --> E
    E -.->|chỉ qwen4| Q
    E --> P
    Q -.-> P

    TR -.-> NFT
    P --> NLI
    NFT -.-> NLI
    NLI --> RR --> OUT
```

**Chú thích:** nét liền là luồng dữ liệu suy luận; nét đứt là huấn luyện hoặc nhánh tùy chọn. Mọi tham số "chọn trên dev" dùng chung một dev 15%.

### Model và revision

| Vai trò | Model | Revision |
|---|---|---|
| Dịch | `facebook/nllb-200-distilled-600M` | `f8d333a` |
| Dense | `intfloat/multilingual-e5-base` | `ea6fe3b` |
| Reranker chính | `BAAI/bge-reranker-v2-m3` | `953dc6f` |
| Reranker tiếng Anh | `cross-encoder/ms-marco-MiniLM-L12-v2` | `d1ad1e3` |
| Reranker tùy chọn | `Qwen/Qwen3-Reranker-4B` | `f16fc5d` |
| NLI | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | `6f5cf0a` |

## 2. Kiến trúc v3 (đề xuất, chưa cài đặt)

Trạng thái: **đề xuất**. Chưa chạy, chưa có số đo. Chi tiết ở [`v3_structural_proposal.md`](v3_structural_proposal.md).

```mermaid
flowchart TD
    subgraph Q["S1 · Lớp truy vấn nhiều view (GPU, một lần)"]
        C["Claim AR/DE gốc"] --> T1["NLLB-600M"]
        C --> T2["NLLB-1.3B / 3.3B"]
        C --> T3["LLM dịch + viết lại truy vấn<br/>từ khóa khoa học, HyDE"]
    end

    subgraph R["S2 · Pool ứng viên cố định (một lần)"]
        BR["BM25 × mỗi view<br/>Dense gốc + dense × mỗi view"]
        POOL["Union ~300–500 / claim<br/>candidates.parquet<br/>mọi claim train + test"]
        BR --> POOL
    end

    subgraph S["S3 · Score store (mỗi scorer một cột)"]
        F1["Feature truy hồi<br/>rank/score từng nhánh, đồng thuận, metadata"]
        F2["Cross-encoder<br/>BGE zero-shot / fine-tune OOF, MiniLM"]
        F3["LLM reranker<br/>Qwen3-4B zero-shot / LoRA OOF"]
        F4["NLI<br/>P(Supports), P(Refutes), P(NEI)"]
    end

    subgraph L["S4 · Fusion học được (CPU, local)"]
        LTR["LightGBM LambdaRank<br/>5-fold GroupKFold theo claim_id"]
        TOP["Top 10 / claim (Task 1)"]
        LTR --> TOP
    end

    subgraph V["S5 · Verification (Task 2)"]
        CLS["Phân loại 3 lớp trên top 10<br/>multilingual cross-encoder hoặc LLM"]
        OUT["ZIP: predictions_ar.csv, predictions_de.csv"]
        CLS --> OUT
    end

    T1 & T2 & T3 --> BR
    POOL --> F1 & F2 & F3 & F4
    F1 & F2 & F3 & F4 --> LTR
    TOP --> CLS
```

## 3. Khác biệt chính giữa hai sơ đồ

| Khía cạnh | v2.1.0 (đang chạy) | v3 (đề xuất) |
|---|---|---|
| Bản dịch | Một bản NLLB-600M nuôi 5 thành phần | Nhiều view: NLLB lớn hơn, LLM viết lại truy vấn |
| Kết hợp điểm | RRF lồng nhau, trọng số chọn trên lưới nhỏ | LightGBM LambdaRank trên score store |
| Ablation | Chạy lại toàn bộ notebook trên GPU | Bỏ/giữ cột rồi huấn luyện lại LTR trên CPU |
| Validation | Một dev 15% | 5-fold GroupKFold theo `claim_id`, paired bootstrap |
| Qwen-4B | Zero-shot, top 60, trọng số cố định 0.35 | Feature trong LTR, có thể LoRA OOF |
