# Kiến trúc reranking 2025–2026 và tối ưu suy luận trên 2×T4 cho ClimateCheck 2027

- **Ngày:** 2026-12-16.
- **Phạm vi:** stage `07_scorers` / `08_finetune_oof` của pipeline v3 (`notebooks/archive/v3_src/`). Gồm bốn câu hỏi: reranker nào mạnh nhất mà chạy được trên 2×T4; cắt thời gian chấm điểm bằng cách nào; công thức fine-tune; ensemble qua LTR.
- **Đọc trước:** [`../2026-12-11/README.md`](../2026-12-11/README.md) và [`../2026-12-11/03_reranking_and_verification.md`](../2026-12-11/03_reranking_and_verification.md). File này **không nhắc lại** những gì đã có ở đó (công thức của đội thắng 2025/2026, B-pref, NV-Retriever, RocketQA, Rank-DistiLLM, RRF và convex combination, verifier). Chỉ ghi điều mới, hoặc chỗ cần sửa kết luận cũ.
- **Trạng thái:** mọi mục ở đây là **đề xuất**. Chưa mục nào được cài đặt hay đo.
- **Ký hiệu nguồn:**
  - **[Đ]**: đã đọc trực tiếp nguồn gốc (paper HTML/abstract, model card, tài liệu chính thức) trong đợt này.
  - **[G]**: gián tiếp, tức lấy từ tóm tắt kết quả tìm kiếm hoặc nguồn thứ ba; chưa đọc bảng gốc.
  - **[R]**: đo hoặc đọc trong repo (manifest, log, mã).
  - **[U]**: ước lượng của người viết, chưa đo. Phải đo lại trên Kaggle.

---

## 1. Tóm tắt các phát hiện chính

1. **`07_scorers` tốn chủ yếu ở hai chỗ: Qwen3-Reranker-4B và `bge0` chấm trên toàn pool.** Số cặp lấy từ manifest phiên 3 [R]:
   - `bge0_orig` và `bge0_en`: mỗi cột 535,360 cặp (1,912 truy vấn × 280);
   - `minilm_en`: 535,360 cặp;
   - `qwen4_orig`: 114,720 cặp;
   - `nli0`: 60,622 cặp × 2 lượt.

   Chỉ NLI có thông lượng đo được trong log: khoảng 34 cặp/s trên 2 T4, chạy fp32 [R]. Theo ước lượng FLOPs, Qwen chiếm khoảng 55–60% thời gian stage, `bge0` khoảng 35%, NLI khoảng 6% [U]. Trong khi đó **`bge0_orig` gần như không có trọng lượng trong LTR** (feature importance thấp) [R]. Repo hiện chưa ghi thời gian riêng của từng scorer, nên việc đầu tiên là đo.
2. **Chi phí 8 giờ chỉ phát sinh khi pool đổi.** Score store đặt fingerprint theo shard 32 claim. Chỉ cần một claim trong shard đổi danh sách ứng viên (đổi view dịch, đổi retrieval, đổi `POOL_K`) là cả shard phải chấm lại. Kể cả `bge0_orig` và `qwen4_orig`, vốn chỉ phụ thuộc claim gốc, cũng bị chấm lại [R]. Chuyển sang **cache theo từng cặp (claim, abstract)** là đòn bẩy rẻ nhất để cắt chi phí cho các phiên sau.
3. **Model mới mạnh nhất vừa T4 là Querit-Reranker-4B** (06–09/2026, khởi tạo từ Qwen3-Embedding-4B, pointwise) [Đ]:
   - MIRACL AR 79.34 / DE 62.18, so với Qwen3-Reranker-4B 74.99 / 59.94;
   - SciFact 81.22 so với 78.60;
   - nhưng **kém Qwen3-4B trên Climate-FEVER (39.04 so với 44.82) và SCIDOCS (23.64 so với 25.46)**.

   Model card chỉ liệt kê 8 ngôn ngữ, không có tiếng Ả Rập. Giấy phép trên card là Apache-2.0, còn paper ghi "for research purposes". Model này không thay được Qwen3-4B; nếu dùng thì nên là một feature đa dạng thêm.
4. **jina-reranker-v3.5** (0.6B, listwise, 2026): BEIR 63.20 so với 62.28 của Qwen3-Reranker-4B, nhưng MIRACL 74.11 so với 76.56 [Đ, model card]. Giấy phép CC BY-NC 4.0. Model rẻ, đáng cân nhắc làm feature đa dạng, nhưng không có số Climate-FEVER và không có số riêng cho AR/DE.
5. **Reranker có reasoning (Rank1, ReasonRank, ERank, Rank-K) không hợp với bài toán này.**
   - Lu et al. 2025: với Qwen3-4B/8B, pointwise "direct" thắng pointwise có CoT khoảng 4–5 điểm trên BEIR và 6–9 điểm trên BRIGHT [Đ].
   - Jedidi et al. 2025: StandardRR thắng ReasonRR ở mọi cỡ 1.5B–7B [Đ].
   - ReasonRank-7B chỉ ngang RankZephyr trên BEIR (54.35 so với 54.14) [Đ].
   - Các model này còn phải sinh hàng trăm token cho mỗi cặp hoặc mỗi cửa sổ, nên trên T4 không khả thi.
6. **Ở cỡ ≤ 8B, pointwise (logit yes/no hoặc head phân loại) là lựa chọn hợp lý nhất cho mình.** Direct-Point-4B đạt BEIR cao nhất trong nghiên cứu của Lu et al. [Đ]. Pointwise song song hóa được và cache theo cặp được. Listwise cửa sổ trượt (RankZephyr, ReasonRank) chỉ thắng trên BRIGHT, là tác vụ suy luận, không giống ClimateCheck.
7. **vLLM chính thức hỗ trợ T4.** Yêu cầu tối thiểu "compute capability 7.5 or higher (e.g., T4…)" [Đ]. Backend attention `TRITON_ATTN` / `FLEX_ATTENTION` chạy được trên mọi compute capability, còn `FLASH_ATTN` cần ≥ 8.0 [Đ]. Qwen3-Reranker được hỗ trợ qua `hf_overrides` với `Qwen3ForSequenceClassification`, cùng bge-reranker-v2-m3, mxbai-v2, gte-multilingual và jina-reranker-v3 [Đ].
   - Bằng chứng tốc độ: vLLM nhanh hơn HF 3.2–3.9 lần, nhưng đo trên H200 [Đ, Tevatron].
   - **Chưa có số đo nào trên T4.**
   - Rủi ro cài đặt trên Kaggle: các bản vLLM mới build cho CUDA 13, trong khi Kaggle được mô tả là CUDA 12.8 [Đ/G].
8. **Lượng tử hóa không giúp tăng tốc trong trường hợp này.** Rerank chỉ có prefill, tức bị giới hạn bởi compute chứ không bởi băng thông bộ nhớ. Lượng tử hóa chỉ trọng số (AWQ/GPTQ int4) chủ yếu tăng tốc decode. Trên Turing không có kernel Marlin [G]. Không tìm được benchmark chất lượng nào cho Qwen3-Reranker sau khi lượng tử hóa [G]. Kết luận cũ "không lượng tử hóa" vẫn đúng, giờ có thêm lý do về tốc độ.
9. **Prefix KV reuse (claim dùng chung cho nhiều tài liệu)** cắt được khoảng 20–25% FLOPs của Qwen [U]. Lý do: phần chung gồm system prompt, instruction và claim, khoảng 110–150 token trên tổng khoảng 500 token mỗi cặp. Làm được ngay trong HF bằng `past_key_values`, không cần vLLM.
10. **LoRA ngang full FT ở reranker LLM, nhưng 4B trên T4 quá đắt cho 5-fold OOF.**
    - Tevatron (Qwen3-8B, BEIR-15): LoRA r16 đạt 0.590–0.614, full FT đạt 0.596–0.624, tức chênh khoảng 0.6–1.0 điểm [Đ].
    - Ở cùng thiết lập đó, distill KL từ Qwen3-Reranker-8B **kém** contrastive listwise với group 8 (0.587 so với 0.600) [Đ].
    - Ước lượng LoRA 4B trên T4 mất khoảng 3–5 giờ mỗi fold mỗi GPU [U], nên không vừa ngân sách. 0.6B thì vừa.
11. **Ensemble và LTR: bằng chứng mạnh nhất là OOF của chính mình** [R]. Thêm Qwen tăng +0.013 (AR) / +0.007 (DE). Thêm meta + NLI tăng +0.017 / +0.018. `bgeft` chỉ thêm +0.004 / +0.003, khoảng tin cậy chứa 0. Bằng chứng bên ngoài về ensemble reranker không đồng nhất [G]. Feature `minilm_en__rk` áp đảo mọi model. Điều này phù hợp với giả thuyết pool gold được dựng từ BM25 → MiniLM (đợt 2026-12-11). Hệ quả: **feature "khớp với cách dựng pool" có thể quan trọng hơn feature "mạnh trên BEIR"**.

---

## 2. Hiện trạng chi phí trong repo

### 2.1 Cấu hình hiện tại [R]

| Scorer | Model | Cặp/lượt | `max_len` | Batch | dtype | Ghi chú |
|---|---|---:|---:|---:|---|---|
| `bge0_orig`, `bge0_en` | bge-reranker-v2-m3 (568M, XLM-R large) | 535,360 mỗi cột | 512 (`RANK_LENGTH`) | 8 (`RANK_BATCH`) | fp16 | Toàn pool 280; dựng `CASCADE` (`V2_RRF`) |
| `minilm_en` | ms-marco-MiniLM-L12-v2 (33M) | 535,360 | 512 | 32 | fp16 | Feature quan trọng nhất trong LTR |
| `qwen4_orig` | Qwen3-Reranker-4B | 114,720 (top-60 của cascade) | 768 (`QWEN_LENGTH`) | **2** (`QWEN_BATCH`) | fp16 | left padding; logit yes − no trên hidden cuối |
| `nli0` | DeBERTa-v3-base-mnli-fever-anli | 60,622 × 2 lượt (full + window) | 512 | 8 | **fp32** (`role == "nli"`) | Top-30 + cặp có nhãn |
| `bgeft_*` | bge-v2-m3 fine-tune 4 layer, 5 fold | 66,400 × 5 fold × 2 view | 512 | 8 | fp16 | Top-100 của cascade |

- `run_scorer` sắp cặp theo độ dài tài liệu rồi mới cắt batch (`order = sorted(..., key=len(documents))`). Dynamic padding đã có (`padding=True`).
- Hai GPU chạy data-parallel theo shard, mỗi GPU một bản model, dùng `ThreadPoolExecutor` (`parallel_inference`).
- `load_model` không đặt `attn_implementation`, nên Transformers chọn mặc định (thường là SDPA với Qwen3/XLM-R; DeBERTa-v2/v3 dùng eager). Chưa kiểm tra trên Kaggle xem thực tế chọn backend nào.
- Fingerprint của score store tính theo shard 32 claim, gồm cả danh sách doc id của mọi claim trong shard (`plan_scorer`).
- Bộ nhớ GPU đỉnh phiên 1: 8.0 GB mỗi T4 (manifest). Còn khoảng 7 GB trống, đủ để tăng batch.

### 2.2 Thông lượng đo được và ước lượng phân bổ thời gian

**Đo trong log phiên 3** (`outputs/results (1)/v3_logs/pipeline.log`) [R]: `nliFT_f1` chấm 20,546 cặp trong 10:05 trên 2 T4, nghĩa là **khoảng 34 cặp/s tổng**, hay 17 cặp/s mỗi GPU (mỗi cặp 2 lượt forward, DeBERTa-v3-base fp32, len ≤ 512). Suy ra `nli0` (60,622 cặp) mất khoảng 1,800 s.

**Không đo được riêng** `bge0`, `minilm` và `qwen4`. Log phiên chấm đầy đủ đã bị ghi đè, còn manifest chỉ có `stage_seconds`. Phân bổ ước lượng bằng FLOPs [U]:

| Thành phần | FLOPs/token ≈ 2 × tham số phi-embedding | Token/cặp | Tương đối mỗi cặp | Số cặp | Phần trong 28–31k s |
|---|---|---|---|---|---|
| Qwen3-4B | 2 × 3.6B ≈ 7.2 GFLOP | ~500 (prefix ~130 + abstract) | ~14× bge | 114,720 | **~55–60% (~4–5 giờ)** |
| bge-v2-m3 × 2 view | 2 × 0.3B ≈ 0.6 GFLOP | ~420 (cắt 512) | 1× | 1,070,720 | **~35% (~2.5–3 giờ)** |
| MiniLM-L12 | ~0.04 GFLOP | ~420 | ~0.07× | 535,360 | < 3% |
| NLI fp32 | đo được | — | — | 60,622 × 2 | ~6% (~0.5 giờ) |

Theo phân bổ này, thông lượng ngầm định vào khoảng **Qwen 3–4 cặp/s mỗi T4** và **bge0 khoảng 50 cặp/s mỗi T4**. Tham chiếu phần cứng: T4 đạt 65 TFLOPS fp16 tensor, 8.1 TFLOPS fp32, băng thông 320 GB/s, TDP 70 W [Đ, NVIDIA]. Hiệu suất thực tế ở mức 20–35% đỉnh là bình thường với HF eager hoặc SDPA.

Thống kê độ dài từ EDA (`outputs/eda/20261210T113848Z/summary.json`, tokenizer mE5) [R]:
- abstract: p50 376, p90 562, p99 1,025 token;
- 21.8% cặp AR và 21.4% cặp DE dài hơn 512 token;
- 47% abstract dài hơn 384 token.

---

## 3. Toàn cảnh reranker 2025–2026

### 3.1 Các model mới (chưa có trong đợt 2026-12-11)

| Model | Thời gian | Cỡ / kiến trúc | Giấy phép | Điểm chính | Vừa T4? |
|---|---|---|---|---|---|
| **Querit-Reranker-4B** / A0.4B ([arXiv 2606.19037](https://arxiv.org/abs/2606.19037)) | 06–09/2026 | 4B khởi tạo từ Qwen3-Embedding-4B; cross-encoder pointwise, softmax 2 lớp trên CLS, điểm = p1 − p0, train bằng pairwise hinge, gộp checkpoint bằng SLERP [Đ] | Card: Apache-2.0; paper: "for research purposes" [Đ] | Xem 3.2–3.3. MTEB-multilingual-v2 reranking 71.08 [Đ] | 4B fp16 ≈ 8 GB: vừa, chi phí ≈ Qwen3-4B [U] |
| **jina-reranker-v3.5** ([HF](https://huggingface.co/jinaai/jina-reranker-v3.5)) | 07–08/2026 | 0.6B (Qwen3-0.6B), listwise "last-but-not-late", hybrid attention (sliding window 1024 + global), context 131K [Đ] | CC BY-NC 4.0 [Đ] | BEIR 63.20 / MIRACL 74.11 / RTEB 70.95, so với Qwen3-Reranker-4B 62.28 / 76.56 / 77.68 [Đ]. Đo trên A100 + FA2: nhanh hơn v3 1.22–1.56 lần [Đ] | Có (0.6B). Chưa có hướng dẫn chạy trên vLLM |
| **jina-reranker-v3** ([arXiv 2509.25085](https://arxiv.org/abs/2509.25085)) | 09/2025 | 0.6B listwise; query đặt ở đầu và cuối, tối đa 64 tài liệu mỗi lượt forward; điểm = cos(q, d_i) [Đ] | CC BY-NC 4.0 [Đ] | Xem bảng 3.2; thứ tự tài liệu ảnh hưởng không đáng kể (61.45–62.24) [Đ] | Có; vLLM hỗ trợ `JinaForRanking` [Đ] |
| **Lychee-Reranker** (KaLM-Reranker-V1, [arXiv 2606.22807](https://arxiv.org/abs/2606.22807)) | 06–10/2026 | 0.27B / 1B / 4B activated; encoder-decoder, mã hóa trước passage (Matryoshka), cross-attention [Đ, abstract] | Không ghi trên trang abs | "Competitive" với Qwen3 và BGE trên BEIR/MIRACL; abstract không có số [Đ] | Chưa rõ; cần kiểm mã |
| **E2Rank** ([arXiv 2510.22733](https://arxiv.org/abs/2510.22733)) | 10/2025 | Embedding model được train thêm theo mục tiêu listwise; rerank bằng cosine với query đã gộp PRF [Đ, trang dự án] | Không ghi | Tác giả công bố SOTA trên BEIR rerank; 8B nhanh hơn RankQwen3 tới khoảng 5 lần. Số chỉ có ở dạng hình [Đ] | Vừa, nhưng không đa ngữ (chưa xác minh) |
| **ERank** ([arXiv 2509.00520](https://arxiv.org/abs/2509.00520)) | 09/2025 | Pointwise, SFT điểm nguyên rồi RL với reward listwise [Đ, abstract] | Không ghi | BRIGHT 38.7 (4B) / 40.2 (32B) [Đ] | Có sinh token reasoning, nên chậm trên T4 [U] |
| **ReasonRank** ([arXiv 2508.07050](https://arxiv.org/abs/2508.07050), ACL 2026) | 08/2025 | 7B/32B (Qwen2.5), listwise cửa sổ 20, bước 10, có reasoning [Đ] | — | BRIGHT 35.74 (7B); **BEIR-7: 54.35, so với RankZephyr 54.14** [Đ] | 7B fp16 không vừa 1 T4; sinh dài |
| **Rank1** ([arXiv 2502.18418](https://arxiv.org/abs/2502.18418)) | 02/2025 | Pointwise 7B–32B, reasoning trace từ R1 [G] | — | BEIR-7: 50.84 (7B) trong bảng của ReasonRank [Đ] | Không (sinh dài) |
| **bge-reranker-v2.5-gemma2-lightweight** ([HF](https://huggingface.co/BAAI/bge-reranker-v2.5-gemma2-lightweight)) | 2024–25 | Gemma2-9B, nén token và cắt layer [G] | Gemma | BEIR 63.67, MIRACL 77.3 theo nguồn thứ ba [G] | 9B fp16 ≈ 18 GB: không vừa 1 T4 |
| **mxbai-rerank-large-v2** ([HF](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2)) | 2025 | 1.5B (Qwen2), card ghi 100+ ngôn ngữ [Đ] | Apache-2.0 [Đ] | BEIR 57.49 (Mixedbread), Climate-FEVER 42.03 (bảng jina) [Đ] | Có; chi phí khoảng 0.4× Qwen3-4B [U] |

### 3.2 BEIR khoa học: hai bảng độc lập, nDCG@10

**Bảng A.** Querit paper, first stage là Qwen3-Embedding-0.6B, top-100 [Đ]:

| Model | BEIR avg | TREC-COVID | NFCorpus | SCIDOCS | Climate-FEVER | SciFact |
|---|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B (first stage) | 54.11 | 88.64 | 36.34 | 22.90 | 35.23 | 69.67 |
| Qwen3-Reranker-0.6B | 48.09 | 80.15 | 36.40 | 17.58 | 23.67 | 72.05 |
| **Qwen3-Reranker-4B** | 59.92 | 88.75 | 41.35 | 25.46 | **44.82** | 78.60 |
| Qwen3-Reranker-8B | 61.81 | 89.66 | 42.79 | **27.49** | **46.37** | 78.24 |
| bge-reranker-v2-m3 | 56.42 | 84.74 | 34.51 | 18.20 | 37.42 | 73.86 |
| jina-reranker-v3 | 61.71 | 87.06 | 38.70 | 23.14 | 38.95 | 77.00 |
| Querit-Reranker-A0.4B | 59.28 | 88.72 | 41.41 | 22.84 | 37.29 | 78.87 |
| Querit-Reranker-4B | **62.29** | **89.82** | **43.35** | 23.64 | 39.04 | **81.22** |

**Bảng B.** jina-reranker-v3 paper (arXiv v4), first stage là jina-embeddings-v3, top-100 [Đ]:

| Model | TREC-COVID | NFCorpus | SCIDOCS | Climate-FEVER | SciFact |
|---|---|---|---|---|---|
| jina-reranker-v3 | 84.75 | 37.66 | 23.23 | 41.63 | 76.51 |
| **Qwen3-Reranker-4B** | **87.08** | **41.56** | **26.01** | **47.59** | 78.41 |
| Qwen3-Reranker-0.6B | 87.08 | 38.37 | 20.98 | 44.11 | 74.89 |
| bge-reranker-v2-m3 | 82.19 | 34.33 | 17.79 | 38.69 | 72.64 |
| mxbai-rerank-large-v2 | 81.51 | 37.76 | 18.58 | 42.03 | **78.86** |

Nhận xét:
- **Qwen3-Reranker-4B dẫn ở Climate-FEVER và SCIDOCS trong cả hai bảng.** Đây là hai tập gần ClimateCheck nhất: claim khí hậu, và abstract khoa học. Chỉ 8B vượt được 4B.
- **Qwen3-Reranker-0.6B rất không ổn định giữa hai bảng:** Climate-FEVER 23.67 ở bảng A, 44.11 ở bảng B. Điều này khớp với việc 0.6B gây hại trong pipeline của mình (đợt 2026-12-11). Model nhỏ nhạy với first stage và prompt.
- Querit-4B mạnh ở SciFact và TREC-COVID (claim/truy vấn y sinh) nhưng yếu ở Climate-FEVER. Lợi ích cho ClimateCheck không chắc; phải đo bằng OOF.
- **8B so với 4B** (bảng A): Climate-FEVER +1.55, SCIDOCS +2.03. Mức này lớn hơn chênh lệch MMTEB-R trên card Qwen (+0.20) mà đợt trước dùng để bác 8B. Xem điều chỉnh ở mục 7.

### 3.3 Đa ngữ và xuyên ngữ (AR, DE)

| Model | MIRACL AR (A) | MIRACL DE (A) | MIRACL AR (B) | MIRACL DE (B) | MKQA R@10 (B) |
|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B | 65.80 | 50.95 | 67.44 | 70.04 | 65.34 |
| **Qwen3-Reranker-4B** | 74.99 | 59.94 | 78.32 | **81.39** | **69.25** |
| Qwen3-Reranker-8B | 77.33 | 60.39 | — | — | — |
| bge-reranker-v2-m3 | 75.51 | 57.55 | **80.51** | 80.85 | 67.88 |
| jina-reranker-v3 | 75.23 | 56.64 | 78.85 | 74.07 | 67.92 |
| mxbai-rerank-large-v2 | — | — | 71.38 | 74.42 | 67.06 |
| Querit-Reranker-4B | **79.34** | **62.18** | — | — | — |

(A) = bảng Querit, (B) = bảng jina-v3 [Đ cả hai]. Hai bảng dùng first stage và phiên bản MIRACL khác nhau, nên chỉ so sánh được trong cùng một cột.

- MIRACL là truy hồi **cùng ngôn ngữ** (query AR → tài liệu AR). Bài toán của mình là AR/DE → EN. MKQA (query 25 ngôn ngữ → tài liệu EN) gần với mình hơn, và ở đó Qwen3-4B dẫn (69.25), nhưng các model chỉ cách nhau khoảng 2 điểm.
- Zuo et al. 2025: lợi ích của việc dịch giảm dần khi reranker mạnh lên. Pairwise LLM đạt mức cạnh tranh với listwise [G cho câu về pairwise; phần số liệu dịch đã ghi ở đợt trước].
- Với tiếng Ả Rập Levantine (phương ngữ), không có benchmark reranker nào trực tiếp. MIRACL AR là tiếng Ả Rập chuẩn (MSA).

### 3.4 Pointwise, listwise, setwise hay reasoning: cái nào tốt nhất ở cỡ ≤ 8B?

| Bằng chứng | Kết quả | Nguồn |
|---|---|---|
| Lu et al. 2025, "Rethinking Reasoning in Document Ranking" (Qwen3-4B/8B, MS MARCO, BM25 top-100) | Direct-Point thắng Reason-Point: BEIR +5.3 (4B) / +4.3 (8B), BRIGHT +9.0 / +6.1. Direct-List thắng Reason-List 0.3–1.9 (BEIR). BEIR cao nhất: **Direct-Point-4B 45.4**, so với Rank-R1-14B 43.8 và ReasonRank-7B 41.7. Reasoning làm calibration kém đi (ECE 0.141 so với 0.106) và tăng false positive | [Đ] [arXiv 2510.08985](https://arxiv.org/abs/2510.08985) |
| Jedidi, Chuang, Glass, Lin 2025 | Qwen2.5-7B: DL19 StandardRR 74.6, ReasonRR 70.3; BRIGHT 31.0 so với 27.8. Kết luận "simpler pointwise rerankers… better choice" | [Đ] [arXiv 2505.16886](https://arxiv.org/abs/2505.16886) |
| ReasonRank (ACL 2026) | BRIGHT 35.74, rất mạnh, nhưng BEIR-7 54.35, gần bằng RankZephyr 54.14. Nhanh hơn Rank1 2–2.7 lần, đo trên 4×A800 với vLLM | [Đ] |
| Abdallah et al. 2025 (22 phương pháp, FutureQueryEval) | Listwise (Zephyr-7B) mạnh nhất nhưng tốn nhất. RankGPT với Llama-3.2-1B mất **hơn 53 phút**, so với 26.65 s của MiniLM-L6 cross-encoder (MRR 71.56). Pointwise "scalable" | [Đ] [arXiv 2508.16757](https://arxiv.org/abs/2508.16757) |
| jina-reranker-v3 (listwise trong một lượt forward) | Gộp nhiều tài liệu vào một lượt forward, không phải sinh token; BEIR 61.94 với 0.6B | [Đ] |

**Kết luận cho mình:**
- (a) **Pointwise không reasoning** (Qwen3-Reranker, Querit, bge, mxbai) là lựa chọn chính. Model này cache theo cặp được, chạy hai GPU song song được, và calibration tốt. Calibration tốt quan trọng vì LTR dùng trực tiếp điểm (`__z`, `__gap`).
- (b) **Listwise một lượt forward** (jina-v3/v3.5) là lựa chọn rẻ để thêm đa dạng. Lưu ý: điểm phụ thuộc vào tập tài liệu đi cùng trong cửa sổ, nên không cache theo cặp được.
- (c) **Listwise cửa sổ trượt có sinh token** (RankZephyr, ReasonRank, FIRST) và **reasoning pointwise** (Rank1, ERank) thì không đáng làm trên T4.
- Setwise không có bằng chứng mới nào trong đợt này. Kết luận cũ vẫn giữ.

---

## 4. Tối ưu suy luận trên T4

### 4.1 Nguyên tắc

- Reranking chỉ có prefill, không có decode, nên **bị giới hạn bởi compute** (FLOPs), không bởi băng thông bộ nhớ [U, suy ra từ kiến trúc].
- Vì vậy những gì giảm số token hoặc FLOPs mới có tác dụng: prefix reuse, cắt ngắn, cascade, bỏ scorer thừa. Những gì tăng mức tận dụng tensor core cũng có tác dụng: batch lớn hơn, ít padding hơn.
- Lượng tử hóa chỉ trọng số chủ yếu giảm băng thông, nên **không** tăng tốc prefill.

### 4.2 vLLM / SGLang trên T4

| Câu hỏi | Trả lời | Nguồn |
|---|---|---|
| vLLM có chạy được trên T4 không? | Có. Tài liệu cài đặt ghi "compute capability 7.5 or higher (e.g., T4, RTX20xx…)" | [Đ] [docs.vllm.ai GPU install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) |
| Dùng backend attention nào? | `FLASH_ATTN` cần ≥ 8.0, FlashInfer native cần 8.x–9.x. Còn `TRITON_ATTN`, `FLEX_ATTENTION`, `FLASHINFER_TS` ghi "Any", hỗ trợ fp16 và non-causal | [Đ] [attention backends](https://docs.vllm.ai/en/latest/design/attention_backends/) |
| Qwen3-Reranker trên vLLM | `hf_overrides={"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}`, `runner="pooling"`, gọi `LLM.score()`. Hỗ trợ cả `XLMRobertaForSequenceClassification` (bge-v2-m3), mxbai-v2, gte-multilingual, `JinaForRanking` | [Đ] [scoring docs v0.20](https://docs.vllm.ai/en/v0.20.0/models/pooling_models/scoring/) |
| Lỗi đã biết trên Turing | Kernel Triton cần 98 KB shared memory với head_dim = 512 (Gemma 4), trong khi Turing chỉ có 64 KB. Qwen3 có head_dim = 128 nên không bị (suy luận) | [G] [diễn đàn vLLM](https://discuss.vllm.ai/t/title-outofresources-shared-memory-98304-65536-on-turing-sm75-global-attention-layers-with-head-dim-512/2990) |
| Cài trên Kaggle | Bản vLLM mới "built for CUDA 13 and need an NVIDIA driver that supports CUDA 13" [Đ]. Kaggle được mô tả là CUDA 12.8 [G, [kaggle-vllm](https://pypi.org/project/kaggle-vllm/)]. Có thể phải ghim một bản vLLM build cho cu12x, và cài vLLM thường kéo theo thay torch | [Đ]/[G] |
| Tốc độ so với HF | Tevatron (H200, 8 worker): Qwen3-8B 579 cặp/s với HF, 1,834 với vLLM (3.17 lần); MoE 30B-A3B 668 so với 2,622 (3.93 lần) | [Đ] [arXiv 2608.00916](https://arxiv.org/abs/2608.00916) |
| | Hướng dẫn CSDN (RTX 4090): Qwen3-Reranker-4B fp16 khoảng 12 cặp/s với HF, khoảng 40 cặp/s với vLLM | [G] chưa kiểm |
| Prefix caching cho pooling/score | Tài liệu chỉ nhắc `cache_salt`. **Không xác nhận được** APC có hoạt động với pooling model hay không | [Đ] (không có thông tin) |
| SGLang | Rerank cross-encoder chỉ hỗ trợ backend `triton` và `torch_native`. Theo nguồn thứ ba, SGLang yêu cầu sm75 trở lên | [G] |

**Đánh giá [U]:**
- Phần lớn mức 3–4 lần của Tevatron đến từ việc loại padding (packing varlen), continuous batching và kernel tốt trên H200.
- Code của mình đã sắp theo độ dài nên padding thừa đã thấp. Trên T4 không có FlashAttention, nên `TRITON_ATTN` có thể không nhanh hơn SDPA mem-efficient bao nhiêu.
- Kỳ vọng hợp lý là **1.3–2 lần cho Qwen**, kèm rủi ro cài đặt tốn 0.5–1 phiên. Nên làm các tối ưu thuần HF (4.3–4.6) trước. Chỉ thử vLLM trong một notebook benchmark riêng, khoảng 30 phút, đo cặp/s trên 2,000 cặp thật.

### 4.3 SDPA và eager

- PyTorch SDPA có ba kernel: flash (cần SM80), mem-efficient, và math [G, [PyTorch blog](https://pytorch.org/blog/accelerating-large-language-models/)]. Trên T4, SDPA sẽ dùng mem-efficient hoặc math. Mem-efficient chạy được trên sm75 là hiểu biết của người viết, **chưa kiểm**.
- Việc cần làm: thêm một dòng log `model.config._attn_implementation`. Thử ép bằng `torch.nn.attention.sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)` trên 1 batch; nếu báo `RuntimeError` thì kernel đó không chạy được.
- Với len ≤ 768, attention chỉ là phần nhỏ của FLOPs ở model 4B (MLP và các phép chiếu chiếm phần lớn). Đổi qua lại giữa SDPA và eager chỉ ảnh hưởng chủ yếu bộ nhớ, ít ảnh hưởng tốc độ [U]. Không nên kỳ vọng nhiều ở đây.

### 4.4 Batch, sắp theo độ dài, batch theo ngân sách token

- Đã có sắp theo độ dài trong mỗi shard và dynamic padding [R].
- **`QWEN_BATCH = 2` quá nhỏ** để tận dụng tensor core, trong khi bộ nhớ đỉnh chỉ 8 GB trên 15 GB.
  - Đề xuất batch theo ngân sách token, khoảng 6–8k token mỗi batch: với tài liệu ngắn thì batch 12–16, tài liệu dài thì 6–8.
  - Activation trong suy luận (`use_cache=False`, chỉ lấy hidden cuối) khoảng batch × len × 2560 × 2 byte mỗi layer, rất nhỏ so với 8 GB trọng số.
  - Kỳ vọng nhanh hơn 1.1–1.4 lần [U].
- `RANK_BATCH = 8` cho bge cũng nhỏ. Batch 32–64 với cùng cơ chế ngân sách token. Kỳ vọng 1.1–1.3 lần [U].
- Tokenize: `qwen_batch` gọi `tokenizer.encode` hai lần mỗi cặp bằng Python. Ở mức khoảng 4 cặp/s thì không đáng kể. Với bge0 (khoảng 50 cặp/s mỗi GPU, hai thread chung một GIL), tokenizer fast chạy theo batch vẫn ổn, nhưng nên đo.

### 4.5 Cắt ngắn abstract

- Theo EDA, khoảng 21% cặp dài hơn 512 token [R].
- `QWEN_LENGTH` 768 → 512: chỉ khoảng 20–25% cặp bị cắt, nên tiết kiệm khoảng 10–15% thời gian Qwen [U]. Rủi ro: mất câu kết luận ở cuối abstract (thường là phần mang evidence).
- Không có bằng chứng ngoài nào về mức ảnh hưởng chất lượng trên ClimateCheck. Kiểm chứng bằng cách chấm lại khoảng 200 claim train ở len 512, rồi đo tương quan hạng với điểm 768 và ΔOOF (chỉ trên tập con).
- **Không ưu tiên.** Mức tiết kiệm nhỏ hơn 4.4 và 4.6.

### 4.6 Prefix KV reuse cho Qwen3-Reranker (claim dùng chung)

- Template hiện tại là `pre(system) + "<Instruct>: … <Query>: {claim}\n<Document>: " + {abstract} + post`.
- Phần chung của mọi cặp thuộc cùng một claim là `pre + header`, khoảng 110–150 token. Phần riêng là abstract + post, khoảng 350–400 token.
- Cách làm trong HF [U]:
  1. Với mỗi claim, chạy `model.model(prefix_ids, use_cache=True)` một lần.
  2. Nhân `past_key_values` theo chiều batch (`DynamicCache.batch_repeat_interleave`).
  3. Đưa phần abstract + post vào với `position_ids` bắt đầu từ `len(prefix)`. Dùng **right padding** (không dùng left padding nữa). `attention_mask` dài bằng prefix + phần riêng.
  4. Lấy hidden ở vị trí token thật cuối cùng của từng dòng.
- Mức tiết kiệm: khoảng 25% FLOPs của các linear layer. Attention của phần riêng vẫn phải nhìn sang prefix, nên **nhanh hơn khoảng 1.2–1.3 lần** [U].
- Phải tổ chức batch theo claim. Hiện tại mỗi shard sắp theo độ dài trên mọi claim, nên phải đổi thành sắp theo độ dài trong từng claim. 60 cặp mỗi claim là đủ để lập batch.
- **Kiểm chứng bắt buộc:** trên 500 cặp, điểm có và không có prefix cache phải gần như trùng (|Δ| < 1e-2 ở fp16), thứ hạng trong từng claim giữ nguyên.

### 4.7 Lượng tử hóa

| Lựa chọn | Hỗ trợ trên T4 | Chất lượng cho reranker | Tốc độ prefill |
|---|---|---|---|
| AWQ int4 / GPTQ int4 (vLLM) | Có. Bảng hỗ trợ của vLLM v0.7–v0.10 đánh dấu AWQ, GPTQ, bitsandbytes chạy được trên Turing; **Marlin thì không** [G] | Không có benchmark nào cho Qwen3-Reranker. Các checkpoint cộng đồng (`drawais/Qwen3-Reranker-4B-AWQ-INT4`, `boboliu/Qwen3-Reranker-4B-W4A16-G128`) không công bố số [G] | Phải dequant khi prefill nên **không nhanh hơn fp16, có thể chậm hơn** [U] |
| bnb int8 | Có | Qwen3 8-bit "near lossless" trên benchmark sinh văn bản [G, arXiv 2505.02214] | Chậm hơn fp16 khoảng 2.5 lần trên T4 (blog, đã ghi ở đợt trước) |
| W8A8 int8 (SmoothQuant, tensor core int8 130 TOPS) | Chưa kiểm vLLM có hỗ trợ trên sm75 không | Chưa có số | Về lý thuyết tới 2 lần, nhưng chưa có bằng chứng; rủi ro tiếng Ả Rập |

Kết luận: dùng lượng tử hóa **chỉ** để nhét 8B vào 1 T4. Không dùng để tăng tốc 4B.

### 4.8 Cascade

- Hiện tại: `CASCADE` = RRF của (`bge0_orig`, `bge0_en`, `minilm_en`, `pool`), dùng để chọn top-60 cho Qwen, top-30 cho NLI và top-100 cho `bgeft` [R]. Recall của cascade (train, view nllb13):
  - AR @10/30/60 = 0.370 / 0.532 / 0.614;
  - DE = 0.383 / 0.558 / 0.663;
  - pool@280 = 0.649 / 0.710.
- **Có hai nhánh có thể cắt:**
  1. Dựng cascade **không cần `bge0`**, chỉ từ MiniLM + pool (MiniLM là feature mạnh nhất và rẻ hơn khoảng 15 lần). Sau đó chỉ chấm `bge0_en` trên top-150, bỏ `bge0_orig`. Tiết kiệm khoảng 70% chi phí bge0, tức khoảng 1.5–2 giờ [U].
  2. Giảm độ sâu của Qwen xuống 40–45 nếu OOF cho thấy phần 45–60 gần như không đóng góp. Tiết kiệm 25–33% thời gian Qwen [U].
- **Đo trước bằng cache, không tốn GPU:**
  - (a) Thêm thí nghiệm LTR có `drop` các cột `bge0_orig*` (cơ chế `spec["drop"]` đã có trong `columns_for`).
  - (b) Giả lập cascade mới: tính recall@60 của RRF(minilm, pool) từ các cột đã có.
  - (c) Giả lập Qwen sâu 30/45: đặt NaN cho feature Qwen ở các cặp có hạng cascade > K. Việc này cần sửa nhỏ trong `09_features.py`.
- **Lưu ý:** đổi cascade làm đổi tập cặp của Qwen, NLI và `bgeft`. Với fingerprint theo shard như hiện tại, mọi shard sẽ phải chấm lại. Cần làm cache theo cặp (4.9) **trước**.

### 4.9 Cache theo từng cặp

- Thay vì digest theo shard, lưu điểm theo khóa `(scorer, signature_model, view_text_sig, claim_id, lang, doc_id)`. Có thể dùng một file parquet hoặc npz cho mỗi scorer và view, thêm dần theo thời gian.
- Khi pool hoặc cascade đổi, chỉ chấm các cặp mới.
- `bge0_orig` và `qwen4_orig` chỉ phụ thuộc claim gốc, nên **dùng lại được hoàn toàn khi đổi bản dịch**. `bge0_en` và `minilm_en` thì phụ thuộc bản dịch.
- Trong lần chuyển từ nllb600 sang nllb13 vừa rồi, phần chồng lấn của pool chưa được đo (cache nllb600 không còn trong `outputs/`). Nếu chồng lấn khoảng 70–80% thì một lần đổi view chỉ tốn khoảng 20–30% chi phí hiện tại [U].
- Cần migration: các shard cũ đã lưu `doc_id` theo thứ tự `flat`, nên chuyển sang dạng theo cặp được mà không phải chấm lại.

### 4.10 Hai GPU

- Data-parallel theo shard đã có. Với 4B thì đây là cách đúng.
- Chỉ khi chạy 8B fp16 (khoảng 16 GB, không vừa một T4) mới cần chia model qua 2 GPU. Khi đó chỉ một GPU hoạt động tại mỗi thời điểm (HF `device_map="auto"`), nên 8B mất khoảng 4 lần thời gian của 4B data-parallel. Pipeline có micro-batch trong vLLM sẽ đưa về khoảng 2 lần [U].
- Kiểm tra cân bằng tải: shard được chia vòng tròn, mỗi shard 32 claim. Nếu số shard lẻ thì một GPU rảnh ở cuối, tốn tối đa khoảng 1/60 thời gian. Không đáng kể.

### 4.11 Bảng tổng hợp lựa chọn tăng tốc

| Lựa chọn | Áp dụng cho | Tăng tốc kỳ vọng | Tiết kiệm trên khoảng 8 giờ | Rủi ro chất lượng | Độ khó |
|---|---|---|---|---|---|
| Cache theo cặp | mọi scorer khi pool đổi | 0 lần chấm với cặp cũ | 50–80% mỗi lần đổi view/pool [U] | Không | Vừa |
| Bỏ `bge0_orig`, `bge0_en` chỉ trên top-150 | bge0 | khoảng 3 lần cho bge0 | 1.5–2 giờ [U] | Thấp, kiểm bằng OOF trước | Thấp |
| Batch theo ngân sách token (Qwen 2 → khoảng 12, bge 8 → khoảng 48) | Qwen, bge | 1.1–1.4 lần | 0.7–1.5 giờ [U] | Không | Thấp |
| Prefix KV reuse | Qwen | 1.2–1.3 lần | 0.7–1.2 giờ [U] | Không, nếu khớp số | Vừa |
| NLI fp16 (autocast) | NLI | 2–3 lần | khoảng 0.3 giờ [U] | Tràn fp16 ở DeBERTa-v3 (đã có kiểm tra `isfinite`) | Thấp |
| Qwen sâu 60 → 45 | Qwen | 1.33 lần | khoảng 1 giờ [U] | Có thể mất recall; kiểm bằng OOF | Thấp |
| `QWEN_LENGTH` 768 → 512 | Qwen | khoảng 1.1–1.15 lần | khoảng 0.5 giờ [U] | Có thể mất evidence ở cuối | Thấp |
| vLLM (`TRITON_ATTN`) | Qwen, bge | 1.3–2 lần [U] (3–4 lần trên H200 [Đ]) | 1–2.5 giờ [U] | Số lệch nhẹ so với HF | Cao (cài đặt) |
| AWQ/GPTQ int4 | Qwen | ≤ 1 lần | 0 | Chưa rõ, nhất là AR | — |

Nếu gộp các lựa chọn rẻ (bỏ `bge0_orig`, batch, prefix, NLI fp16), một lần chấm đầy đủ ước giảm từ khoảng 8 giờ xuống **khoảng 4.5–5.5 giờ** [U]. Cộng thêm cache theo cặp thì các phiên sau chỉ trả tiền cho cặp mới.

---

## 5. Fine-tune reranker với khoảng 1.5k claim và khoảng 3k cặp có nhãn mỗi ngôn ngữ

### 5.1 Bằng chứng mới

| Nguồn | Thiết lập | Kết quả liên quan |
|---|---|---|
| Tevatron + Megatron (Xu et al., SIGIR-AP 2026) [Đ] | Qwen3-8B, RLHN-680K, 1 epoch, điểm = logit yes − logit no, **listwise group 8 (1 positive + 7 hard negative)**, len 512 | BEIR-15 rerank top-200: full FT 0.596 / 0.624 / 0.619, **LoRA r16** 0.590 / 0.614 / 0.610 (first stage BM25 / E5 / SPLADE). Distill KL từ Qwen3-Reranker-8B (MoE) 0.587–0.615, **kém** contrastive 0.600–0.630. LoRA cần lr gấp 10 lần full FT |
| Thakur et al. 2025, "Hard Negatives, Hard Lessons" [Đ, abstract] | Dùng LLM để gán nhãn lại false negative thành positive | Retriever tăng 0.7–1.4 nDCG@10 trên BEIR; reranker (Qwen2.5-3B) có "similar gains" |
| R2R (arXiv 2511.19987) [G] | Fine-tune Qwen3-Reranker/BGE trên dữ liệu miền | Dễ overfit vào tín hiệu bề mặt và quên năng lực tổng quát |
| Jedidi et al.; Lu et al. [Đ] | SFT có reasoning | Không giúp. Không cần sinh reasoning trace cho dữ liệu train |
| OOF của mình [R] | `bgeft`: bge-v2-m3, 4 layer cuối, listwise CE với nhóm (1 positive + NEI + unjudged rank 10–200), 1 epoch, khoảng 9 phút/fold | Trong LTR: +0.0045 AR / +0.0034 DE (CI chứa 0). Trong RRF: +0.029 / +0.033 |

### 5.2 Khả thi trên T4 [U]

Giả định: khoảng 2×780×(0.8 fold) ≈ 1,250 claim-ngôn ngữ mỗi fold, mỗi claim khoảng 2–3 positive S/R, nên khoảng 3,000 nhóm. Mỗi nhóm 8 tài liệu × khoảng 450 token, tức khoảng 24k cặp mỗi epoch.

| Cấu hình | Bộ nhớ (1 T4) | Thời gian / fold / epoch | 5 fold trên 2 GPU | Đánh giá |
|---|---|---|---|---|
| Qwen3-Reranker-4B LoRA r16, fp16 + GradScaler, gradient checkpointing | 8 GB trọng số + khoảng 1–3 GB, vừa | Forward khoảng 3.5 cặp/s, train khoảng 3–4 lần forward → **khoảng 2–2.5 giờ**; có checkpointing thì **3–5 giờ** | 8–12 giờ, hết một phiên | **Không khả thi** trong 19 ngày cùng các việc khác |
| Qwen3-Reranker-4B LoRA, 2-fold cross-fit, group 4, len 384 | như trên | khoảng 1–1.5 giờ / fold | khoảng 1.5 giờ | Khả thi nhưng rủi ro: fp16 với model gốc bf16, overfit |
| Qwen3-Reranker-0.6B full FT (Adam fp32 khoảng 10 GB) | vừa sát | khoảng 20–35 phút | khoảng 1.5 giờ | Khả thi; nhưng 0.6B zero-shot yếu và không ổn định (3.2) |
| bge-v2-m3 full FT (đợt trước, Đ2) | khoảng 9 GB + activation | khoảng 30–45 phút | khoảng 2 giờ | Đã đề xuất, chưa làm |

Rủi ro fp16: Qwen3 được train ở bf16. Đã có báo cáo RMSNorm ra 0 hoặc NaN khi build TensorRT fp16 cho Qwen3-Embedding [G]. Suy luận fp16 hiện tại của mình vẫn hữu hạn (đã kiểm `isfinite`) [R]. Khi train, loss scale và gradient có thể tràn. Cần GradScaler và giữ LoRA ở fp32.

### 5.3 Công thức đề xuất (chỉ ghi phần mới so với đợt trước)

1. **Distill miễn phí từ Qwen đã cache.** Điểm `qwen4_orig` có sẵn trên top-60 của mọi claim train [R], và là điểm zero-shot nên không rò nhãn. Loss của student (bge-v2-m3 hoặc Qwen3-0.6B) = listwise CE với gold (positive S/R so với NEI và hard negative) + λ·KL(softmax(qwen/T) ‖ softmax(student)) trên top-60.
   - Tevatron cho thấy distill riêng lẻ không thắng contrastive, nên phải **kết hợp cả hai**, không thay thế.
   - Lợi ích kỳ vọng chính: student mang tín hiệu kiểu Qwen xuống hạng 61–280, nơi Qwen không chấm. Phần recall có thể lấy lại ở đó khoảng 0.035 AR (0.614 → 0.649).
2. **Lọc hoặc gán lại false negative bằng Qwen.** Bỏ khỏi tập negative những cặp unjudged có `qwen4_orig` cao hơn điểm positive thấp nhất của claim (theo tinh thần RLHN). Không gán chúng thành positive, vì metric tính unjudged là trượt.
3. **Group size 8** (1 positive + NEI + hard negative đã lọc + 1–2 random) như Tevatron. Hiện `FT_GROUP` đang dùng cùng ý tưởng.
4. **LoRA chỉ cho model ≥ 4B và chỉ khi còn dư một phiên.** Dùng 2-fold cross-fit thay vì 5 fold. Với 0.6B/0.568B thì fine-tune toàn bộ.
5. **Không sinh reasoning, không dùng listwise sinh token.**

---

## 6. Ensemble và kết hợp reranker bằng LTR

- **Bằng chứng trong repo mạnh hơn mọi nguồn ngoài.** OOF view nllb13, paired bootstrap [R]:
  - `ltr_qwen` so với `ltr_base`: +0.013 [+0.006, +0.021] (AR), +0.007 [−0.001, +0.015] (DE);
  - `ltr_all` so với `ltr_qwen`: +0.017 / +0.018, CI dương;
  - `ltr_ft` so với `ltr_all`: +0.0045 / +0.0034, CI chứa 0.

  Feature đa dạng kiểu khác hẳn (NLI: P(S/R/N); meta) giúp nhiều hơn thêm một cross-encoder cùng họ (bge fine-tune).
- **Bên ngoài:**
  - Gecko gộp hai LLM reranker bằng RRF [G].
  - Một ablation nhỏ trong RAG (93 query) cho thấy ensemble 2–3 cross-encoder không thắng MiniLM đơn lẻ [G].
  - Kết luận: lợi ích phụ thuộc vào độ đa dạng của thành phần, không có quy luật chung.
- **Hàm ý:**
  - (a) Thành viên mới nên khác kiến trúc, khác dữ liệu train, hoặc khác view: Querit-4B (từ embedding), jina-v3.5 (listwise), mxbai-v2 (huấn luyện RL), Qwen trên view EN.
  - (b) **Giả thuyết pool alignment:** `minilm_en__rk` có gain gấp 10–40 lần feature thứ hai [R]. Pool gold năm 2025 được dựng bằng BM25 + cross-encoder MS MARCO và run của các đội (đợt 2026-12-11). Vì vậy các cross-encoder MS MARCO rẻ khác (ms-marco-MiniLM-L6-v2, ms-marco-electra-base, bge-reranker-base/large trên view EN) có thể mang tín hiệu "được annotate hay không" mà Qwen không có. Chi phí rất thấp (MiniLM-L6 chỉ vài phút). Chưa có bằng chứng ngoài; chỉ kiểm được bằng OOF.
  - (c) LTR cần feature dạng hạng/z-score trong từng claim. Đã có `__rk`, `__z`, `__gap` [R], nên thêm thành viên chỉ là thêm cột.

---

## 7. Điều chỉnh kết luận của đợt 2026-12-11

| Kết luận cũ | Bằng chứng mới | Điều chỉnh |
|---|---|---|
| "4B là đủ, không đầu tư 8B" (dựa trên MMTEB-R 72.94 so với 72.74) | Bảng Querit: 8B hơn 4B **+1.55 Climate-FEVER, +2.03 SCIDOCS, +2.34 MIRACL-AR** [Đ] | 8B **có** lợi thật ở đúng các miền liên quan. Nhưng 8B fp16 cần chia qua 2 GPU (khoảng 2–4 lần thời gian 4B), còn int8/int4 lại có rủi ro cho AR. **Vẫn không ưu tiên**; chỉ cân nhắc 8B trên top-20–30 nếu đã cắt được thời gian ở mục 4 |
| bge-reranker-v2-m3 cao nhất MIRACL (69.32) | Bảng Querit: bge-v2-m3 MIRACL avg 67.64, Querit-4B 71.13, Qwen3-4B 67.47; bảng jina: AR bge 80.51 so với Qwen 78.32 [Đ] | bge-v2-m3 vẫn mạnh ở AR cùng ngôn ngữ. Nhưng trong LTR của mình, `bge0_orig` gần như không được dùng [R]. Nên dùng bge cho view EN, kèm fine-tune |
| Listwise LLM: không ưu tiên | Lu et al., Jedidi et al., ReasonRank BEIR [Đ] | Củng cố thêm: reasoning và listwise có sinh token đều không đáng làm. **Ngoại lệ mới:** listwise một lượt forward (jina-v3/v3.5) rẻ, có thể dùng làm feature |
| Distill Qwen → cross-encoder (Đ4) | Tevatron: distill KL không thắng contrastive [Đ]; điểm Qwen train đã có sẵn trong cache [R] | Distill vẫn đáng làm vì **chi phí teacher bằng 0**, nhưng chỉ như loss phụ trộn với contrastive |
| LoRA cho Qwen3-4B (Đ6b) | Tevatron: LoRA kém full FT ≤ 1 điểm [Đ]; ước lượng 3–5 giờ/fold trên T4 [U] | Chất lượng ổn nhưng **không khả thi về thời gian** với 5-fold OOF. Hạ xuống P3 |

---

## 8. Đề xuất áp dụng (xếp theo ưu tiên)

Quy ước chung:
- Mọi thí nghiệm chạy trên notebook v3 với `CACHE_IMPORT` trỏ vào output phiên 3. Ablation theo `CLAUDE.md`.
- So sánh bằng **OOF T1 (scheme A, 658 claim mỗi ngôn ngữ)** và paired bootstrap so với `ltr_ft_nliFT` (OOF AR 0.3658 / DE 0.3952).
- **Không chọn bằng điểm Codabench.**
- "GPU giờ" tính trên 2×T4, theo ước lượng [U], trừ khi ghi khác.

### Đ1 (P0). Ablation scorer bằng cache: quyết định trả tiền cho scorer nào
- **Thay đổi:**
  1. Thêm thí nghiệm `ltr_ft_nliFT_no_bge0o` (`drop` mọi cột `bge0_orig*`) và `ltr_ft_nliFT_no_bge0` (bỏ cả `bge0`).
  2. Thêm tùy chọn `qwen_depth` trong 09/10 để đặt NaN cho feature Qwen ở hạng cascade > K, với K ∈ {30, 45}.
  3. Tính recall@{60,100,150} của cascade mới RRF(`minilm_en`, `pool`) và so với cascade hiện tại.
- **Kỳ vọng Task 1:** khoảng 0 (mục đích là cắt chi phí mà không mất điểm). Có thể +/−0.002.
- **GPU:** 0 (chỉ CPU, khoảng 5 phút mỗi thí nghiệm). Mở đường tiết kiệm 1.5–3 giờ mỗi lần chấm lại.
- **Độ khó:** thấp.
- **File:** `notebooks/archive/v3_src/01_config.py` (EXPERIMENTS), `09_features.py` (mask theo hạng cascade), `10_experiments.py` (nếu cần tham số mới).
- **Rủi ro:** LightGBM có thể bù tín hiệu bị bỏ bằng feature khác trên OOF nhưng không bù được trên test. Phương sai lớn khi chỉ có 658 claim.
- **Kiểm chứng:** ΔOOF T1 AR/DE kèm CI90. Tiêu chí bỏ một scorer: CI của Δ chứa 0 **và** cận dưới ≥ −0.005 ở cả hai ngôn ngữ.

### Đ2 (P0). Đo thời gian từng scorer + cache theo cặp
- **Thay đổi:**
  1. Ghi `seconds`, `pairs_per_s` và `attn_implementation` vào `SCORER_INFO`, sau đó vào manifest.
  2. Chuyển score store sang khóa theo cặp (claim, lang, doc_id) cho từng scorer, signature và view. Viết migration đọc shard cũ.
  3. Kế hoạch chấm chỉ gồm các cặp còn thiếu.
- **Kỳ vọng Task 1:** 0 trực tiếp. Gián tiếp lớn: các phiên sau đổi view/pool/cascade chỉ tốn 20–50% hiện tại [U], nên có thời gian cho fine-tune và scorer mới.
- **GPU:** tiết kiệm khoảng 4–6 giờ cho mỗi lần đổi pool [U]. Phiên đầu sau khi đổi: 0 giờ chấm thêm (migration chạy trên CPU).
- **Độ khó:** vừa.
- **File:** `07_scorers.py` (`plan_scorer`, `run_scorer`), `08_finetune_oof.py` (`oof_scores` dùng `plan_scorer`), `02_imports.py` (nếu đổi cấu trúc thư mục cache).
- **Rủi ro:** lỗi khóa làm lẫn điểm giữa các view. Bắt buộc đưa `text_sig(view)` vào khóa.
- **Kiểm chứng:** chạy mock (`notebooks/archive/v3_src/mock`), so điểm trước và sau migration (phải trùng tuyệt đối); `features.parquet` phải trùng hash.

### Đ3 (P0/P1). Tăng tốc Qwen và bge trong HF: batch theo ngân sách token, prefix KV reuse, NLI fp16
- **Thay đổi:**
  - (a) `QWEN_BATCH` → batch theo ngân sách khoảng 8k token, `RANK_BATCH` → khoảng 24k token.
  - (b) `qwen_batch` dùng prefix cache theo claim, với right padding và `position_ids` nối tiếp.
  - (c) NLI chạy `torch.autocast(fp16)`, giữ kiểm tra `isfinite`; lỗi thì quay về fp32.
  - (d) Log backend SDPA.
- **Kỳ vọng Task 1:** 0 (điểm phải gần như giữ nguyên).
- **GPU:** tiết kiệm khoảng 1.5–3 giờ mỗi lần chấm đầy đủ [U].
- **Độ khó:** (a), (c) thấp; (b) vừa.
- **File:** `07_scorers.py` (`qwen_batch`, `run_scorer` chia batch), `04_views.py` (`load_model`: dtype của NLI, `attn_implementation`), `01_config.py`.
- **Rủi ro:** (b) sai `position_ids` hoặc mask làm điểm lệch. (c) DeBERTa fp16 có thể tràn.
- **Kiểm chứng:** benchmark 2,000 cặp thật trên Kaggle với cấu hình cũ và mới: cặp/s, max |Δđiểm|, Spearman theo claim ≥ 0.999. Không cần OOF nếu điểm trùng. Nếu (c) lệch thì đo lại macro-F1 Task 2 OOF.

### Đ4 (P1). Qwen3-Reranker-4B trên view EN (`qwen4_en`, top-60) chạy bằng đường đã tối ưu ở Đ3
- **Căn cứ:** Qwen là scorer đóng góp lớn nhất [R]. Qwen3-4B mạnh nhất trên MKQA, Climate-FEVER và SCIDOCS [Đ]. Bản dịch giúp reranker zero-shot (Zuo et al., đợt trước). Đề xuất này đã có ở P1.3 đợt trước; điểm mới là làm sau Đ3 để chi phí còn khoảng 2–3 giờ thay vì khoảng 4.5 giờ.
- **Kỳ vọng Task 1:** +0.003–0.010 OOF TB [U]. Có thể lớn hơn ở AR nếu bản dịch nllb13 tốt.
- **GPU:** thêm khoảng 2–3 giờ (một lần, sau đó cache) [U].
- **Độ khó:** thấp (thêm một lời gọi `run_scorer` với `english`).
- **File:** `07_scorers.py`, `01_config.py` (GROUP_SCORER/feature group `qwen` gồm cả `qwen4_en`), `09_features.py` nếu cần.
- **Rủi ro:** tương quan cao với `qwen4_orig` nên lợi ích biên nhỏ; tốn thời gian.
- **Kiểm chứng:** `ltr_ft_nliFT + qwen4_en` so với `ltr_ft_nliFT`, paired bootstrap theo AR/DE. Chỉ giữ khi CI90 AR hoặc DE nằm trên 0.

### Đ5 (P1). Cross-encoder rẻ "khớp pool" làm feature (MiniLM-L6, electra-base, bge-reranker-base/large trên view EN)
- **Căn cứ:** `minilm_en__rk` thống trị LTR [R]. Pool gold được dựng từ cross-encoder MS MARCO và run của các đội 2025 (đợt trước). Đây là **giả thuyết**, chưa có bằng chứng ngoài.
- **Kỳ vọng Task 1:** 0 đến +0.01 [U]. Độ không chắc chắn cao.
- **GPU:** MiniLM-L6 khoảng 5 phút; electra-base khoảng 15–20 phút; bge-reranker-large view EN (cùng cỡ bge-v2-m3) khoảng 1.2–1.5 giờ trên toàn pool [U]. Bắt đầu với hai model rẻ.
- **Độ khó:** thấp (cùng `ce_scorer`, thêm role vào `CATALOG`).
- **File:** `01_config.py` (`CATALOG`, `GROUP_SCORER`, nhóm feature), `07_scorers.py`.
- **Rủi ro:** trùng lặp với `minilm_en`; LightGBM overfit khi nhiều cột tương quan.
- **Kiểm chứng:** thêm từng nhóm một, paired bootstrap; xem gain trong importance.

### Đ6 (P1). Fine-tune bge-v2-m3 có distill từ điểm Qwen đã cache + lọc false negative bằng Qwen
- **Căn cứ:** công thức đội thắng (đợt trước), Tevatron (group 8, contrastive tốt hơn distill riêng lẻ), Thakur et al. (false negative), Qwen train đã có sẵn [R].
- **Thay đổi:**
  - `bge_steps` loại các unjudged có `qwen4_orig` ≥ điểm positive thấp nhất của claim;
  - loss = CE listwise (hiện có) + λ·KL tới softmax của Qwen trên các tài liệu trong nhóm có điểm Qwen;
  - fine-tune toàn bộ hoặc 8–12 layer thay vì 4.
- **Kỳ vọng Task 1:** +0.003–0.010 OOF trong LTR [U]. Hiện `bgeft` chỉ thêm +0.004.
- **GPU:** train 5 fold khoảng 1–1.5 giờ; chấm `bgeft` (FT_POOL 100, 2 view, 5 fold) như hiện tại, khoảng 1 giờ [U].
- **Độ khó:** vừa.
- **File:** `08_finetune_oof.py` (`bge_steps`, `train_bge`, `trainable`), `01_config.py` (`FT_LAYERS`, λ, T).
- **Rủi ro:** fold leakage nếu dùng điểm Qwen của claim test. Không có rò nhãn vì Qwen là zero-shot. FP16 khi train toàn bộ: dùng master fp32 (đã có `training=True` → fp32 + autocast).
- **Kiểm chứng:** `ltr_ft` với `bgeft` mới so với cũ; kèm `rrf_ft_qwen` để thấy chất lượng riêng của model.

### Đ7 (P2). Một reranker khác kiến trúc làm thành viên: Querit-Reranker-4B **hoặc** jina-reranker-v3.5 **hoặc** mxbai-rerank-large-v2
- **Căn cứ:** Querit-4B có MIRACL AR/DE và SciFact cao nhất [Đ]; jina-v3.5 có BEIR cao nhất ở 0.6B [Đ]; mxbai Apache-2.0, 1.5B, Climate-FEVER 42 [Đ].
- **Chọn:** Querit-4B nếu chấp nhận chi phí ngang Qwen (khoảng 2–4.5 giờ cho top-60). jina-v3.5 nếu cần rẻ: 0.6B, 64 tài liệu mỗi lượt, ước 0.5–1 giờ cho top-60 [U]; không cache theo cặp được. Đọc lại quy định giấy phép và quy tắc công bố mã của cuộc thi: CC BY-NC thường dùng được cho nghiên cứu, nhưng phải xác nhận.
- **Kỳ vọng Task 1:** 0 đến +0.008 [U].
- **GPU:** +0.5–4.5 giờ tùy model [U].
- **Độ khó:** vừa. Querit chưa có code chấm điểm trên card, phải đọc mã hoặc paper (softmax 2 lớp trên CLS). jina cần `trust_remote_code`.
- **File:** `01_config.py`, `04_views.py` (`model_class`), `07_scorers.py` (hàm chấm riêng).
- **Rủi ro:** Querit-4B card không liệt kê tiếng Ả Rập; jina-v3.5 khuyến nghị bf16 (cần kiểm fp16 trên T4); tốn thời gian.
- **Kiểm chứng:** như Đ4.

### Đ8 (P2). Benchmark vLLM trên T4 (notebook riêng, 30–45 phút)
- **Thay đổi:**
  - Cài vLLM bản build cu12x tương thích driver Kaggle;
  - `LLM(model="Qwen/Qwen3-Reranker-4B", runner="pooling", dtype="float16", hf_overrides=…)`, chạy `llm.score` trên 2,000 cặp thật;
  - đo cặp/s, so điểm với HF.
- **Kỳ vọng Task 1:** 0.
- **GPU:** tốn khoảng 0.5–0.75 giờ để đo. Nếu đạt ≥ 1.5 lần so với Đ3 thì tiết kiệm thêm 1–2 giờ mỗi lần chấm Qwen [U].
- **Độ khó:** cao (môi trường).
- **File:** notebook benchmark riêng. Chỉ khi thắng mới sửa `07_scorers.py` (thêm backend tùy chọn).
- **Rủi ro:** thay torch làm hỏng các phần khác của notebook; không chắc prefix caching hoạt động với pooling.
- **Kiểm chứng:** Spearman theo claim ≥ 0.999 so với HF; cặp/s.

### Đ9 (P3). Qwen3-Reranker-8B trên top-20–30, fp16 chia qua 2 GPU
- **Căn cứ:** bảng Querit (8B hơn 4B 1.5–2.3 điểm ở Climate-FEVER, SCIDOCS, MIRACL-AR) [Đ].
- **Kỳ vọng Task 1:** 0 đến +0.005 [U]. Thông tin thêm so với 4B có thể ít.
- **GPU:** khoảng 2–3 giờ cho top-25 [U].
- **Độ khó:** vừa (`device_map="auto"`, không data-parallel được).
- **File:** `04_views.py`, `07_scorers.py`.
- **Rủi ro:** thời gian; bộ nhớ 2 × 8.2 GB cộng activation.
- **Kiểm chứng:** như Đ4. Chỉ làm khi Đ1–Đ3 đã giải phóng được ít nhất 3 giờ.

### Không nên làm
- Reranker có reasoning (Rank1, ReasonRank, ERank, Rank-K) và listwise sinh token (RankZephyr, FIRST): bằng chứng chất lượng âm hoặc trung tính trên BEIR [Đ], và rất đắt trên T4.
- AWQ/GPTQ để tăng tốc 4B: không tăng tốc prefill; không có số chất lượng [G].
- LoRA Qwen3-Reranker-4B với 5-fold OOF: khoảng 8–12 giờ [U].
- Qwen3-Reranker-0.6B zero-shot: không ổn định giữa các benchmark (Climate-FEVER 23.67 so với 44.11) [Đ] và đã hại pipeline (đợt trước).
- bge-reranker-v2.5-gemma2-lightweight (9B): không vừa 1 T4 ở fp16.

### Bảng ưu tiên

| # | Đề xuất | Ưu tiên | Kỳ vọng T1 | GPU giờ | Độ khó |
|---|---|---|---|---|---|
| Đ1 | Ablation scorer từ cache | P0 | ≈ 0 (để cắt chi phí) | 0 | Thấp |
| Đ2 | Đo thời gian scorer + cache theo cặp | P0 | 0 (gián tiếp lớn) | −4 đến −6 mỗi lần đổi pool | Vừa |
| Đ3 | Batch theo token + prefix KV + NLI fp16 | P0/P1 | 0 | −1.5 đến −3 mỗi lần chấm | Thấp–vừa |
| Đ4 | `qwen4_en` | P1 | +0.003–0.010 | +2–3 | Thấp |
| Đ5 | Cross-encoder rẻ khớp pool | P1 | 0 đến +0.01 | +0.1–1.5 | Thấp |
| Đ6 | bgeft + distill Qwen + lọc FN | P1 | +0.003–0.010 | khoảng +2 | Vừa |
| Đ7 | Querit-4B / jina-v3.5 / mxbai | P2 | 0 đến +0.008 | +0.5–4.5 | Vừa |
| Đ8 | Benchmark vLLM | P2 | 0 | +0.5 (đo) | Cao |
| Đ9 | Qwen3-8B top-25 | P3 | 0 đến +0.005 | +2–3 | Vừa |

**Trình tự gợi ý cho 19 ngày** (chạy tuần tự trên một tài khoản):
1. Phiên CPU-only: Đ1, cùng lúc cài Đ2 và Đ3 (mock-test).
2. Một phiên GPU: benchmark Đ3, sau đó chạy Đ4 và Đ5.
3. Một phiên GPU: Đ6.
4. Chỉ khi còn quota: Đ7/Đ8/Đ9.

---

## 9. Câu hỏi mở cần đo

1. Thời gian thật của `bge0_*`, `minilm_en`, `qwen4_orig`. Ước lượng ở mục 2.2 có thể lệch ±30%.
2. Backend SDPA thực tế trên Kaggle T4 cho Qwen3 và XLM-R.
3. Tỷ lệ chồng lấn pool giữa các view (nllb600 với nllb13), để định lượng lợi ích của cache theo cặp.
4. Phiên bản vLLM nào cài được trên driver Kaggle hiện tại mà không phá torch.
5. Querit-4B và jina-v3.5 có ổn định ở fp16 không (cả hai đều phát hành ở bf16).
6. Quy tắc cuộc thi có cho phép model CC BY-NC không.

---

## 10. Tài liệu tham khảo

**Model và benchmark reranker (2025–2026)**
1. Zhong et al. (2026). *Querit-Reranker: Training Compact Multilingual Rerankers via Efficient Label-Free Distribution Adaptation*. arXiv:2606.19037. https://arxiv.org/abs/2606.19037 (bảng: https://arxiv.org/html/2606.19037v3) [Đ]
2. Querit-4B model card. https://huggingface.co/Querit/Querit-4B [Đ]
3. Wang et al. (2025). *jina-reranker-v3: Last but Not Late Interaction for Listwise Document Reranking*. arXiv:2509.25085. https://arxiv.org/html/2509.25085v4 [Đ]
4. jina-reranker-v3 model card. https://huggingface.co/jinaai/jina-reranker-v3 [Đ]
5. jina-reranker-v3.5 model card. https://huggingface.co/jinaai/jina-reranker-v3.5 [Đ]; blog: https://jina.ai/news/jina-reranker-v3-5-faster-listwise-reranking-hybrid-attention-self-distillation (trả 503, không đọc được)
6. Zhao et al. (2026). *Lychee-Reranker (KaLM-Reranker-V1): Fast but Not Late Interaction for Compressed Document Reranking*. arXiv:2606.22807. https://arxiv.org/abs/2606.22807 [Đ, abstract]
7. Liu et al. (2025). *E2Rank: Your Text Embedding can Also be an Effective and Efficient Listwise Reranker*. arXiv:2510.22733. https://arxiv.org/abs/2510.22733 ; https://alibaba-nlp.github.io/E2Rank [Đ, không có số dạng văn bản]
8. *ERank: Fusing Supervised Fine-Tuning and Reinforcement Learning for Effective and Efficient Text Reranking* (2025). arXiv:2509.00520. https://arxiv.org/abs/2509.00520 [Đ, abstract]
9. Liu, Ma et al. (2025). *ReasonRank: Empowering Passage Ranking with Strong Reasoning Ability*. arXiv:2508.07050 (ACL 2026). https://arxiv.org/html/2508.07050v2 [Đ]
10. Weller et al. (2025). *Rank1: Test-Time Compute for Reranking in Information Retrieval*. arXiv:2502.18418. https://arxiv.org/abs/2502.18418 [G]
11. mxbai-rerank-large-v2 model card. https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2 [Đ]
12. BAAI bge-reranker-v2.5-gemma2-lightweight. https://huggingface.co/BAAI/bge-reranker-v2.5-gemma2-lightweight [G]; số BEIR/MIRACL theo AlphaSignal: https://alphasignal.ai/model/baai-s-bge-reranker-v2-5-cuts-rag-compute-by-60-without-losing-accuracy [G]
13. Qwen3-Reranker-4B model card. https://huggingface.co/Qwen/Qwen3-Reranker-4B (đã đọc ở đợt trước)

**Pointwise, listwise và reasoning**
14. Lu et al. (2025). *Rethinking Reasoning in Document Ranking: Why Chain-of-Thought Falls Short*. arXiv:2510.08985. https://arxiv.org/html/2510.08985v1 [Đ]
15. Jedidi, Chuang, Glass, Lin (2025). *Don't "Overthink" Passage Reranking: Is Reasoning Truly Necessary?* arXiv:2505.16886. https://arxiv.org/html/2505.16886v1 [Đ]
16. Abdallah et al. (2025). *How Good are LLM-based Rerankers? An Empirical Analysis of State-of-the-Art Reranking Models*. arXiv:2508.16757. https://arxiv.org/html/2508.16757v1 [Đ]
17. Rank-K (2025). *Rank-K: Test-Time Reasoning for Listwise Reranking*. arXiv:2505.14432. https://arxiv.org/html/2505.14432v1 [G]
18. Zuo et al. (2025). *Evaluating Large Language Models for Cross-Lingual Retrieval*. arXiv:2509.14749. https://arxiv.org/abs/2509.14749 [G cho câu về pairwise]

**Fine-tune và dữ liệu train**
19. Xu, Ma, Zhuang, Gao, Ye, Wang, Callan, Lin (2026). *Tevatron Meets Megatron: Expert-Parallel LLM Reranker Training on an Academic Budget*. SIGIR-AP 2026. arXiv:2608.00916. https://arxiv.org/html/2608.00916 [Đ]
20. Thakur, Zhang, Ma, Lin (2025). *Hard Negatives, Hard Lessons: Revisiting Training Data Quality for Robust Information Retrieval with LLMs*. arXiv:2505.16967. https://arxiv.org/abs/2505.16967 [Đ, abstract]
21. R2R: multi-domain reranker LoRA routing (2025). arXiv:2511.19987. https://arxiv.org/pdf/2511.19987 [G]
22. *How Relevance Emerges: Interpreting LoRA Fine-Tuning in Reranking LLMs* (2025). arXiv:2504.08780. https://arxiv.org/abs/2504.08780 [Đ, abstract; không có số]

**Suy luận, phần cứng, lượng tử hóa**
23. vLLM: GPU installation (yêu cầu compute capability 7.5). https://docs.vllm.ai/en/latest/getting_started/installation/gpu/ [Đ]
24. vLLM: Attention backend feature support. https://docs.vllm.ai/en/latest/design/attention_backends/ [Đ]
25. vLLM: Scoring (pooling models, Qwen3-Reranker `hf_overrides`). https://docs.vllm.ai/en/v0.20.0/models/pooling_models/scoring/ [Đ]
26. vLLM: Pooling models. https://docs.vllm.ai/en/latest/models/pooling_models/ [Đ]
27. vLLM: Quantization supported hardware (v0.7–v0.10). https://docs.vllm.ai/en/v0.10.1/features/quantization/supported_hardware.html [G]
28. Diễn đàn vLLM: OutOfResources trên Turing (SM75), head_dim = 512. https://discuss.vllm.ai/t/title-outofresources-shared-memory-98304-65536-on-turing-sm75-global-attention-layers-with-head-dim-512/2990 [G]
29. kaggle-vllm (mô tả môi trường Kaggle 2×T4, CUDA 12.8; nguồn thứ ba). https://pypi.org/project/kaggle-vllm/ [G]
30. SGLang rerank models. https://docs.sglang.io/supported_models/rerank_models.html [G]
31. NVIDIA T4 datasheet. https://www.nvidia.com/en-us/data-center/tesla-t4/ [Đ]
32. PyTorch blog: *Accelerating Large Language Models with Accelerated Transformers* (flash kernel SM80). https://pytorch.org/blog/accelerating-large-language-models/ [G]
33. Zheng et al. (2025). *An Empirical Study of Qwen3 Quantization*. arXiv:2505.02214. https://arxiv.org/abs/2505.02214 [G]
34. Checkpoint lượng tử hóa cộng đồng (không có số đánh giá): https://huggingface.co/drawais/Qwen3-Reranker-4B-AWQ-INT4 ; https://huggingface.co/boboliu/Qwen3-Reranker-4B-W4A16-G128 [G]
35. Diễn đàn NVIDIA: TensorRT fp16 cho Qwen3-Embedding-0.6B ra toàn 0 (RMSNorm). https://forums.developer.nvidia.com/t/tensorrt-produce-all-zero-output-for-qwen3-embedding-0-6b/337047 [G]

**Ensemble**
36. Lee et al. (2024). *Gecko: Versatile Text Embeddings Distilled from Large Language Models* (RRF các LLM reranker). arXiv:2403.20327. https://arxiv.org/pdf/2403.20327 [G]
37. *Retrieval Augmented Generation Compositionality* (2026). arXiv:2610.29722 (ablation ensemble cross-encoder, 93 query). https://arxiv.org/pdf/2610.29722 [G]

**Trong repo**
38. Manifest phiên 3: `outputs/results (1)/submissions/manifest-cc27-v3.0.0-20261215T114613098033Z.json` (OOF, feature importance, số cặp từng scorer). [R]
39. Log phiên 3: `outputs/results (1)/v3_logs/pipeline.log` (thông lượng NLI). [R]
40. EDA: `outputs/eda/20261210T113848Z/summary.json` (phân bố độ dài token). [R]
41. Mã: `notebooks/archive/v3_src/01_config.py`, `04_views.py`, `07_scorers.py`, `08_finetune_oof.py`, `10_experiments.py`. [R]
