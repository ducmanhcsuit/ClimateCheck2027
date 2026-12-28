# Giấy phép dữ liệu và mô hình

Mã nguồn theo giấy phép MIT ([`LICENSE`](LICENSE)). Giấy phép đó **không** áp dụng cho dữ liệu dưới đây.

## Dữ liệu phái sinh từ ClimateCheck-CL: CC BY-NC 4.0

Nguồn: [ClimateCheck-CL](https://huggingface.co/datasets/rabuahmad/climatecheck-cl) của ban tổ chức ClimateCheck 2027, giấy phép [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Các tệp dưới đây là bản đã sửa đổi, phát hành cùng giấy phép và chỉ cho mục đích phi thương mại.

| Tệp | Sửa đổi |
|---|---|
| `src/climatecheck/rerank/data/claims_ar_mt2.json`, `claims_de_mt2.json` | Claim Ả Rập và Đức được Claude dịch sang tiếng Anh. Không dùng claim tiếng Anh gốc |
| `src/climatecheck/rerank/data/claims_ar_open.json`, `claims_de_open.json` | Claim Ả Rập và Đức được Index-Translate-9B dịch sang tiếng Anh. Không dùng claim tiếng Anh gốc |
| `src/climatecheck/rerank/data/t2_q9.json` | Xác suất nhãn do Qwen3.5-9B chấm cho cặp claim–abstract |
| `src/climatecheck/rerank/data/llm_gate_pairs.json` | Danh sách cặp claim–abstract được rút mẫu |
| `docs/paper/data/ar_translations_claude.json` | Bản dịch của các claim train Ả Rập |
| `docs/paper/data/*ratings*.csv`, `translation_reading.csv` | Điểm chấm và ghi chú theo cặp |
| `notebooks/08_*.ipynb` đến `21_*.ipynb` | Phần dữ liệu nhúng, lấy từ các tệp trên |
| Claim được trích trong `docs/`, `PROGRESS.md` và `notebooks/archive/` | Trích dẫn ngắn |

Repo không chứa bộ dữ liệu gốc hay [corpus abstract](https://huggingface.co/datasets/rabuahmad/climatecheck_publications_corpus) (Apache-2.0). Tải từ nguồn, xem [`data/raw/README.md`](data/raw/README.md).

## Mô hình

Repo không chứa trọng số. Giấy phép đọc từ trang mô hình trên Hugging Face ngày 2026-12-27; Qwen3.6-27B, Index-Translate-9B và DeBERTa-v3-large đọc ngày 2026-12-28.

| Mô hình | Giấy phép |
|---|---|
| `facebook/nllb-200-distilled-600M`, `facebook/nllb-200-distilled-1.3B` | CC BY-NC 4.0 |
| `jinaai/jina-embeddings-v5-text-small` | CC BY-NC 4.0 |
| `Qwen/Qwen3-Reranker-4B`, `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-14B`, `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.6-27B` (bản GGUF của `unsloth`), `IndexTeam/Index-Translate-9B` | Apache-2.0 |
| `BAAI/bge-reranker-v2-m3`, `cross-encoder/ms-marco-MiniLM-L12-v2`, `prithivida/Splade_PP_en_v2` | Apache-2.0 |
| `BAAI/bge-m3`, `intfloat/multilingual-e5-base`, `colbert-ir/colbertv2.0`, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | MIT |
| `Qwen/Qwen2.5-3B-Instruct` (chỉ thí nghiệm cũ) | Giấy phép riêng của Qwen, xem trang mô hình |

Hệ thống dùng NLLB và jina, nên chạy nguyên hệ thống chỉ phù hợp mục đích phi thương mại.
