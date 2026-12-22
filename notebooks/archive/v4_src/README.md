# Mã nguồn notebook v4

Đây là nguồn chính của [`../climatecheck-2027-v4-4-1.ipynb`](../climatecheck-2027-v4-4-1.ipynb) (v4.4.1). Các bản `climatecheck-2027-v4-4.ipynb` (v4.4.0, đã chạy Kaggle), `climatecheck-2027-v4.ipynb` (v4.0.0, đã chạy phiên A–D), `climatecheck-2027-v4-1.ipynb` (v4.1.0), `climatecheck-2027-v4-2.ipynb` (v4.2.1) và `climatecheck-2027-v4-3.ipynb` (v4.3.0) được giữ nguyên; build không ghi đè chúng. Muốn sửa notebook thì sửa file ở đây rồi build lại; **đừng sửa trực tiếp file `.ipynb`**. Mô tả, số đo và cách chạy trên Kaggle: [`docs/experiments/v4_notebook.md`](../../../docs/experiments/v4_notebook.md).

v4 tách từ [`../v3_src/`](../v3_src/README.md). Cấu trúc 12 stage giữ nguyên. Các file thay đổi nhiều:

| File | Thay đổi so với v3 |
|---|---|
| `01_config.py` | `VERSION=4.0.0`; cờ `POOL_EXT_K`, `NN_POOL_CLAIMS`, `STAGE1`, `QWEN_EN_POOL`, `PRIOR_KNN`; thí nghiệm `ltr_v4`, `logreg_v4`, `v4_ens`, `v4_ens_nliFT`; ranker `ens`, khóa `seeds`, `t2="stack"`; `REFERENCE="ltr_ft_nliFT"` |
| `06_pool.py` | `POOL_BASE` (đúng pool v3) + phần mở rộng; `PriorIndex` (prior và láng giềng, lồng theo fold); v4.4: 120 ứng viên jina (`JINA_POOL`) |
| `07_scorers.py` | Chấm theo lớp (`run_layers`: lớp v3 rồi delta); cascade học được `STAGE1`; tập `ELIGIBLE`; Qwen trên bản dịch |
| `08_finetune_oof.py` | `oof_layers` cho `bgeft` / `nliFT`; v4.2: LoRA Qwen3-Reranker (`qwenft`) và cổng dừng sớm |
| `09_features.py` | Feature truy hồi dùng hàm chung; `pool_src`; nhóm `prior` |
| `10_experiments.py` | Ghép `prior` theo từng model fold; nhiều seed; ranker `ens` |
| `11_task2.py` | `t2="stack"` (logistic regression OOF); v4.1: LLM gán nhãn (`llm_t2`), `t2="stack_llm"`, bootstrap Task 2 |

## Build

```bash
python notebooks/archive/v4_src/build.py   # ghi notebooks/archive/climatecheck-2027-v4-4-1.ipynb
```

## Mock-test

Cần một môi trường riêng có `torch` (CPU là đủ), `transformers>=4.56.2,<6`, `sentencepiece`, `protobuf`, `faiss-cpu`, `pyarrow`, `ijson`, `pandas`, `lightgbm`, `scikit-learn`, `tqdm`, `huggingface_hub`. Dữ liệu mock tạo bằng `mock/make_mock.py` (giống v3; có thể dùng lại `outputs/mock_v3`).

```bash
export HF_HUB_OFFLINE=1
EXPS='["rrf_v2_qwen", "ltr_all", "ltr_ft_nliFT", "ltr_v4", "logreg_v4", "v4_ens", "v4_ens_nliFT"]'
# Phiên A (cờ GPU tắt; mặc định trong 01_config hiện là phiên B nên phải tắt qua V4_OVERRIDES)
V4_OVERRIDES='{"POOL_EXT_K": "0", "NN_POOL_CLAIMS": "0", "STAGE1": "False", "QWEN_EN_POOL": "0"}' \
  python notebooks/archive/v4_src/mock/run_mock.py outputs/mock_v3 work_v4a nllb13 1.0 "$EXPS"
# Phiên B (bật mở rộng pool, STAGE1, Qwen bản dịch), dùng cache của phiên A
V4_OVERRIDES='{"POOL_EXT_K": "55", "NN_POOL_CLAIMS": "3", "STAGE1": "True", "QWEN_EN_POOL": "10"}' \
  python notebooks/archive/v4_src/mock/run_mock.py outputs/mock_v3 work_v4b nllb13 1.0 "$EXPS" <đường dẫn tuyệt đối>/outputs/mock_v3/work_v4a
```

v4.1 (LLM Task 2), dùng cache mock phiên B. Mock tokenizer không có token `A`/`B`/`C` nên phải đổi đáp án:

```bash
EXPS='["rrf_v2_qwen", "ltr_all", "ltr_ft_nliFT", "ltr_v4", "logreg_v4", "v4_ens", "v4_ens_nliFT", "v4_ens_llm"]'
V4_OVERRIDES='{"POOL_EXT_K": "55", "NN_POOL_CLAIMS": "3", "STAGE1": "True", "QWEN_EN_POOL": "10", "LLM_T2_ANSWERS": "(\"yes\", \"no\", \"query\")"}' \
  python notebooks/archive/v4_src/mock/run_mock.py outputs/mock_v3 work_v41 nllb13 1.0 "$EXPS" <đường dẫn tuyệt đối>/outputs/mock_v3/work_v4b/cc27-cache
```

v4.2 (`qwenft`), cùng cache. `QFT_GATE_MIN` = `None` để luôn chạy hết, hoặc số lớn để thử nhánh cổng không đạt:

```bash
EXPS='["rrf_v2_qwen", "ltr_ft_nliFT", "ltr_v4", "logreg_v4", "v4_ens", "ltr_v4_qft", "logreg_v4_qft", "v4_ens_qft"]'
V4_OVERRIDES='{"POOL_EXT_K": "55", "NN_POOL_CLAIMS": "3", "STAGE1": "True", "QWEN_EN_POOL": "10", "QFT_POOL": "12", "QFT_NEG_RANKS": "(5, 30)", "QFT_LAYERS, QFT_RANK, QFT_ALPHA": "1, 4, 8", "QFT_GATE_MIN": "None"}' \
  python notebooks/archive/v4_src/mock/run_mock.py outputs/mock_v3 work_v42 nllb13 1.0 "$EXPS" <đường dẫn tuyệt đối>/outputs/mock_v3/work_v4b/cc27-cache
```

v4.3 (LLM Task 2 + ablation bỏ prior), cùng cache, cùng `V4_OVERRIDES` với v4.1:

```bash
EXPS='["rrf_v2_qwen", "ltr_ft_nliFT", "ltr_v4", "logreg_v4", "v4_ens", "v4_ens_nliFT", "v4_ens_llm", "ltr_v4_np", "logreg_v4_np", "v4_ens_np"]'
```

v4.4 (pool jina), cache mock phiên B. Từ v4.4, mọi lệnh mock cũ ở trên phải thêm `"JINA_POOL": "0"` và `"REUSE_POOLS": "[(55, 3)]"` vào `V4_OVERRIDES`:

```bash
python notebooks/archive/v4_src/mock/make_mock_jina.py outputs/mock_v3   # tạo tệp ứng viên jina giả, chạy một lần
EXPS='["rrf_v2_qwen", "ltr_ft_nliFT", "ltr_v4", "logreg_v4", "v4_ens", "v4_ens_nliFT"]'
V4_OVERRIDES='{"JINA_POOL": "15", "JINA_DEPTH": "60", "STAGE1": "True", "QWEN_EN_POOL": "10", "REUSE_POOLS": "[(55, 3)]"}' \
  python notebooks/archive/v4_src/mock/run_mock.py outputs/mock_v3 work_v44 nllb13 1.0 "$EXPS" <đường dẫn tuyệt đối>/outputs/mock_v3/work_v4b/cc27-cache
```

Giả lập hai GPU bằng hai luồng CPU: đặt `MOCK_DEVICES=2` và `MOCK_QWEN_FT=qwen_tied` (model giả có `lm_head` dùng chung embedding như Qwen3-Reranker-4B thật). Cần dùng khi sửa phần nạp model hoặc fine-tune.

So CSV giữa hai lần mock thì dùng cùng `OMP_NUM_THREADS`.

## Phân tích offline trên dữ liệu thật (`offline/`)

Chạy trên CPU từ cache của một run thật (không cần GPU hay model), từ thư mục gốc repo:

| Script | Việc |
|---|---|
| `load_cache.py` | Dựng lại score store từ `cc27-cache` (ghép shard theo kế hoạch của notebook) |
| `experiments.py` | Harness OOF Task 1: ranker, fold, `FoldFeatures` (prior lồng fold), bootstrap |
| `run_t1.py` | Các thí nghiệm T1 (tái lập v3, prior, ensemble) |
| `run_v4_ranker.py` | Bảng T1 của mục 2.1 trong `v4_notebook.md` |
| `run_t2.py` | So Task 2: hiệu chỉnh v3 với stacking |
| `check_prior.py` | Đối chiếu `PriorIndex` của notebook với harness |

Ví dụ: `python notebooks/archive/v4_src/offline/run_t1.py "outputs/results (1)/v3_store/features.parquet" data/raw "outputs/results (1)/cc27-cache" outputs/v4_offline/t1.json`.
