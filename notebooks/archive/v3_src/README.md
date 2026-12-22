# Mã nguồn notebook v3

Đây là nguồn chính của [`../climatecheck-2027-v3.ipynb`](../climatecheck-2027-v3.ipynb). Muốn sửa notebook thì sửa file ở đây rồi build lại; **đừng sửa trực tiếp file `.ipynb`**, vì lần build sau sẽ ghi đè. Hướng dẫn chạy trên Kaggle xem [`docs/experiments/v3_notebook.md`](../../../docs/experiments/v3_notebook.md).

## Cấu trúc

| File | Vai trò |
|---|---|
| `01_config.py` … `12_export.py` | Mỗi file là một ô `%%cc_stage`. Dòng đầu là magic, nên các file này không chạy trực tiếp bằng `python` được |
| `setup_env.py` | Ô kiểm tra GPU/Internet và cài thư viện còn thiếu |
| `runner.py` | Ô cuối: chạy 12 stage trong một Python process mới; exit code 3 nghĩa là hết ngân sách thời gian |
| `build.py` | Ghép các file trên cùng phần markdown thành notebook |
| `mock/make_mock.py` | Tạo dữ liệu tổng hợp và model ngẫu nhiên tí hon (BERT, Qwen2) |
| `mock/run_mock.py` | Chạy đúng các stage và runner trên dữ liệu mock (CPU) |

## Build notebook

```bash
python notebooks/archive/v3_src/build.py
```

Mặc định lệnh này ghi đè `notebooks/archive/climatecheck-2027-v3.ipynb`. Có thể truyền đường dẫn khác làm tham số.

## Mock-test

Cần một môi trường riêng có `torch` (bản CPU là đủ), `transformers>=4.56.2`, `sentencepiece`, `protobuf`, `faiss-cpu`, `pyarrow`, `ijson`, `pandas`, `lightgbm`, `scikit-learn`, `tqdm`. Kết quả ghi vào `outputs/mock_v3/`; thư mục này đã nằm trong `.gitignore`.

```bash
python notebooks/archive/v3_src/mock/make_mock.py outputs/mock_v3
# run_mock.py <root> <thư mục làm việc> <views> <TIME_BUDGET_HOURS> [RUN_EXPERIMENTS] [CACHE_IMPORT]
python notebooks/archive/v3_src/mock/run_mock.py outputs/mock_v3 work nllb600,llm_kw 1.0
```

Các kịch bản đã chạy (ngày 11-12-2026, đều qua):

| Kịch bản | Lệnh |
|---|---|
| Chạy đủ, 12 thí nghiệm | `run_mock.py outputs/mock_v3 work nllb600,llm_kw 1.0` |
| Chạy lại trên cache (không shard nào bị chấm lại) | chạy lại đúng lệnh trên |
| Hết ngân sách thời gian | `run_mock.py outputs/mock_v3 work_budget nllb600 0.0001` |
| Phiên 2 dùng cache của phiên 1 | `run_mock.py outputs/mock_v3 work_s2 nllb600 1.0 '["rrf_v2_qwen", "ltr_ft"]' <đường dẫn tuyệt đối>/outputs/mock_v3/work/cc27-cache` |

Mock thay đúng một thứ so với notebook thật: bước dịch NLLB được thay bằng cache dịch giữ nguyên claim. `run_mock.py` cũng ghi đè một số dòng cấu hình bằng regex (đường dẫn, kích thước pool, `LOCAL_MODELS`). Vì vậy nếu đổi tên các biến trong `01_config.py`, phải cập nhật `overrides` trong `run_mock.py`.
