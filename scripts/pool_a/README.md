# Hạ tầng của các phép thử tại máy trên pool A

- `common.py`: bảng feature, metric Task 1, bootstrap theo claim, prior và ranker. Các script trong `scripts/llm_gate/` và `scripts/rerank_trial/` nạp tệp này.
- `steps/`: mã đã dùng một lần để dịch lại claim và dựng lại feature theo bản dịch, giữ làm bằng chứng cách làm. Chỉ đổi đường dẫn tuyệt đối thành tương đối; chưa chạy lại từ đầu sau khi đổi.

## Dữ liệu cần có (không nằm trong git)

| Đường dẫn | Lấy từ đâu |
|---|---|
| `data/raw/claims/` | [ClimateCheck-CL](https://huggingface.co/datasets/rabuahmad/climatecheck-cl) |
| `outputs/results (1)/` | output notebook V3, phiên 3 |
| `outputs/v5_local/` | output notebook 00–03 |
| `outputs/submissions-<RUN_ID>/` | gói kết quả của notebook 08 |
| `outputs/ceiling/bundle/` | `python scripts/pool_a/steps/bundle/prep.py outputs/ceiling` |

`common.py` tự dựng cache trong `outputs/ceiling/retrans/cache/` ở lần chạy đầu.

## Chạy lại `steps/retrans` (AR) và `steps/retrans_de` (DE)

Các script này đọc và ghi ngay tại thư mục của chúng:

1. Chép `steps/<tên>/` vào `outputs/ceiling/<tên>/`.
2. Tạo `cfg.json` ở đó: `{"INPUT_ROOT": "<repo>/outputs/v5_local", "WORK_DIR": "<repo>/outputs/ceiling/<tên>/work", "MAX_DEVICES": 1}`.
3. Chạy tại thư mục đó với `PYTHONPATH` trỏ tới `scripts/pool_a`.

`r1c_qwen.py` còn cần một thư viện tạm không được giữ lại; bước này không thuộc hệ thống đã nộp.
