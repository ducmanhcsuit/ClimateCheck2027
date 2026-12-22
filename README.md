# ClimateCheck 2027

Hệ thống tham gia ClimateCheck 2027 trên Codabench.

## Bài toán

- **Task 1 — Abstract Retrieval:** nhận claim tiếng Đức hoặc tiếng Ả Rập Levantine và xếp hạng tối đa 10 abstract khoa học bằng tiếng Anh.
- **Task 2 — Claim Verification:** với các cặp claim–abstract, dự đoán `Supports`, `Refutes` hoặc `Not Enough Information`.
- Có thể tham gia một hoặc cả hai task, bằng một hoặc cả hai ngôn ngữ. Cấu hình ban đầu đặt `de` và `ar` để dễ bật/tắt từng ngôn ngữ.

## Bắt đầu

1. Xem [pipeline](PIPELINE.md) để nắm các bước và [hướng dẫn chạy](docs/experiments/v5_notebooks.md) để biết gắn Input nào, chạy theo thứ tự nào.
2. Tải notebook trong [`notebooks/`](notebooks/README.md) lên Kaggle. Mỗi notebook tự chứa mã, không cần clone repo.
3. Kết quả và tiến trình ghi ở [`PROGRESS.md`](PROGRESS.md).

## Cấu trúc

```text
notebooks/00…08_*.ipynb  Chín notebook chạy trên Kaggle (sinh tự động, không sửa tay)
notebooks/archive/       Notebook và mã nguồn V2–V4, giữ nguyên làm mốc
src/climatecheck/
  common/                Cấu hình, dữ liệu dùng chung, hợp đồng Parquet, encoder, LLM
  preprocessing/         Notebook 00
  retrieval/             Notebook 01–05
  fusion/                Notebook 06 (fuse) và 07 (agent)
  rerank/                Notebook 08: phần rerank và gán nhãn của V4.4.1
  pipeline/              Profiler
scripts/build_notebooks.py   Sinh notebook từ src/
scripts/package_vectors.py   Đóng gói vector corpus có sẵn thành Kaggle Dataset
scripts/paper/, dense_trial/, pool_recall/   Phân tích cho paper và các phép thử trước
tests/mock/              Chạy thử cả 9 notebook trên CPU bằng dữ liệu giả
docs/                    Thể lệ, hướng dẫn, nghiên cứu, tư liệu paper
data/, outputs/          Dữ liệu và kết quả chạy cục bộ (không commit)
```

## Kiểm thử

```bash
python tests/mock/make_mock.py outputs/mock_v5
python tests/mock/run_notebooks.py outputs/mock_v5 full
```

## Ràng buộc cần giữ

- Chỉ dùng claim tiếng Đức hoặc tiếng Ả Rập làm đầu vào. Không dùng claim tiếng Anh gốc và không dò ngược về claim tiếng Anh.
- Task 1 trả tối đa 10 abstract liên quan cho mỗi claim; Task 2 cần dự đoán một trong ba nhãn nêu trên.
- Phải công khai mã nguồn đã nộp và gửi liên kết mã nguồn theo hạn của shared task.
- Đối chiếu định dạng file nộp với tab **Get Started/Files** của Codabench trước khi nộp.

Xem `docs/competition.md` để biết các nguồn dữ liệu và mốc thời gian đã ghi nhận.

## Tài liệu kế hoạch ban đầu

[`docs/pipeline/2027/execution_plan.md`](docs/pipeline/2027/execution_plan.md) và [`configs/pipeline_2027.yaml`](configs/pipeline_2027.yaml) là kế hoạch stage trước V2, giữ làm lịch sử. Notebook V5 không đọc các tệp cấu hình này; cấu hình nằm ở ô `CONFIG` của từng notebook.
