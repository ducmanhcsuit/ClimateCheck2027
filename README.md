# ClimateCheck 2027

Hệ thống tham gia ClimateCheck 2027 trên Codabench.

## Bài toán

- **Task 1 — Abstract Retrieval:** nhận claim tiếng Đức hoặc tiếng Ả Rập Levantine và xếp hạng tối đa 10 abstract khoa học bằng tiếng Anh.
- **Task 2 — Claim Verification:** với các cặp claim–abstract, dự đoán `Supports`, `Refutes` hoặc `Not Enough Information`.
- Có thể tham gia một hoặc cả hai task, bằng một hoặc cả hai ngôn ngữ. Cấu hình ban đầu đặt `de` và `ar` để dễ bật/tắt từng ngôn ngữ.

## Hệ thống đã nộp

Cấu hình chính là `final_t2`, bản v5.23.0, RUN_ID `cc27-v5.23.0-E4-20261228T013313024274Z`.

1. **Truy hồi:** 16 nhánh (BM25, SPLADE, dense, ColBERT, đồ thị, truy vấn sinh) gộp thành pool `E4`.
2. **Xếp hạng (`mlft_full`):** học cách gộp điểm của các nhánh và cross-encoder, có MiniLM tinh chỉnh và bản dịch claim thứ hai.
3. **Gán nhãn:** hồi quy logistic trên điểm NLI, reranker, xác suất nhãn của Qwen3.6-27B và của DeBERTa-v3-large tinh chỉnh.

| | T1 AR | T1 DE | T2 AR | T2 DE |
|---|---|---|---|---|
| Train, OOF 5 fold | 0.4306 | 0.4614 | 0.5708 | 0.5825 |
| Test, Codabench | 0.4952 | 0.5386 | 0.5535 | 0.5717 |

T1 là trung bình của Recall@2, Recall@5, Recall@10 và B-Pref. T2 là end-to-end macro-F1. Cấu hình được chọn trên train; điểm Codabench không dùng để chọn tham số.

## Chạy lại

Mỗi notebook tự chứa mã, tải lên Kaggle là chạy, không cần clone repo.

1. Chạy notebook 00–06 theo [hướng dẫn chạy](docs/experiments/v5_notebooks.md), trên GPU T4 x2 hoặc CPU tùy bước.
2. Chạy [`08_rerank_verify_submit`](notebooks/08_rerank_verify_submit.ipynb) với `PHIEN = "D"`, khoảng 2,5–3 giờ khi có đủ cache.
3. Chạy [`17_exp_t2_llm_large`](notebooks/17_exp_t2_llm_large.ipynb) và [`18_exp_t2_nli_large`](notebooks/18_exp_t2_nli_large.ipynb) để có điểm nhãn của Qwen3.6-27B (khoảng 5,2 giờ) và DeBERTa-v3-large.
4. Chạy [`21_exp_final_t2`](notebooks/21_exp_final_t2.ipynb), gắn output của 00–06, của 08 phiên D, của 17 và 18; khoảng 2,6 giờ.
5. Kiểm tra log cuối có dòng `QUY TẮC HỢP LỆ, mốc final_full: KHỚP`. ZIP để nộp là `exp_E4_final_t2.zip`.

Điều cần biết trước khi chạy lại:

- Thời gian trên tính với cache điểm của các lượt trước (output V4.4 và 08 v5.6.0), không nằm trong repo. Không có cache thì phải chấm lại từ đầu, lâu hơn nhiều; **chưa thử chạy lại toàn bộ từ đầu**.
- Bản dịch claim do Claude tạo và xác suất nhãn do Qwen3.5-9B chấm ngoài Kaggle đã đi kèm trong `src/climatecheck/rerank/data/`.
- Điểm nhãn của notebook 17 và 18 không nằm trong repo, phải lấy từ output của hai notebook đó.
- Notebook 09–16, 19 và 20 là thí nghiệm cho paper, không thuộc hệ thống đã nộp.

Xem thêm [pipeline](PIPELINE.md), [danh sách notebook](notebooks/README.md) và nhật ký kết quả [`PROGRESS.md`](PROGRESS.md).

## Cấu trúc

```text
notebooks/00…08_*.ipynb  Chín notebook của pipeline (sinh tự động, không sửa tay)
notebooks/09…21_*.ipynb  Mười ba notebook thí nghiệm; 17, 18 và 21 thuộc hệ thống đã nộp (sinh tự động)
notebooks/archive/       Notebook và mã nguồn V2–V4, giữ nguyên làm mốc
src/climatecheck/
  common/                Cấu hình, dữ liệu dùng chung, hợp đồng Parquet, encoder, LLM
  preprocessing/         Notebook 00
  retrieval/             Notebook 01–05
  fusion/                Notebook 06 (fuse) và 07 (agent)
  rerank/                Notebook 08–21: rerank, gán nhãn và các thí nghiệm
  pipeline/              Profiler
scripts/build_notebooks.py   Sinh notebook từ src/
scripts/package_vectors.py   Đóng gói vector corpus có sẵn thành Kaggle Dataset
scripts/paper/           Bảng và phân tích cho paper
scripts/llm_gate/, rerank_trial/, dense_trial/, pool_recall/   Phép thử tại máy
scripts/pool_a/          Mã dùng chung của các phép thử tại máy
tests/mock/              Chạy thử notebook trên CPU bằng dữ liệu giả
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

## Giấy phép

Mã nguồn: [MIT](LICENSE). Dữ liệu phái sinh từ ClimateCheck-CL và phần dữ liệu nhúng trong notebook: CC BY-NC 4.0, xem [`DATA_LICENSE.md`](DATA_LICENSE.md), gồm cả giấy phép của các mô hình.
