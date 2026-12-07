# ClimateCheck 2027

Khung dự án để phát triển và chuẩn bị hệ thống tham gia ClimateCheck 2027 trên Codabench.

## Bài toán

- **Task 1 — Abstract Retrieval:** nhận claim tiếng Đức hoặc tiếng Ả Rập Levantine và xếp hạng tối đa 10 abstract khoa học bằng tiếng Anh.
- **Task 2 — Claim Verification:** với các cặp claim–abstract, dự đoán `Supports`, `Refutes` hoặc `Not Enough Information`.
- Có thể tham gia một hoặc cả hai task, bằng một hoặc cả hai ngôn ngữ. Cấu hình ban đầu đặt `de` và `ar` để dễ bật/tắt từng ngôn ngữ.

## Bắt đầu

1. Đọc [ghi chú cuộc thi](docs/competition.md) và đối chiếu định dạng đầu ra với tab **Get Started/Files** của Codabench trước khi nộp.
2. Đặt dữ liệu đã tải trong `data/raw/`. Dữ liệu lớn và đầu ra chạy không được đưa vào Git.
3. Chỉnh `configs/default.yaml` theo ngôn ngữ, task và đường dẫn dữ liệu của nhóm.
4. Phát triển phần đọc dữ liệu, truy hồi, xác minh và đóng gói trong `src/climatecheck/`.

## Cấu trúc

```text
configs/                 Cấu hình chạy
data/raw/                Dữ liệu tải từ nguồn chính thức (không commit)
data/interim/            Dữ liệu trung gian
data/processed/          Dữ liệu đã chuẩn hóa
docs/                    Thể lệ, quy trình và ghi chú thực nghiệm
notebooks/               Thử nghiệm tương tác
outputs/                 Kết quả chạy cục bộ (không commit)
scripts/                 Điểm vào cho tải/chuẩn bị/chạy hệ thống
src/climatecheck/data/   Đọc và chuẩn hóa dữ liệu
src/climatecheck/retrieval/      Task 1
src/climatecheck/verification/   Task 2
src/climatecheck/submission/     Xuất gói nộp Codabench
```

## Ràng buộc cần giữ

- Chỉ dùng claim tiếng Đức hoặc tiếng Ả Rập làm đầu vào. Không dùng claim tiếng Anh gốc và không dò ngược về claim tiếng Anh.
- Task 1 trả tối đa 10 abstract liên quan cho mỗi claim; Task 2 cần dự đoán một trong ba nhãn nêu trên.
- Phải công khai mã nguồn đã nộp và gửi liên kết mã nguồn theo hạn của shared task.
- Chưa ghi cứng định dạng file nộp vào scaffold này: hãy xác nhận schema mới nhất trực tiếp trên Codabench.

Xem `docs/competition.md` để biết các nguồn dữ liệu và mốc thời gian đã ghi nhận.
