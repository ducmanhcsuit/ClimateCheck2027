# Ghi chú cuộc thi

Nguồn chính: [ClimateCheck shared task — NSLP-SDP 2027](https://nfdi4ds.github.io/nslp-sdp-2027/docs/climatecheck_shared_task.html) · [Competition trên Codabench](https://www.codabench.org/competitions/18711/).

## Task và đánh giá

- **Task 1:** xếp hạng tối đa 10 abstract tiếng Anh theo mức liên quan đến claim đầu vào. Đánh giá bằng Recall@2, Recall@5, Recall@10 và B-Pref; thứ hạng dùng trung bình bốn chỉ số.
- **Task 2:** phân loại cặp claim–abstract thành `Supports`, `Refutes` hoặc `Not Enough Information`. Thứ hạng dùng end-to-end macro-F1; cặp đúng nhưng không được truy hồi tính là `Not Enough Information`.
- Điểm tiếng Ả Rập và tiếng Đức được tính, xếp hạng riêng. Có thể đăng ký Task 1 hoặc cả pipeline hai task.

## Dữ liệu

- Claims Đức/Ả Rập Levantine: [rabuahmad/climatecheck-cl](https://huggingface.co/datasets/rabuahmad/climatecheck-cl).
- Corpus bài báo tiếng Anh: [rabuahmad/climatecheck_publications_corpus](https://huggingface.co/datasets/rabuahmad/climatecheck_publications_corpus) (394,269 abstracts, khoảng 894 MB theo trang dữ liệu).
- Dữ liệu huấn luyện có claims, abstracts và nhãn. Tập test giữ claims; nhãn được dùng phía Codabench để chấm.

## Quy tắc và mốc thời gian

- Không dùng claim tiếng Anh gốc làm đầu vào hoặc ánh xạ claim đã dịch ngược về claim tiếng Anh.
- Bắt buộc công khai mã nguồn hệ thống đã nộp và gửi liên kết trước hạn system submission.
- Mốc ghi trên trang task: mở dữ liệu/testing 01-12-2026; hạn nộp hệ thống 04-01-2027; hạn bài workshop 11-01-2027.
- Trước khi nộp, kiểm tra lại lịch, thể lệ, quota và schema output trên Codabench vì ban tổ chức có thể cập nhật.

## Ghi lại cho từng lần chạy

Trong `docs/experiments/`, ghi mã nguồn/commit, dữ liệu và phiên bản, model, ngôn ngữ, cấu hình truy hồi, cách tạo nhãn, metric cục bộ và các tài nguyên ngoài đã dùng. Không lưu claim tiếng Anh để làm cầu nối với claim Đức/Ả Rập.
