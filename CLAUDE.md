# Quy tắc làm việc của dự án

## Ngôn ngữ

- Ưu tiên viết bằng tiếng Việt trong các tệp Markdown (`.md`) và phần nội dung Markdown của notebook (`.ipynb`) để tài liệu dễ đọc.
- Giữ nguyên tên biến, hàm, thư viện, API, lệnh và thuật ngữ kỹ thuật khi cần để mã nguồn và hướng dẫn sử dụng chính xác.
- Giữ nguyên ngôn ngữ gốc cho trích dẫn, tên riêng và nội dung theo yêu cầu của nguồn hoặc định dạng đầu ra.

## Hạ tầng chạy

- Hệ thống sử dụng Kaggle để chạy notebook và các tác vụ tính toán.
- Có sáu tài khoản Kaggle riêng, tương ứng với sáu cộng tác viên, để chạy các tác vụ song song.

## Theo dõi tiến trình và kết quả

- Dùng `PROGRESS.md` làm nhật ký tiến trình và kết quả chính thức của dự án.
- Sau mỗi lần có kết quả submission hoặc khi người dùng báo kết quả, thêm một mục mới có ngày ghi nhận; không ghi đè các mục cũ.
- Mỗi mục cần ghi nguồn kết quả (submission hay người dùng báo), phương pháp thí nghiệm, các thay đổi so với lần chạy liên quan trước đó, và chỉ số/kết quả nhận được nếu có.
- Mô tả phương pháp đủ để lần chạy có thể được hiểu và so sánh lại: dữ liệu và phiên bản, cách chia tập hoặc validation, tiền xử lý, mô hình, cấu hình huấn luyện/suy luận và seed nếu có.
- Ghi rõ những chi tiết chưa biết thay vì tự suy đoán; có thể thêm nhận xét và bước tiếp theo khi đã có căn cứ.

## Ngữ cảnh dự án và mốc đối chứng

- Ngữ cảnh lịch sử (cuộc thi, dữ liệu, lịch sử submission, kiến trúc đề xuất, checklist nghiệm thu) nằm ở `docs/handoff/2026-12-10/HANDOFF_CONTEXT.md`. Đọc file này khi cần bối cảnh, và đối chiếu với repo trước khi tin các số liệu trong đó.
- Giữ hai mốc đối chứng riêng, không ghi đè notebook hay artifact của chúng:
  - V2.0.0: submission 1093128, điểm 0.3720.
  - V2.1.0-baseline: submission 1094812, điểm 0.3742, notebook `notebooks/archive/climatecheck-2027.ipynb`.
- Mọi ablation chạy trên notebook riêng (`notebooks/archive/climatecheck-2027-ablation.ipynb`). Ghi rõ trạng thái của từng thay đổi: đề xuất / đã cài đặt / mock-test / đã kiểm chứng trên dữ liệu thật / đã nộp.
- Không dùng điểm Codabench để chọn tham số. Chọn trên dev; Codabench chỉ là đánh giá cuối.

## Thu thập tư liệu cho paper

- Làm song song với nghiên cứu, không đợi đến lúc viết. Đầu mối là `docs/paper/README.md`.
- Sau mỗi kết quả mới, ngoài `PROGRESS.md`: chép manifest vào `outputs/manifests/`, cập nhật `docs/paper/data/codabench.csv`, chạy `python scripts/paper/make_tables.py`, rồi cập nhật luận điểm trong `docs/paper/evidence.md` (gồm cả kết quả âm).
- Khi thêm mô hình hoặc phương pháp mới, thêm trích dẫn lấy từ nguồn gốc vào `docs/paper/references.bib`.
- Khi thiết kế thí nghiệm, kiểm tra nó có lấp được mục nào trong "Việc còn thiếu" của `docs/paper/evidence.md` không.
