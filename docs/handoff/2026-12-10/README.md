# Handoff ngữ cảnh dự án — 2026-12-10

Bản sao nguyên văn của thư mục `ClimateCheck2027_Context_Handoff_Updated/` do người dùng cung cấp ngày 10-12-2026. Đây là ngữ cảnh lịch sử (tiếng Anh, giữ nguyên văn), không phải mô tả mã hiện tại. Mọi số liệu trong đó cần đối chiếu với repo, `PROGRESS.md` và trang chính thức trước khi dùng.

| File | Nội dung |
|---|---|
| [`HANDOFF_CONTEXT.md`](HANDOFF_CONTEXT.md) | Bản gốc `CLAUDE.md` của handoff, đổi tên để không bị nạp như file chỉ dẫn. Gồm: bối cảnh cuộc thi, ràng buộc dữ liệu, lịch sử submission, các thành phần baseline, kiến trúc đề xuất, thứ tự thí nghiệm E00–E08 và checklist nghiệm thu. |
| [`START_PROMPT.md`](START_PROMPT.md) | Prompt khởi đầu dùng cho buổi audit kỹ thuật. |
| [`Codabench_Submissions_2026-12-10.webp`](Codabench_Submissions_2026-12-10.webp) | Ảnh chụp 7 submission trên Codabench. Đã chép vào `PROGRESS.md` (mục 2026-12-10). |

File sơ đồ `ClimateCheck_2027_Proposed_Architecture.drawio` của handoff giống hệt từng byte với [`docs/pipeline/2027/ClimateCheck_2027_Proposed_Architecture.drawio`](../../pipeline/2027/ClimateCheck_2027_Proposed_Architecture.drawio), nên không chép thêm bản thứ hai.

Những điểm của handoff đã được áp dụng vào quy tắc dự án (xem `CLAUDE.md` ở gốc):

- Giữ V2.0.0 (submission 1093128) và V2.1.0-baseline (submission 1094812) làm hai mốc đối chứng riêng.
- Phân biệt rõ trạng thái: đề xuất, đã cài đặt, mock-test, đã kiểm chứng trên dữ liệu thật, đã nộp.
- Không dùng điểm Codabench để chọn tham số.
