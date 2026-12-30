# Rà soát repo trước khi công khai

Ngày 2026-12-27. Chỉ đọc tại máy; chưa sửa, commit hay đẩy gì. Tài liệu này là ghi chú nội bộ, không nên đưa vào bản công khai.

**Kết luận:** không tìm thấy khóa bí mật, và dữ liệu cuộc thi không phải loại bị hạn chế. Chưa nên công khai ngay: còn 4 việc phải làm và 2 việc cần người dùng quyết.

## Phạm vi và cách kiểm

| Phần | Đã kiểm |
|---|---|
| Cây làm việc | 333 tệp: 302 tệp đang theo dõi và 31 tệp chưa commit |
| Lịch sử git | 19 commit trên mọi nhánh, 148 phiên bản tệp cũ |
| Lớp lồng bên trong | tệp zip, khối base64 và gzip trong notebook và JSON |
| Khóa | Hugging Face, OpenAI, Anthropic, GitHub, AWS, Google, Kaggle, Slack, JWT, private key, phép gán kiểu `token = "..."` |
| Nội dung cuộc thi | đối chiếu nguyên văn 1.912 claim và 7.360 abstract |
| Bản sao sạch | chỉ gồm tệp sẽ công khai, chạy lại ở thư mục khác |

Máy quét đã được thử bằng khóa giả, kể cả khóa giấu trong zip và base64, và bắt được. Nó không bắt được khóa có dạng lạ, hoặc khóa trong khối base64 bị ngắt dòng.

## Không có vấn đề

- **Khóa bí mật:** 0 chỗ trong cây làm việc, 0 chỗ trong lịch sử. Khóa API của `scripts/llm_gate/fpt_llm.py` đọc từ biến môi trường.
- **Dữ liệu thô:** `data/raw`, `outputs/` và mọi `.parquet` đều bị `.gitignore` chặn, không có trong lịch sử.
- **Quyền dữ liệu:** [ClimateCheck-CL](https://huggingface.co/datasets/rabuahmad/climatecheck-cl) tải tự do, giấy phép CC BY-NC 4.0; [corpus](https://huggingface.co/datasets/rabuahmad/climatecheck_publications_corpus) là Apache-2.0 (đọc 2026-12-27). Được chia sẻ lại bản phái sinh nếu ghi nguồn, ghi rõ đã sửa đổi và phi thương mại.
- **Abstract:** không có abstract nào chép nguyên văn. Có 2 claim train nguyên văn trong output của notebook EDA cũ.
- **Luật claim tiếng Anh:** không thấy mã nào tải ClimateCheck bản tiếng Anh hay Climate-FEVER. Hai tên này chỉ xuất hiện trong tài liệu khảo cứu và trích dẫn.
- **Liên kết trong Markdown:** 0 liên kết hỏng trong bản sao sạch.

## Phải làm trước khi công khai

1. **Commit mã đang thiếu.** 31 tệp chưa commit, gồm notebook 13–16 và mã của chúng. 13 tệp đang theo dõi có thay đổi chưa commit, gồm `PROGRESS.md`.
2. **Thêm giấy phép.** Repo chưa có `LICENSE`, nên người khác chưa có quyền dùng lại mã. Cần hai phần:
   - Mã: chọn một giấy phép mở, ví dụ MIT hoặc Apache-2.0.
   - Dữ liệu phái sinh: ghi CC BY-NC 4.0 và nguồn ClimateCheck-CL. Gồm `claims_ar_mt2.json`, `claims_de_mt2.json`, `t2_q9.json`, `llm_gate_pairs.json` trong `src/climatecheck/rerank/data/`, các tệp cùng nguồn trong `docs/paper/data/`, và **notebook 08–16 vì chúng nhúng bản dịch claim**.
   - Kèm bảng giấy phép mô hình. Ít nhất `jina-embeddings-v5-text-small` là CC BY-NC 4.0; các mô hình khác cần đối chiếu trang gốc, nhất là NLLB.
3. **Đưa mã phụ trợ vào repo.** 14 script trong `scripts/llm_gate`, `scripts/paper` và `scripts/rerank_trial` cần tệp nằm trong `outputs/ceiling`, thư mục bị git bỏ qua. Quan trọng nhất là `outputs/ceiling/retrans/common.py` (306 dòng), dùng cho các số liệu Task 2 tại máy như `KC2`. Người tải repo về sẽ không chạy lại được. Tệp này chứa đường dẫn tuyệt đối của máy, phải đổi sang đường dẫn tương đối khi chép.
4. **Cập nhật `README.md`.** Tệp này còn ghi "chín notebook" và chưa nói hệ thống đã nộp là gì. Cần thêm: cấu hình nộp `final_full`, thứ tự notebook, `PHIEN = "F"` (cần output phiên D), Input cần gắn, thời gian chạy, và cách kiểm số. Ban tổ chức sẽ đọc tệp này đầu tiên.

## Cần người dùng quyết

### A. Tài khoản Kaggle: tài liệu trong repo nói ngược nhau

- `CLAUDE.md` ghi sáu tài khoản ứng với sáu cộng tác viên.
- `docs/experiments/ablation_plan.md` dòng 10 ghi người dùng xác nhận ngày 2026-12-10 rằng cả sáu tài khoản do một người điều khiển. Dòng đó cũng ghi rằng điều khoản Kaggle cấm việc này, nên kế hoạch chỉ dùng một tài khoản.
- `PROGRESS.md` ghi các lượt chạy sau đó trên ít nhất ba tài khoản, có cả các lượt chạy song song.

Nếu chỉ có một người điều khiển thì các lượt đó có thể vi phạm điều khoản, và việc công khai sẽ cho thấy điều này. Xóa các dòng đó không giải quyết được gốc vấn đề. Nên làm:

- Xác định đúng thực tế: ai sở hữu và ai chạy từng tài khoản, rồi sửa tài liệu sai cho khớp.
- Từ nay chỉ chạy trên tài khoản của chính người chạy.
- Nếu thật sự là một người, đọc lại điều khoản Kaggle và cân nhắc hỏi Kaggle trước khi công khai.

### B. Danh tính trong repo

| Thông tin | Ở đâu | Mức |
|---|---|---|
| Họ tên và email trường | mọi commit của tác giả | Bình thường nếu công khai dưới tên thật. Muốn bỏ thì phải viết lại lịch sử |
| Bốn tên tài khoản Kaggle và một tên trong đường dẫn Input | `PROGRESS.md`, notebook `ClimateCheck2027_V3_1_LAERV.ipynb`, lịch sử git | Một tên trùng phần đầu email cá nhân |
| Tên người dùng Windows | output và một ô mã của notebook EDA cũ | Thấp |

Link nộp cho ban tổ chức được phép mang tên thật. Paper phản biện **ẩn danh hai chiều**, nên cần thêm một bản không có lịch sử git, tên tác giả và tên tài khoản. Không dùng chung link với bản nộp.

## Nên làm, không bắt buộc

- **Điểm của đội khác:** `PROGRESS.md` ghi mã bài nộp và điểm của ba bài khác, kèm nhận xét rằng hai bài gần như chắc chắn nộp cùng một thứ hạng cho hai ngôn ngữ. Bảng xếp hạng là công khai, nhưng nên bỏ nhận xét đó hoặc viết trung tính.
- **Bản handoff bị trùng:** `docs/handoff/2026-12-10/original/` chứa cả tệp zip lẫn thư mục đã giải nén. Có thể bỏ zip.
- **Notebook EDA cũ:** còn một ô báo lỗi và đường dẫn máy. Có thể xóa output.
- **Ghi chú làm việc nội bộ:** `CLAUDE.md` và các đoạn nói về phiên Claude không gây hại. Paper vẫn cần ghi rõ bản dịch claim do Claude tạo.

## Thời điểm

Hạn nộp hệ thống và link mã là 2027-01-04, trang không ghi múi giờ. Công khai sớm thì đội khác đọc được phương pháp trước hạn; công khai sát giờ thì dễ trễ. Đề xuất: chuẩn bị xong trước 2027-01-02, công khai ngày 2027-01-03, rồi mở link bằng cửa sổ ẩn danh để kiểm tra.

## Chưa kiểm được

- ~~Repo riêng tư hay công khai~~: người dùng xác nhận ngày 2026-12-27 là **đã công khai**. Nội dung ở mục A và B đang xem được công khai. Người dùng quyết định không sửa phần tài khoản Kaggle.
- Kernel Kaggle nào đang công khai. Ghi chú dự án có nhắc một kernel 08 công khai.
- Giấy phép của từng mô hình, ngoài những gì repo đã ghi.
- Chạy lại toàn bộ hệ thống trên Kaggle từ bản sao sạch.

## Kết quả thử bản sao sạch

| Phép thử | Kết quả |
|---|---|
| `scripts/build_notebooks.py --check` | Đạt: notebook khớp mã trong `src/` |
| `tests/mock/make_mock.py` | Đạt |
| `tests/mock/run_notebooks.py … full` (chín notebook chính, dữ liệu giả) | Lần đầu: 00–07 đạt, 08 dừng vì `make_mock.py` thiếu mã ngôn ngữ NLLB. Đã sửa bộ thử, chạy lại 08: đạt (`MOCK ĐẠT`) |
