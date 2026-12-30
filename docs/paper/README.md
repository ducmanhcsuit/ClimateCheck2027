# Tư liệu cho system paper ClimateCheck 2027

Thư mục này gom tư liệu viết paper song song với nghiên cứu. `PROGRESS.md` vẫn là nhật ký chính thức; ở đây chỉ giữ phần đã chắt lọc cho paper.

| File | Nội dung | Cách cập nhật |
|---|---|---|
| [evidence.md](evidence.md) | Luận điểm, bằng chứng, mức độ chắc chắn, việc còn thiếu | Sửa tay sau mỗi kết quả |
| [tables.md](tables.md) | Mọi bảng số, CI ghép cặp, chi phí, phiên bản mô hình | Sinh tự động, không sửa tay |
| [analysis_poolA.md](analysis_poolA.md) | Ablation prior, CI Task 2, phân tích lỗi trên pool A | Sinh tự động bởi `scripts/paper/analyze_errors.py`. |
| [analysis_poolB.md](analysis_poolB.md) | Như trên, pool B (v4.3) | Sinh tự động bởi cùng script |
| [analysis_poolJ.md](analysis_poolJ.md) | Như trên, pool jina (v4.4), chưa có `v4_ens_llm` và ablation prior | Sinh tự động bởi cùng script |
| [analysis_poolV44.md](analysis_poolV44.md) | Như trên, pool `V44` của V5 (cùng 6 nhánh với v4.4), có `v4_ens_llm` và qwenft | Sinh tự động bởi cùng script |
| [analysis_poolE4.md](analysis_poolE4.md) | Như trên, pool `E4` của V5 (16 nhánh), không có qwenft | Sinh tự động bởi cùng script |
| [analysis_poolE4_final.md](analysis_poolE4_final.md) | Như trên, cấu hình `final` (cấu hình chính tới 2026-12-27) trên pool `E4` (v5.10.0) | Sinh bởi cùng script, thêm tham số `final` |
| [data/codabench.csv](data/codabench.csv) | Điểm test của từng submission | Thêm dòng khi có điểm mới |
| [data/blind_ratings.csv](data/blind_ratings.csv) | 420 lượt chấm mù bằng LLM cho cặp có nhãn và chưa nhãn (L23) | Đọc bằng `scripts/paper/blind_ratings.py` |
| [data/llm_gate_ratings.csv](data/llm_gate_ratings.csv) | 400 cặp hạng 11–30 do Claude Opus 5.6 chấm mù, thang 0–9 (L28) | Tạo và chấm bằng `scripts/llm_gate/` |
| [data/judged_bias_ratings.csv](data/judged_bias_ratings.csv) | 680 cặp do Claude Opus 5.6 chấm mù: abstract chưa nhãn mà MiniLM và Qwen xếp trái ngược, kèm gold để kiểm soát (L32, V20) | Rút mẫu và phân tích bằng `scripts/judged_bias/` |
| [data/llm_gate_ratings_qwen35_9b.csv](data/llm_gate_ratings_qwen35_9b.csv) | Cùng 400 cặp do Qwen3.5-9B 4-bit chấm: kỳ vọng 0–9 và chữ số xác suất cao nhất (L28) | `scripts/llm_gate/local_llm.py` |
| [data/translation_reading.csv](data/translation_reading.csv) | 40 claim đọc để phân loại lỗi dịch (L25) | Đọc bằng `scripts/paper/translation_gap.py` |
| [data/ar_translations_claude.json](data/ar_translations_claude.json) | 780 claim AR train do Claude Opus 5.6 dịch sang tiếng Anh (L26) | Không sửa: đã khóa sha256 trước khi đo. Bản notebook 08 dùng, gồm cả 176 claim test, ở `src/climatecheck/rerank/data/claims_ar_mt2.json` |
| [references.bib](references.bib) | 38 trích dẫn, metadata tải từ nguồn gốc | Thêm khi dùng mô hình/phương pháp mới |

Số của L22, L23 và L25 do `scripts/paper/ceiling.py`, `blind_ratings.py` và `translation_gap.py` in ra (chạy bằng `py -3.14`, không ghi file).

## Yêu cầu chính thức

Đọc ngày 2026-12-19 từ [trang task](https://nfdi4ds.github.io/nslp-sdp-2027/docs/climatecheck_shared_task.html), [hướng dẫn nộp bài](https://nfdi4ds.github.io/nslp-sdp-2027/docs/submission.html) và [mốc thời gian](https://nfdi4ds.github.io/nslp-sdp-2027/docs/dates.html).

| Mục | Yêu cầu |
|---|---|
| Nộp hệ thống và link mã nguồn | 04-01-2027 (trang không ghi múi giờ). Không công khai mã thì không được xếp hạng |
| Bài được tính | Bảng xếp hạng chỉ giữ bài nộp cuối (`Force_Last`, đọc 2026-12-22), nên bài chính phải nộp sau cùng |
| Gold dùng để xếp hạng | **Chưa rõ** (đọc 2026-12-22): trang task ghi gold mở rộng có nhãn tự động, Codabench ghi gold hiện có. Xem V7 |
| Nộp paper | 11-01-2027, 23:59 UTC−12, tức 18:59 ngày 12-01 giờ Việt Nam |
| Báo kết quả / camera-ready | 08-02-2027 / 16-02-2027 |
| Workshop | 11-05-2027 (TBC), Dublin. Ít nhất một tác giả phải đăng ký và trình bày trực tiếp |
| Độ dài | Bài dài 5–8 trang; bài ngắn 3–4 trang. Không tính tài liệu tham khảo và phụ lục (tối đa 2 trang) |
| Định dạng | PDF, `\documentclass[sigconf, review]{acmart}` |
| Phản biện | **Ẩn danh hai chiều**, nộp qua [OpenReview](https://openreview.net/group?id=ACM.org/TheWebConf/2027/Workshop/NSLP-SDP) |
| Nội dung bắt buộc | Phải bàn về hạn chế và rủi ro (thiên lệch tiếng Anh, giấy phép, chi phí tính toán…) |
| Paper có bắt buộc không | Không, nhưng ban tổ chức khuyến khích |

## Dàn ý dự kiến (bài dài)

Góc chính đề xuất: **học cách gộp điểm của nhiều mô hình có sẵn, trên phần cứng nhỏ (2×T4), hiệu quả hơn RRF; và phân tích xem mức tăng đến từ đâu.** Đây là đề xuất, chưa chốt.

| Mục | Nội dung | Nguồn | Trạng thái |
|---|---|---|---|
| 1. Introduction | Claim AR/DE, bằng chứng tiếng Anh; đóng góp | `evidence.md` L1, L5, L6, L8 | Chờ chốt hệ thống cuối |
| 2. Related work | ClimateCheck 2025/2026, truy hồi xuyên ngữ, SciFact-Open | `docs/research/2026-12-11/`, `docs/research/2026-12-16/` | Đủ tư liệu |
| 3. Task và dữ liệu | Claim, nhãn, corpus, metric | `tables.md` T1 | Đủ số |
| 4. Hệ thống | Dịch, truy hồi, scorer, LTR, prior, gán nhãn | `PIPELINE.md`, `docs/experiments/v4_notebook.md` | Đủ; còn chờ kết quả pool 5 nhánh của V5 |
| 5. Thiết lập | 5 fold theo claim, bootstrap, phiên bản mô hình | `tables.md` T4, T6 | Đủ |
| 6. Kết quả và ablation | Test, OOF, CI, recall so với T1 | `tables.md` T2–T5, `analysis_poolB.md` và `analysis_poolA.md` mục P1–P4 | Đủ OOF trên pool A và B, có test của `v4_ens_llm` và bản bỏ prior. Pool jina: có OOF (`analysis_poolJ.md`), chưa có test và ablation prior |
| 7. Phân tích lỗi | Theo nhãn, AR so với DE, nhãn thiếu, ví dụ | `analysis_poolE4_final.md` P5–P7 (hệ thống cuối), `analysis_poolA.md` P3; `evidence.md` L10–L12, L22–L25 | Có số cho `final` và pool A; ví dụ chưa được người đọc xác nhận (V3) |
| 8. Hạn chế và đạo đức | Thiên lệch pool, quy trình chọn cấu hình, chi phí | `evidence.md`, mục "Phải công khai" | Đủ ý |

## Quy trình sau mỗi kết quả mới

1. Ghi `PROGRESS.md` như cũ.
2. Chép manifest vào `outputs/manifests/` (thư mục tải về hay bị ghi đè; manifest phiên 1 của v3 đã mất như vậy).
3. Thêm điểm vào `data/codabench.csv`; nếu là run mới thì thêm vào `RUNS` trong `scripts/paper/make_tables.py`.
4. Chạy `python scripts/paper/make_tables.py`. Script dừng nếu Task 1 khác trung bình bốn chỉ số con, hoặc điểm từng claim không khớp manifest.
5. Cập nhật `evidence.md`: luận điểm nào mạnh lên, yếu đi hoặc bị bác. Giữ cả kết quả âm.
