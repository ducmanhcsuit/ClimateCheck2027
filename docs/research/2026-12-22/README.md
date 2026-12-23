# Nghiên cứu 2026-12-22: đã chạm trần chưa, vì sao trượt, sửa thế nào

- **Phạm vi:** cấu hình chính `v4_ens_br_llm` trên pool `E4` (v5.2.0). Đo OOF trên 658 claim có ít nhất một abstract Supports hoặc Refutes (viết tắt S/R). Đây là phân tích offline, không phải submission.
- **Nguồn:** ba subagent phân tích độc lập, ba lượt chấm mù bằng LLM, trang luật và bảng xếp hạng công khai đọc ngày 2026-12-22. Các số chính đã được tính lại lần hai; phần nào chưa thì ghi rõ ở cuối từng file chi tiết.
- **Ký hiệu:** T1 là Task1-Score. TB là trung bình AR và DE. CI là 95% trừ khi ghi khác, bootstrap theo claim.

| File | Nội dung |
|---|---|
| [01_tran_diem.md](01_tran_diem.md) | So với bảng xếp hạng, trần từng tầng, nhãn thiếu, mức bão hòa |
| [02_ngoai_pool.md](02_ngoai_pool.md) | 532 cặp ngoài pool, lỗi dịch, các cách thêm ứng viên |
| [03_rerank.md](03_rerank.md) | Vì sao cặp trong pool không lên top 10, các cách rerank đã thử |
| [04_dich_lai_ar.md](04_dich_lai_ar.md) | Bổ sung 2026-12-23: dịch lại claim AR, đo recall và T1 |

> **Cập nhật 2026-12-23:** đã dịch lại claim AR và đo trên pool A. T1 AR tăng 0.0147 khi thay bản dịch, 0.0191 khi giữ cả hai bản. Cấu hình "thay" không đạt ngưỡng đặt trước vì DE giảm 0.0048; cấu hình "thêm" đáng thử trên `E4`. Chi tiết: [04_dich_lai_ar.md](04_dich_lai_ar.md).

## 1. Kết luận

**Chưa chạm trần, nhưng hướng cải tiến đang đi thì đã gần cạn.**

1. Trên test, bài đứng đầu bảng xếp hạng đạt T1 0.552 AR / 0.564 DE. Cấu hình chính của dự án đạt 0.457 / 0.519. Chỗ kém nhất là AR.
2. Từ v4-B (18-12) đến v5.1 (21-12), OOF AR tăng 0.024 nhưng test AR chỉ tăng 0.004. Thêm nhánh truy hồi hay feature cùng loại khó lấp được khoảng cách còn lại.
3. Điểm mất chủ yếu ở **xếp hạng**, không ở pool. Trong 3,700 cặp S/R (AR và DE cộng lại), 1,362 cặp đã vào pool nhưng nằm dưới hạng 10; 532 cặp nằm ngoài pool.
4. Đầu mối rõ nhất là **bản dịch claim Ả Rập**. 77% phần AR kém DE nằm ở một phần tư số claim có hai bản dịch tiếng Anh lệch nhau nhất.
5. Chưa cách rerank mới nào đạt ngưỡng nhận. Cách tốt nhất thêm +0.004 T1, đo trên pool A chứ chưa phải `E4`.

## 2. Nên làm gì, theo thứ tự

| # | Việc | Căn cứ | Lợi ích dự kiến | Chi phí |
|---|---|---|---|---|
| 1 | Nộp lại `exp_E4_v4_ens_br_llm.zip` **sau cùng** | Bảng xếp hạng chỉ giữ bài nộp cuối (`Force_Last`) và đang hiện 1145383 (`no_colbert`) | Trên bảng: T1 AR 0.4518 → 0.4574, T1 DE 0.5173 → 0.5193, T2 AR 0.5193 → 0.5239. T2 DE giảm 0.5418 → 0.5367, nhưng cấu hình được chọn theo OOF chứ không theo test | Vài phút |
| 2 | Hỏi ban tổ chức hai câu (mục 7) | Hai trang luật mâu thuẫn về gold dùng để xếp hạng. Hai bài trên bảng có điểm AR và DE giống hệt nhau | Nếu được dùng cả hai bản của claim: T1 test AR đạt ngay 0.519 | Một email |
| 3 | Thêm bản dịch AR tốt hơn bên cạnh bản NLLB, xác nhận trên `E4` | [04_dich_lai_ar.md](04_dich_lai_ar.md) | Đo trên pool A: T1 AR +0.0191 [+0.0113, +0.0269] (CI 90%). Chưa biết trên `E4` và test | Notebook 08 v5.3.0 đã sẵn sàng; chỉ cần chạy lại notebook này |
| 4 | Thử rerank hai lượt trên `E4` (mục 6) | Sát ngưỡng trên pool A | T1 TB khoảng +0.003 đến +0.004 | Một lượt notebook 08; thời gian chưa đo |
| 5 | Commit mã, chuẩn bị repo công khai | Không có mã công khai trước 04-01-2027 thì không được xếp hạng | Điều kiện bắt buộc | Không cần GPU |

**Nên dừng:**

- Agent tìm ứng viên, feature kNN claim, chấm điểm theo từng câu: đã đo, T1 không tăng.
- Mở rộng pool bằng nhánh cùng loại: từ `V44` sang `E4`, recall tăng 0.043 mà T1 không tăng nếu ranker không được thêm feature của các nhánh đó (L17, L19).

## 3. Trần điểm

**Trên test.** Bảng xếp hạng công khai, đọc ngày 2026-12-22:

| Bài | T1 AR | T1 DE | DE − AR |
|---|---:|---:|---:|
| Hạng 1 (1142546) | 0.5520 | 0.5637 | 0.012 |
| 1138379 | 0.5118 | 0.5118 | 0 |
| 1133011 | 0.5061 | 0.5061 | 0 |
| **Cấu hình chính (1139905)** | **0.4574** | **0.5193** | **0.062** |
| Đang hiện trên bảng: `no_colbert` (1145383) | 0.4518 | 0.5173 | 0.066 |

- Với cấu hình chính, dự án đứng thứ 4 ở AR và thứ 2 ở DE.
- Để tham chiếu, ban tổ chức chấm lại hai hệ thống tiếng Anh tốt nhất 2025 và 2026 theo cách tính năm nay: 0.596 và 0.584 (168 claim). Hai hệ thống này dùng claim tiếng Anh gốc, thứ năm nay bị cấm.
- Không biết các bài đứng trên dùng phương pháp gì.

**Trên OOF.** Nếu giữ nguyên truy hồi và xếp lại hoàn hảo:

| | AR | DE | TB |
|---|---:|---:|---:|
| Hiện tại | 0.408 | 0.436 | 0.422 |
| Xếp hoàn hảo trong top 30 hiện có | 0.711 | 0.764 | 0.738 |
| Xếp hoàn hảo trong cả pool | 0.856 | 0.893 | 0.874 |

**Đừng lấy 0.87 làm mục tiêu.** Mỗi claim train chỉ có tối đa 5 nhãn, nên 83% abstract trong top 10 chưa ai chấm và bị tính là sai. Khi chấm mù, chúng được đánh giá là có bằng chứng ở 70–86% trường hợp, ngang với chính các cặp gold S/R (80–85%). Tính cả phần thiếu nhãn này, một ranker nhận ra đúng mọi abstract liên quan cũng chỉ đạt khoảng 0.39–0.55 trên gold train, CI từ 0.13 đến 0.66. Khoảng này chứa cả mức hiện tại, nên **OOF không cho biết còn bao nhiêu dư địa**. Gold test dày hơn (10.8 nhãn mỗi claim so với 3.9), vì thế bảng xếp hạng là bằng chứng tốt hơn.

## 4. Các cặp ngoài recall

Có 532 cặp S/R không vào pool `E4` (303 AR, 229 DE):

| Nhóm | Số cặp | Ý nghĩa |
|---|---:|---|
| Ít nhất một nhánh đã tìm thấy ở hạng ≤ 600, rồi bước gộp loại | 328 (62%) | Truy hồi được, nhưng không đủ phiếu để vào 400 chỗ |
| jina tìm thấy ở hạng 601–2000 | 83 | Cần pool sâu hơn nhiều |
| Chỉ e5 hoặc BM25 tìm thấy ở hạng 601–2000 | 48 | Như trên |
| Sâu hơn 2000 ở cả ba | 73 | Gần như không bắt được |

**Vì sao trượt.** Đặc điểm chung là ít trùng từ với claim (0.38 so với 0.52 ở cặp trong pool). Đọc 40 cặp thì lý do hay gặp nhất là bằng chứng chỉ nằm ở một câu nền của abstract viết về chủ đề khác (13 cặp). Tiếp theo là dịch sai (6), suy luận gián tiếp (6), claim quá chung (5), nhãn đáng ngờ (5).

**Vì sao AR kém DE.** Hai ngôn ngữ dùng chung claim và nhãn, nên chênh lệch chỉ có thể đến từ câu chữ và cách mô hình đọc câu chữ đó:

| Độ giống giữa hai bản dịch tiếng Anh | T1 AR | T1 DE | DE − AR | S/R ngoài pool, AR / DE |
|---|---:|---:|---|---:|
| Thấp nhất (¼ số claim) | 0.299 | 0.387 | **+0.088 [+0.042, +0.135]** | 28% / 17% |
| Phần tư thứ hai | 0.411 | 0.445 | +0.034 [−0.006, +0.073] | 16% / 11% |
| Phần tư thứ ba | 0.440 | 0.423 | −0.016 [−0.045, +0.013] | 11% / 11% |
| Cao nhất | 0.480 | 0.489 | +0.009 [−0.011, +0.030] | 10% / 10% |

- Đọc 40 claim ngẫu nhiên trong nhóm thấp nhất: 10 bản dịch AR sai nghĩa hoặc sai thuật ngữ; 8 bản dịch đúng nhưng câu gốc AR đã khác câu gốc DE; 22 bản còn lại không có vấn đề và ở đó AR không kém DE.
- Ví dụ: `cc27_0090` "không còn kiểm soát được cháy rừng California" thành "Our hero can control the California fires". `cc27_0748` "núi băng trôi tan không làm nước biển dâng" thành "melting glaciers doesn't raise sea levels".
- Nhóm claim bị dịch lệch chiếm phần lớn chỗ AR kém DE, nhưng chỉ giải thích khoảng 7–10% trong 532 cặp ngoài pool.

**Lỗi xử lý tìm thấy thêm:** NLLB bỏ mất câu ở 98 trên 183 claim DE có từ hai câu (test: 24 trên 51), vì notebook 00 đưa cả claim vào một lượt dịch. AR gần như không bị (6 trên 173). Chưa thấy T1 giảm rõ vì lỗi này, nhưng sửa rất rẻ.

## 5. Bắt chúng bằng cách nào

Thêm 100 ứng viên mỗi claim vào `E4`, số cặp bắt được trong 532:

| Cách thêm | Bắt được |
|---|---:|
| 100 hạng jina kế tiếp (đối chứng) | 69 |
| Láng giềng của abstract đã tìm thấy | 73 |
| Abstract của claim tương tự (kNN) | 76 |
| 100 hạng fusion kế tiếp | 77 |
| Kết hợp láng giềng và kNN | 80 |
| Index thứ hai trên tiêu đề và 3 câu đầu | ~109 ± 6, ước lượng từ mẫu 2% corpus |

Chỉ index phần đầu abstract hơn đối chứng rõ rệt. Nhưng **bắt được chưa đủ**: hai cross-encoder MiniLM và BGE chỉ xếp khoảng 22 trong 109 cặp đó vào top 30. Kinh nghiệm cũ cũng vậy: 105 cặp trong số này từng nằm trong pool khác, và chỉ 7 cặp lên được top 10. Theo mô phỏng, một pool hoàn hảo thêm +0.012 T1 nếu các cặp mới xếp hạng như những cặp `E4` từng cứu được, và +0.065 nếu chúng xếp như các cặp đang có trong pool. Trường hợp đầu sát thực tế hơn.

## 6. Rerank

- **Ai chiếm chỗ:** abstract chưa có nhãn, 85–91% top 10 của những claim có cặp bị trượt. NEI chỉ chiếm khoảng 2%; bỏ hết NEI cũng chỉ thêm 0.017 T1.
- **Không phải lỗi gộp điểm:** ở cùng thứ hạng, 14 trong 17 tín hiệu hiện có gần như không phân biệt được cặp gold với abstract chưa nhãn (xác suất đúng 0.47–0.55, với 0.5 là đoán bừa). Đổi cách gộp sẽ không giúp; cần tín hiệu mới.

Đã thử trên pool A (mốc T1 0.3768 / 0.4110), ngưỡng nhận đặt trước là CI 90% của Δ TB nằm trên 0:

| Ý tưởng | Δ T1 TB [CI 90%] | Kết luận |
|---|---|---|
| Rerank hai lượt: thêm độ giống với top đầu của lượt một | +0.0021 [−0.0011, +0.0053]; gộp 10 seed +0.0043 [+0.0007, +0.0079] | Sát ngưỡng. Phép gộp 10 seed thêm sau khi thấy kết quả |
| kNN trên claim | +0.0003 [−0.0029, +0.0035] | Không |
| Chấm MiniLM theo từng câu | −0.0014 [−0.0052, +0.0025] | Không |
| Cộng tín hiệu vào hạng cuối (7 kiểu) | −0.0015 đến +0.0005 | Không |

## 7. Hai câu hỏi cho ban tổ chức

Trang task viết điểm cuối tính trên gold mở rộng có nhãn tự động. Tab Evaluation trên Codabench viết bảng xếp hạng chỉ dùng gold hiện có, nhãn tự động báo cáo riêng. Cả hai trang đọc lại ngày 2026-12-22 và vẫn mâu thuẫn. Nếu dùng gold mở rộng, OOF hiện tại không còn là thước đo đúng, và khi đó mới cần xét bản bỏ prior (L11 trong [evidence.md](../../paper/evidence.md)).

Câu thứ hai quan trọng cho AR. Hai bài 1138379 và 1133011 có cả 8 chỉ số AR và DE giống hệt nhau, tức là gần như chắc chắn nộp cùng một thứ hạng cho hai ngôn ngữ. Dự án đã quyết định không làm vậy; chỉ nên xét lại nếu ban tổ chức cho phép rõ ràng.

> Dear organisers,
>
> 1. The task page says the final scores will be computed on the extended gold data. The Codabench Evaluation tab says the leaderboard uses the existing gold annotations only, and that automatically evaluated abstracts are reported as additional scores. Which one decides the final ranking?
> 2. The Arabic and German test sets contain the same claims under the same claim_id. May a system use both versions of a claim when predicting for one language, for example by fusing the two rankings?

## 8. Giới hạn

- Người chấm mù là LLM, chưa có người đọc được tiếng Ả Rập và tiếng Đức kiểm tra. Tỷ lệ chấm S/R cho cặp NEI dao động 0.27–0.60 giữa các lượt.
- Thay bản dịch rồi đo lại (2026-12-23) cho thấy dịch sai là một nguyên nhân làm AR kém, nhưng không phải tất cả: nhóm claim bị dịch lệch nhất chỉ lấy lại một phần nhỏ ([04_dich_lai_ar.md](04_dich_lai_ar.md), mục 4). Mô hình đa ngữ đọc kém phương ngữ cũng có thể góp phần.
- 40 claim đọc bản dịch cũng do LLM đọc, một lượt. T1 của hai claim trong đó đã bị nhìn thấy trước khi chấm.
- Các cách rerank chỉ đo trên pool A. Số trên `E4` có thể khác.
- Nhóm hạng 11–280 trong lượt chấm thứ ba lấy theo thứ hạng của pool A.
- OOF đã dùng nhiều lần để chọn cấu hình nên hơi lạc quan. Điểm test chỉ là số đơn, không có CI.

## 9. Chạy lại

```bash
export PYTHONIOENCODING=utf-8
py -3.14 scripts/paper/ceiling.py          # trần từng tầng, phân rã khoảng cách
py -3.14 scripts/paper/blind_ratings.py    # chấm mù, trần khi gold thiếu nhãn
py -3.14 scripts/paper/translation_gap.py  # chênh AR–DE theo bản dịch, câu bị bỏ
```

Mỗi script chạy dưới 10 giây. Dữ liệu chấm nằm ở [blind_ratings.csv](../../paper/data/blind_ratings.csv) và [translation_reading.csv](../../paper/data/translation_reading.csv). ZIP cần nộp lại nằm trong `outputs/submissions-cc27-v5.2.0-E4-20261221T174436133087Z/`. Script, log và dữ liệu của các subagent ở `outputs/ceiling/`, chỉ có trên máy này vì `outputs/` không vào git. Bảng xếp hạng đọc từ `https://www.codabench.org/api/phases/31598/get_leaderboard/`, luật đọc từ `https://www.codabench.org/api/competitions/18711/`.
