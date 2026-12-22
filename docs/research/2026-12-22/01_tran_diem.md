# 01. Trần Task 1 của cấu hình chính

Bản tóm tắt ở [README.md](README.md). File này giữ đủ số liệu, cách tính và phần chưa chắc.

- **Cấu hình:** `v4_ens_br_llm`, pool `E4`, gói `submissions-cc27-v5.2.0-E4-20261221T174436133087Z`. OOF 5 fold theo `claim_id`, seed 27, 658 claim có S/R.
- **Cách tính T1:** trung bình R@2, R@5, R@10 (chia cho min(R, K)) và B-pref, như `t1_report` của notebook 08. Tính lại ra 0.4076 / 0.4362, khớp manifest.
- **CI:** 95%, bootstrap 658 claim; mỗi lần rút lấy cả AR và DE của cùng claim.

## 1. So với bảng xếp hạng (đọc ngày 2026-12-22)

| ID | T1 AR | R@2 / R@5 / R@10 / B-pref (AR) | T1 DE | T2 AR | T2 DE |
|---|---:|---|---:|---:|---:|
| 1142546 | 0.5520 | 0.593 / 0.532 / 0.584 / 0.499 | 0.5637 | 0.5736 | 0.5893 |
| 1138379 | 0.5118 | 0.554 / 0.482 / 0.544 / 0.467 | 0.5118 | 0.5324 | 0.5324 |
| 1133011 | 0.5061 | 0.554 / 0.476 / 0.535 / 0.459 | 0.5061 | 0.5292 | 0.5292 |
| **1139905, cấu hình chính** | **0.4574** | 0.491 / 0.437 / 0.495 / 0.407 | **0.5193** | **0.5239** | **0.5367** |
| 1149925 | 0.4563 | 0.494 / 0.447 / 0.483 / 0.402 | 0.4746 | 0.5172 | 0.5359 |
| 1145383, `no_colbert` (bài của dự án đang hiện) | 0.4518 | 0.479 / 0.433 / 0.492 / 0.404 | 0.5173 | 0.5193 | 0.5418 |
| 1138332 | 0.4499 | 0.494 / 0.435 / 0.475 / 0.396 | 0.4701 | 0.5144 | 0.5367 |
| 1138279 | 0.4474 | 0.494 / 0.432 / 0.472 / 0.392 | 0.4701 | 0.5109 | 0.5367 |

- Trong bảy bài đứng đầu AR, bài của dự án có chênh AR–DE lớn nhất (0.062–0.066; các bài khác 0–0.023). DE của dự án mạnh, AR thì không theo kịp.
- 1138379 và 1133011 có cả 8 chỉ số giống hệt nhau giữa AR và DE. Hai ngôn ngữ dùng chung claim và gold, nên gần như chắc chắn hai bài này nộp cùng một thứ hạng cho cả hai.
- Cũng vì dùng chung gold, nếu nộp thứ hạng DE của dự án cho AR thì T1 test AR sẽ đúng bằng 0.5193. Dự án đã quyết định không làm vậy (`PROGRESS.md`, mục v4.0.0).
- Mốc tham chiếu của ban tổ chức, chấm bằng script năm nay trên 168 claim: hệ thống tiếng Anh tốt nhất 2025 đạt 0.596, tốt nhất 2026 đạt 0.584. Khoảng 65% nhãn test được gán từ kết quả của các đội 2025, nên hệ thống giống họ được lợi ([ghi chú 2026-12-11](../2026-12-11/01_climatecheck_prior_systems.md), mục 3.1).

## 2. Trần từng tầng trên OOF

| | AR | DE | TB |
|---|---|---|---|
| Hiện tại | 0.4076 [0.382, 0.434] | 0.4362 [0.411, 0.462] | 0.4219 [0.398, 0.446] |
| Xếp hoàn hảo trong top 30 hiện có | 0.7111 [0.683, 0.738] | 0.7640 [0.739, 0.788] | 0.7375 [0.714, 0.761] |
| … trong top 60 | 0.7924 [0.768, 0.816] | 0.8407 [0.818, 0.861] | 0.8165 [0.796, 0.836] |
| … trong top 100 | 0.8299 [0.807, 0.852] | 0.8674 [0.847, 0.887] | 0.8487 [0.829, 0.867] |
| … trong cả pool | 0.8558 [0.834, 0.875] | 0.8928 [0.874, 0.910] | 0.8743 [0.856, 0.891] |
| Pool hoàn hảo, ranker hiện tại, cặp mới xếp như cặp đang có trong pool | 0.483 | 0.493 | 0.488 [0.467, 0.510] |
| Pool hoàn hảo, cặp mới xếp như 230 cặp `E4` cứu thêm so với `V44` | 0.423 | 0.445 | 0.434 [0.410, 0.458] |

Hai dòng cuối là mô phỏng. Dòng cuối sát thực tế hơn: từ `V44` sang `E4`, recall tăng 0.043 mà T1 của `v4_ens` không đổi (−0.0001).

## 3. Điểm mất ở đâu

Khoảng cách từ 0.4219 tới 1.0 là 0.578. Chia theo thứ tự "sửa xếp hạng trước, sửa truy hồi sau":

| Nguyên nhân | Phần |
|---|---:|
| Abstract chưa có nhãn đứng trên cặp S/R | 67.2% |
| Cặp có nhãn xếp sai thứ tự với nhau | 11.1% |
| Cặp S/R nằm ngoài pool | 21.7% |

- 3,700 cặp S/R theo hạng cuối: 1,806 ở hạng 1–10, 786 ở hạng 11–30, 467 ở hạng 31–100, 109 thấp hơn 100, 532 ngoài pool.
- Tỷ lệ abstract chưa có nhãn ở hạng 1 đến 10 (%): 64, 74, 79, 82, 84, 87, 88, 89, 90, 92. Trung bình 83%.
- Claim có T1 = 0: AR 169 (40 claim không có cặp S/R nào trong pool, 78 claim có cặp tốt nhất ở hạng 11–30); DE 147 (29 và 74).
- 346 claim có abstract S/R từng được gán nhãn ở fold khác đạt 0.456; 312 claim còn lại chỉ đạt 0.384. Recall của hai nhóm ngang nhau, nên chênh lệch nằm ở xếp hạng. Khớp với L11.

## 4. Nhãn thiếu: ba lượt chấm mù

Người chấm là LLM, không biết abstract nào có nhãn, không biết hạng. Mỗi ô là tỷ lệ được chấm S/R [CI 95%] (số cặp):

| Nhóm | Lượt 1, Opus | Lượt 2, Sonnet | Lượt 3, Sonnet |
|---|---|---|---|
| Gold S/R | 0.80 [0.69, 0.90] (65) | 0.85 [0.67, 1.00] (20) | 0.80 [0.57, 1.00] (15) |
| Gold NEI | 0.60 [0.38, 0.82] (20) | 0.42 [0.28, 0.57] (45) | 0.27 [0.06, 0.50] (15) |
| Chưa nhãn, hạng 1–5 | 0.86 [0.76, 0.95] (50) | 0.80 [0.62, 0.95] (20) | – |
| Chưa nhãn, hạng 6–10 | 0.70 [0.56, 0.83] (40) | 0.80 [0.57, 1.00] (15) | – |
| Chưa nhãn, hạng 11–30 | – | – | 0.46 [0.29, 0.63] (35) |
| Chưa nhãn, hạng 31–100 | – | – | 0.40 [0.23, 0.58] (30) |
| Chưa nhãn, hạng 101–280 | – | – | 0.07 [0.00, 0.21] (15) |
| BM25 hạng 300–600 (đối chứng) | 0.16 [0.03, 0.31] (25) | 0.10 [0.00, 0.33] (10) | – |

Hai lượt đầu có 85 cặp chung: đồng thuận 88%, kappa 0.82.

**Trần khi tính cả nhãn thiếu.** Người chấm cũng chấm S/R cho một phần cặp NEI, nên tỷ lệ thô được hiệu chỉnh bằng mô hình trộn (công thức ở đầu [blind_ratings.py](../../../scripts/paper/blind_ratings.py)). Trần là T1 kỳ vọng của một ranker nhận ra đúng mọi abstract liên quan nhưng không biết abstract nào đã có nhãn:

| Tính abstract thiếu nhãn tới | Lượt 2 + 3 (cùng người chấm) | Cả ba lượt |
|---|---|---|
| Hạng 10 | 0.577 [0.558, 0.692] | 0.592 [0.558, 0.666] |
| Hạng 30 | 0.460 [0.278, 0.665] | 0.555 [0.295, 0.659] |
| Hạng 280 | **0.387 [0.125, 0.658]** | **0.554 [0.136, 0.659]** |

- Dòng đầu chỉ là cận trên, vì hạng 11–100 vẫn còn nhiều abstract có bằng chứng.
- Kết luận dùng được: CI chứa mức hiện tại 0.42, nên OOF trên gold train không xác định được còn bao nhiêu dư địa. Không được viết là "đã chạm trần" hay "còn xa trần" chỉ dựa vào OOF.
- Một ranker vẫn có thể vượt các mức này, nhưng bằng cách học thói quen gán nhãn (như feature prior) chứ không phải bằng cách nhận ra bằng chứng tốt hơn.

**Vì sao test cho nhiều thông tin hơn.** Gold test có 1,904 cặp cho 176 claim, tức 10.8 nhãn mỗi claim, so với 3.9 trên train. Mỗi claim test có khoảng 6.1 cặp S/R, so với 2.8.

## 5. Kiến trúc đã bão hòa

| Phiên bản | OOF T1 AR / DE | OOF TB | Test T1 AR / DE |
|---|---|---:|---|
| v3-S3 `ltr_ft_nliFT` | 0.3658 / 0.3952 | 0.3805 | 0.4278 / – |
| v4-A `v4_ens` | 0.3783 / 0.4106 | 0.3945 | 0.4383 / 0.4913 |
| v4-B `v4_ens` | 0.3837 / 0.4176 | 0.4006 | 0.4535 / 0.5041 |
| v4-C `v4_ens` | 0.3847 / 0.4225 | 0.4036 | 0.4401 / – |
| v5-V44 `v4_ens` | 0.3957 / 0.4286 | 0.4121 | 0.4445 / – |
| v5.1-E4 `v4_ens_br_llm` | 0.4076 / 0.4362 | 0.4219 | 0.4574 / 0.5193 |

- Từ v4-B đến v5.1: OOF tăng 0.024 AR / 0.019 DE, test tăng 0.004 / 0.015. Sai số chuẩn của một Δ trên test khoảng 0.008–0.009, nên phần AR hụt có thể một phần là nhiễu.
- Cả chặng v3 → v5.1 trên OOF: +0.041 [+0.029, +0.054]. Biến thể tốt nhất của v5.2 chỉ hơn cấu hình chính 0.0003.
- Chọn cho từng claim thí nghiệm tốt nhất trong 25 thí nghiệm (oracle) được 0.523, nhưng xáo nhiễu hạng cũng cho 0.525. Vì vậy không đáng làm bộ chọn cấu hình theo claim.

## 6. Nếu gộp thứ hạng AR và DE

Đo để biết giá trị của câu hỏi gửi ban tổ chức, không phải đề xuất. Gộp hai top 10 của cùng claim trên OOF: AR +0.028 [+0.017, +0.039], DE không đổi, TB khoảng +0.015.

## 7. Đã kiểm tra lại và chưa kiểm tra

- **Tính lại độc lập và khớp:** bảng trần, phân rã khoảng cách, phân phối hạng, số claim T1 = 0, chênh 0.456 / 0.384, đường phiên bản, hai mô phỏng pool hoàn hảo, best-of-25, tương quan giữa các thí nghiệm, phép gộp AR và DE.
- **Chỉ có một lượt tính:** mốc nhiễu 0.525 của best-of-25.
- **Chưa đối chiếu:** script chấm điểm chính thức. Công thức lấy từ trang Evaluation.
- Mẫu hạng 11–280 ở lượt 3 lấy theo thứ hạng của pool A, không phải `E4`.
