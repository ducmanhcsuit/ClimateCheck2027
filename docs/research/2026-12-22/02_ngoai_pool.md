# 02. Các cặp ngoài pool: vì sao trượt, bắt được bao nhiêu

Bản tóm tắt ở [README.md](README.md). Đối tượng: 532 cặp S/R không vào pool `E4` (303 AR, 229 DE), trên tổng số 3,700.

## 1. Chia theo độ sâu

| Nhóm | AR / DE | Tổng | Trùng từ với claim | Refutes | Là S/R ở claim khác |
|---|---|---:|---:|---:|---:|
| Đối chứng: đã trong pool | 1,547 / 1,621 | 3,168 | 0.52 | 23% | 29% |
| Hạng ≤ 600 ở ít nhất một nhánh, bị bước gộp loại | 190 / 138 | 328 | 0.38 | 33% | 20% |
| jina ở hạng 601–2000 | 49 / 34 | 83 | 0.36 | 25% | 23% |
| Chỉ e5 hoặc BM25 ở hạng 601–2000 | 21 / 27 | 48 | 0.42 | 29% | 15% |
| Sâu hơn 2000 ở cả jina, e5 và BM25 | 43 / 30 | 73 | 0.36 | 25% | 8% |

Các nhánh được tính là những nhánh có danh sách trên máy (BM25, RM3, e5, jina, graph). SPLADE, ColBERT, Qwen3-Embedding và nhánh sinh chỉ biết kết quả gộp, nên con số 328 là mức tối thiểu.

## 2. Đọc 40 cặp

Rút ngẫu nhiên 10 cặp mỗi nhóm (seed 27), một người đọc là LLM:

| Lý do | Số cặp | Ví dụ |
|---|---:|---|
| Bằng chứng chỉ là một câu nền trong abstract về chủ đề khác | 13 | DE `cc27_0940` nói nhiệt độ có giảm chút ít; gold 188226 bàn về quản trị ở G20, chỉ câu đầu nhắc nhiệt độ tăng |
| Dịch sai | 6 | AR `cc27_0011` dịch thành "There is absolutely no connection", đúng ra là "no absolute decoupling". Gold 18461 ở hạng jina 1469, trong khi bản DE cho hạng 17 |
| Suy luận gián tiếp | 6 | |
| Claim quá chung | 5 | DE `cc27_0130` "CO2 is the main cause of global warming" khớp với hàng nghìn abstract; gold 370231 ở hạng 123 vẫn bị loại |
| Nhãn đáng ngờ | 5 | AR `cc27_0208` nói về mô hình máy tính; gold 203057 bàn về trực quan hóa thông tin |
| Khác từ vựng | 4 | |
| Bị bước gộp loại dù khớp tốt | 1 | |

## 3. Bản dịch và chỗ AR kém DE

AR và DE dùng chung `claim_id` và nhãn. Vì vậy so hai ngôn ngữ trong cùng một claim thì độ khó của claim tự triệt tiêu, chỉ còn khác biệt về câu chữ và mô hình đọc câu đó.

| Cosine giữa hai bản dịch tiếng Anh | Claim | T1 AR | T1 DE | DE − AR [CI 95%] | Phần của chênh lệch | S/R ngoài pool, AR / DE |
|---|---:|---:|---:|---|---:|---|
| < 0.88 | 164 | 0.299 | 0.387 | +0.0879 [+0.0416, +0.1345] | 77% | 131 (28%) / 77 (17%) |
| 0.88–0.94 | 164 | 0.411 | 0.445 | +0.0339 [−0.0056, +0.0731] | 30% | 72 (16%) / 52 (11%) |
| 0.94–0.97 | 164 | 0.440 | 0.423 | −0.0163 [−0.0445, +0.0133] | −14% | 53 (11%) / 53 (11%) |
| ≥ 0.97 | 166 | 0.480 | 0.489 | +0.0089 [−0.0110, +0.0302] | 8% | 47 (10%) / 47 (10%) |

- Đo bằng tỷ lệ trùng từ thay cho vector thì kết quả tương tự: nhóm khác nhau nhất chiếm 65% phần chênh, +0.075 [+0.030, +0.121].
- Ở nửa số claim có hai bản dịch gần giống nhau, AR và DE ngang nhau dù câu gốc vẫn khác ngôn ngữ. Vậy hệ thống không kém tiếng Ả Rập nói chung; nó kém ở một nhóm claim cụ thể mà hai bản dịch hiểu khác nhau. Đây là phần L10 còn bỏ ngỏ.
- **Chưa tách được lỗi của NLLB với lỗi của mô hình đa ngữ.** Trong nhóm lệch nhất, chênh lệch tập trung ở 123 claim mà jina coi hai câu gốc cũng khác nhau: +0.117 [+0.064, +0.170]. Ở 41 claim còn lại không thấy chênh: +0.002 [−0.088, +0.094]. Nhưng jina không phải trọng tài tốt: trong 30 claim mà người đọc thấy hai câu gốc cùng nghĩa, jina vẫn coi 24 claim là khác nhau. Có thể cả hai mô hình cùng đọc kém phương ngữ Levant ở những claim này.
- AR có nhiều hơn DE 74 cặp ngoài pool; 54 cặp trong số đó thuộc nhóm dịch lệch nhất.
- Theo tiêu chí chặt (ngôn ngữ kia ở hạng jina ≤ 280, bên trượt tệ hơn từ 5 lần), chỉ 36 trong 532 cặp nghi rõ do dịch: 26 AR, 10 DE. Dịch giải thích phần **AR kém DE**, không giải thích phần lớn các cặp ngoài pool.

**Đọc 40 claim ngẫu nhiên trong nhóm dịch lệch nhất** (nhãn chốt trước khi ghép với T1, lưu ở [translation_reading.csv](../../paper/data/translation_reading.csv)):

| Tình trạng | Claim | T1 AR | T1 DE | DE − AR [CI 95%] |
|---|---:|---:|---:|---|
| Bản dịch AR sai nghĩa (6) hoặc sai thuật ngữ (4) | 10 | 0.154 | 0.319 | +0.165 [−0.100, +0.425] |
| Bản dịch AR đúng, nhưng câu gốc AR đã khác câu gốc DE | 8 | 0.305 | 0.475 | +0.170 [−0.120, +0.484] |
| Bản dịch AR đúng, câu gốc giống nhau | 22 | 0.549 | 0.522 | −0.027 [−0.108, +0.057] |

Mẫu nhỏ nên từng CI đều rộng; bảng này chỉ dùng để hiểu cơ chế.

- **Sửa được bằng bản dịch tốt hơn:** "صغار" (nhỏ bé) thành "too young" (`cc27_0468`); sol khí thành "atmospheric vapor" (`cc27_0526`); "biến thành đồng bằng" thành "becoming too wet" (`cc27_0234`).
- **Không sửa được bằng bản dịch:** câu gốc AR của `cc27_0265` và `cc27_0781` viết "độ axit không giảm" trong khi DE viết "pH không giảm", nghĩa ngược nhau.

**Lợi ích ước lượng cho T1 OOF AR:**

- Khoảng +0.010, nếu chỉ các claim dịch sai trong nhóm này lên bằng DE (10/40 × 164 claim × 0.165 / 658).
- +0.022, nếu cả nhóm lệch nhất lên bằng DE.
- +0.029, nếu AR bằng DE ở mọi claim. Khoảng cách này trên test là 0.062.

## 4. NLLB bỏ câu

Notebook 00 đưa cả claim vào một lượt dịch, trong khi NLLB là mô hình dịch từng câu.

| | Claim có từ 2 câu | Bản dịch còn ít câu hơn |
|---|---:|---:|
| DE train | 183 | 98 (54%) |
| DE test | 51 | 24 (47%) |
| AR train | 173 | 6 (3%) |
| AR test | 49 | 4 (8%) |

- Ví dụ `cc27_0244`: câu "Das ist die bittere Realität der Biodiversitätskrise" biến mất khỏi bản dịch.
- Ở 85 claim DE bị bỏ câu, lợi thế của DE so với AR chỉ còn +0.006 [−0.048, +0.056], so với +0.032 ở các claim khác. Có thể lỗi này làm hại DE, nhưng CI quá rộng để kết luận.
- Đếm bằng dấu câu và ngưỡng 3 từ, nên có thể lệch vài claim.

## 5. Thêm ứng viên vào pool

Cùng số ứng viên thêm cho mỗi claim. Số trong bảng là số cặp bắt được trong 532; cấu hình của mỗi cách được chọn bằng cross-validation lồng:

| Cách thêm | +20 | +50 | +100 | Δ recall so với jina ở +100 [CI 90%] |
|---|---:|---:|---:|---|
| Hạng jina kế tiếp (đối chứng) | 30 | 45 | 69 | – |
| Hạng fusion kế tiếp | 28 | 48 | 77 | −0.001 [−0.005, +0.003] |
| Láng giềng của abstract đã tìm thấy | 27 | 52 | 73 | −0.000 [−0.004, +0.003] |
| kNN trên claim | 29 | 54 | 76 | +0.001 [−0.002, +0.005] |
| Láng giềng và kNN | 42 | 60 | 80 | +0.001 [−0.003, +0.005] |
| Index tiêu đề và 3 câu đầu | – | 69 ± 5 | 109 ± 6 | +0.010 [+0.003, +0.017] |

Dòng cuối ước lượng từ mẫu 2% corpus. Cùng cách ước lượng đó đoán jina bắt 57 cặp ở +100, trong khi số thật là 69, nên số thật có thể lệch khoảng 20%.

## 6. Bắt được rồi có lên top 10 không

- Hai cross-encoder MiniLM và BGE zero-shot xếp 282 trong 532 cặp (53%) dưới hạng 100, kể cả khi đưa thẳng vào pool.
- Trong số bắt được ở +100, chỉ 16/80 (láng giềng và kNN) và khoảng 22/109 (index phần đầu) lên được top 30 của cross-encoder.
- 105 cặp từng nằm trong pool `V44`, `E1` hoặc `E5_control`; chỉ 7 cặp đạt hạng cuối ≤ 10.

Vì vậy mở rộng pool chỉ đáng làm khi ranker đã nhận ra được loại cặp này.

## 7. Đã kiểm tra lại và chưa kiểm tra

- **Tính lại độc lập và khớp:** số cặp mỗi nhóm, hạng cross-encoder, số cặp bắt được bằng hạng jina kế tiếp, bảng theo độ giống bản dịch.
- **Chỉ có một lượt tính:** các cách thêm ứng viên còn lại, ước lượng cho index phần đầu abstract.
- **Một người đọc, là LLM:** 40 cặp ở mục 2 và 40 claim ở mục 3. Trong 40 claim này, T1 của `cc27_0434` và `cc27_0090` đã bị nhìn thấy trước khi chấm.
- Độ giống giữa hai bản dịch là một chỉ dấu quan sát. Muốn khẳng định nhân quả thì phải thay bản dịch rồi đo lại; đã làm ngày 2026-12-23, xem [04_dich_lai_ar.md](04_dich_lai_ar.md).
