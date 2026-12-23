# Dịch lại claim Ả Rập: recall và T1 (2026-12-23)

- **Phạm vi:** thay bản dịch NLLB-200-distilled-1.3B của 780 claim AR tập train bằng bản dịch của Claude Opus 5.6, rồi đo lại. Không phải submission. T1 đo trên pool A (280 ứng viên), **chưa đo trên pool `E4`** của cấu hình nộp.
- **Ký hiệu:** T1 là Task1-Score, TB là trung bình AR và DE, CI 90% bootstrap ghép cặp theo claim (658 claim có S/R mỗi ngôn ngữ).

## 1. Kết luận

1. **Bản dịch tốt hơn làm AR tăng rõ.** T1 AR tăng 0.0147 khi thay bản dịch và 0.0191 khi giữ cả hai bản dịch; cả hai CI đều trên 0.
2. **Cấu hình chính ("thay") không đạt ngưỡng đã chốt trước.** Ngưỡng yêu cầu DE không giảm quá 0.003, nhưng DE giảm 0.0048. Với bộ seed khác DE lại tăng 0.0004, nên mức giảm này có thể chỉ là dao động khi huấn luyện. Dù vậy kết luận "không đạt" giữ nguyên.
3. **Cấu hình "thêm" tốt hơn và đáng thử tiếp:** T1 AR +0.0191, DE −0.0021, TB +0.0085. Đây là cấu hình phụ, được chọn sau khi thấy kết quả, nên phải xác nhận trên `E4` với ngưỡng đặt trước.
4. **Phần tăng do dịch tốt hơn, không phải do có cách diễn đạt khác.** Bản dịch kém của Qwen3-0.6B, đi qua cùng phép đo, làm T1 AR giảm 0.0257.

## 2. T1 trên pool A

| Cấu hình | T1 AR | T1 DE | Δ AR | Δ DE | Δ TB |
|---|---:|---:|---|---|---|
| Mốc: NLLB | 0.3768 | 0.4110 | | | |
| **"Thay", đủ feature (chỉ số chính)** | 0.3915 | 0.4063 | +0.0147 [+0.0064, +0.0231] | **−0.0048** [−0.0095, +0.0001] | +0.0050 [+0.0001, +0.0099] |
| "Thêm": giữ feature NLLB, thêm feature mới | 0.3959 | 0.4089 | +0.0191 [+0.0113, +0.0269] | −0.0021 [−0.0063, +0.0022] | +0.0085 [+0.0040, +0.0129] |
| "Thay", chỉ feature rẻ | 0.3905 | 0.4103 | +0.0138 [+0.0066, +0.0210] | −0.0007 [−0.0052, +0.0038] | +0.0065 [+0.0022, +0.0109] |
| Đối chứng Qwen3-0.6B, chỉ feature rẻ | 0.3511 | 0.4067 | −0.0257 [−0.0348, −0.0166] | −0.0043 [−0.0116, +0.0027] | −0.0150 [−0.0215, −0.0088] |

"Feature rẻ" gồm MiniLM, BM25, e5, thứ hạng pool và prior kNN. "Đủ" thêm BGE và NLI, cả bản gốc lẫn bản tinh chỉnh. Dòng "chỉ feature rẻ" giữ nguyên điểm BGE và NLI của bản NLLB.

- Với cùng bộ feature rẻ, bản mới hơn đối chứng +0.0394 [+0.0303, +0.0486] ở AR.
- Chấm lại thêm BGE và NLI hầu như không tăng gì so với chỉ thay feature rẻ (AR 0.3915 so với 0.3905). BGE và NLI tinh chỉnh đã học trên bản NLLB, đó có thể là một lý do.
- R@10 AR: +0.0147 [+0.0037, +0.0256] với "thay", +0.0157 [+0.0055, +0.0259] với "thêm".

**Vì sao DE đổi dù không dịch lại claim DE:** hai ngôn ngữ dùng chung một ranker. Dữ liệu huấn luyện AR đổi thì mô hình đổi, kéo theo thứ hạng DE.

**Lặp lại với seed khác.** Kiểm tra này thêm sau khi thấy kết quả chính, không dùng để đổi kết luận:

| Seed của LightGBM | "Thay": Δ AR | "Thay": Δ DE | "Thêm": Δ AR | "Thêm": Δ DE |
|---|---|---|---|---|
| 27–31 (theo kế hoạch) | +0.0147 [+0.0064, +0.0231] | −0.0048 [−0.0095, +0.0001] | +0.0191 [+0.0113, +0.0269] | −0.0021 [−0.0063, +0.0022] |
| 32–36 | +0.0147 [+0.0063, +0.0232] | +0.0004 [−0.0044, +0.0055] | +0.0207 [+0.0127, +0.0286] | −0.0006 [−0.0052, +0.0041] |
| Gộp 10 seed | +0.0155 [+0.0074, +0.0238] | −0.0029 [−0.0076, +0.0021] | +0.0193 [+0.0116, +0.0271] | +0.0014 [−0.0031, +0.0060] |

Phần tăng của AR ổn định. "Thêm" hơn "thay" chưa chắc chắn: TB +0.0035 [−0.0001, +0.0072] với 5 seed đầu, +0.0041 [+0.0004, +0.0078] khi gộp 10 seed.

## 3. Recall AR

| Nhánh | Mức | NLLB | Bản mới | Δ | DE (để so) |
|---|---:|---:|---:|---|---:|
| `bm25` | 100 | 0.4442 | 0.4902 | +0.0460 [+0.0266, +0.0656] | 0.5011 |
| `bm25` | 600 | 0.6892 | 0.7320 | +0.0429 [+0.0253, +0.0611] | 0.7398 |
| `bm25_rare` | 600 | 0.3927 | 0.4187 | +0.0260 [+0.0071, +0.0449] | |
| `e5_en` | 50 | 0.3354 | 0.3559 | +0.0205 [+0.0098, +0.0317] | |
| `e5_en` | 600 | | | +0.0013, không rõ khác biệt | |
| `jina_en` | 100 | 0.6004 | 0.6139 | +0.0136 [+0.0007, +0.0268] | 0.6266 |
| `jina_en` | 600 | 0.8110 | 0.8239 | +0.0129 [+0.0031, +0.0231] | 0.8321 |
| **Pool `base`** (280) | | 0.6489 | 0.6639 | +0.0151 [−0.0021, +0.0319] | 0.7101 |
| **Pool `V44`** (400) | | 0.7953 | 0.8164 | **+0.0211 [+0.0079, +0.0345]** | 0.8388 |

- Pool `V44` lấp được khoảng nửa khoảng cách recall giữa AR và DE.
- Trong 303 cặp S/R AR nằm ngoài pool `E4`, bốn nhánh dùng bản dịch tìm thấy 160 cặp trong top 600 với bản cũ và 196 cặp với bản mới. Đây là số nhánh tìm thấy, không phải số cặp chắc chắn vào pool.
- T1 ở mục 2 giữ nguyên ứng viên của pool A nên **chưa tính** phần tăng recall này.

## 4. Giả thuyết "AR kém vì dịch sai" đứng vững đến đâu

- **Được củng cố:** đổi bản dịch, giữ nguyên mọi thứ khác, thì T1 AR đổi theo chất lượng dịch. Với cấu hình "thêm", chênh DE − AR giảm từ 0.034 còn 0.013.
- **Không khớp dự đoán:** phần tăng được dự đoán tập trung ở ¼ số claim có hai bản dịch lệch nhau nhất. Thực tế nó trải đều trên ba phần tư đầu; chỉ ¼ giống nhau nhất là gần như không tăng. Nhóm lệch nhất tăng 0.012–0.018, trong khi AR kém DE 0.088 ở nhóm đó. Phần còn lại phải do nguyên nhân khác, ví dụ câu gốc AR và DE khác nghĩa, hoặc mô hình đa ngữ đọc kém câu gốc AR.

| Δ T1 AR theo độ giống giữa bản dịch AR và DE cũ | ¼ lệch nhất | ¼ thứ hai | ¼ thứ ba | ¼ giống nhất |
|---|---:|---:|---:|---:|
| "Thay" | +0.0116 | +0.0227 | +0.0254 | −0.0007 |
| "Thêm" | +0.0183 | +0.0325 | +0.0193 | +0.0064 |

## 5. Thử tiếp trên `E4`

Cấu hình "thêm", với ngưỡng và 10 seed chốt trước khi chạy:

1. **Đã xong (2026-12-23):** dịch 176 claim AR của tập test bằng đúng quy tắc ở mục 6, khóa sha256 trước khi sửa mã.
2. **Đã cài đặt, mới thử trên dữ liệu giả:** notebook 08 v5.3.0 có thí nghiệm `mt2`. Pool `E4` và mọi feature cũ giữ nguyên, chỉ thêm 19 feature rẻ của bản dịch mới. Vì vậy chỉ phải chạy lại notebook 08, không phải 00–07.
3. **Chưa làm:** chạy trên Kaggle. Cách chạy và ngưỡng nhận ở [v5_notebooks.md](../../experiments/v5_notebooks.md), mục 2.
4. Nhận hay không theo OOF. Codabench chỉ là đánh giá cuối.

**Vì sao chỉ dùng feature rẻ.** Trên pool A, gộp 10 seed, so với mốc:

| "Thêm" | Δ AR | Δ DE | Δ TB |
|---|---|---|---|
| Đủ (có BGE và NLI) | +0.0193 [+0.0116, +0.0271] | +0.0014 [−0.0031, +0.0060] | +0.0104 [+0.0058, +0.0149] |
| Chỉ feature rẻ | +0.0127 [+0.0063, +0.0192] | +0.0017 [−0.0023, +0.0060] | +0.0072 [+0.0032, +0.0112] |
| Đủ trừ rẻ | +0.0066 [+0.0013, +0.0120] | −0.0003 [−0.0042, +0.0034] | +0.0032 [−0.0001, +0.0064] |

Quy tắc ghi trước khi đo: chỉ chấm thêm BGE và NLI nếu bản đủ hơn bản rẻ với CI của TB nằm trên 0. CI chạm 0 nên dùng bản rẻ. Tuy vậy riêng AR thì bản đủ hơn rõ, nên BGE và NLI là bước kế tiếp hợp lý nếu `mt2` đạt trên `E4`.

Phần recall tăng ở mục 3 cũng chưa được dùng, vì pool giữ nguyên.

Chưa thử dịch lại claim DE. Lỗi NLLB bỏ câu ở 98 trên 183 claim DE nhiều câu vẫn còn ([02_ngoai_pool.md](02_ngoai_pool.md), mục 4).

## 6. Cách làm

- **Dịch:** Claude Opus 5.6 trong phiên Claude Code, một lượt. Đầu vào chỉ là câu Ả Rập và số thứ tự. Lúc dịch không xem claim DE, bản NLLB, nhãn, abstract hay T1. Bản dịch được khóa bằng sha256 trước khi đo, lưu ở [ar_translations_claude.json](../../paper/data/ar_translations_claude.json).
- **Kế hoạch và ngưỡng** viết trước khi dịch: T1 AR của "thay" có cận dưới CI 90% trên 0, **và** DE không giảm quá 0.003.
- **T1:** 5 fold theo claim, LightGBM 5 seed (27–31) cộng logistic regression. Trọng số các mô hình tinh chỉnh giữ nguyên theo fold.
- **Đối chứng:** Qwen3-0.6B dịch cùng 780 claim.

**Kiểm tra đã đạt:** chạy lại bản NLLB cho đúng nhánh đã lưu; MiniLM, BGE và NLI khớp điểm Kaggle (tương quan 1.00000); mốc T1 tái tạo đúng ở fold 0 và 1.

**Thay đổi so với kế hoạch:** BGE gốc chỉ chấm lại khoảng 107 trong 280 cặp mỗi claim, các cặp còn lại giữ điểm cũ. Trên 15 claim được chấm đủ, cách này cho đúng top 10 của BGE ở cả 15 claim và trùng 96.5% top 50.

## 7. Giới hạn

- **Chưa đo trên `E4` và test.** Lợi ích ở pool A có thể nhỏ đi, vì `E4` đã có nhiều feature hơn.
- **Không tính lại Qwen3-Reranker-4B** (dùng claim gốc) và feature LLM của v5.2.0.
- **Người dịch là LLM đóng.** Kết quả không tái tạo được bằng cách chạy lại, chỉ bằng file bản dịch đã lưu. Không loại trừ được khả năng mô hình từng thấy claim tiếng Anh gốc khi huấn luyện. Paper phải nêu cả hai điểm.
- **Đã thấy trước một phần dữ liệu:** ở bước phân tích trước, cùng mô hình đã đọc bản DE và NLLB của 49 trong 658 claim. Bỏ chúng ra, T1 AR vẫn tăng +0.0144 [+0.0056, +0.0232] với "thay" và +0.0187 [+0.0106, +0.0271] với "thêm".
- Chưa có người đọc được tiếng Ả Rập kiểm tra bản dịch.
- Script và log ở `outputs/ceiling/retrans/`, chỉ có trên máy này.
