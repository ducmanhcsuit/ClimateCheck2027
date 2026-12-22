# 03. Cặp đã vào pool nhưng không lên top 10, và các cách rerank đã thử

Bản tóm tắt ở [README.md](README.md). Mục 1 đo trên pool `E4`. Mục 2–4 đo trên pool A (280 ứng viên), vì chỉ pool này có đủ điểm của từng scorer trên máy.

## 1. Ai chiếm chỗ trong top 10

| Hạng của cặp S/R | Số cặp | Refutes | Trùng từ với claim | Là S/R ở claim khác | Top 10 của claim đó: chưa nhãn / NEI |
|---|---:|---:|---:|---:|---|
| 1–10 | 1,806 | 22% | 0.54 | 37% | 83% / 3% (mọi claim) |
| 11–30 | 786 | 24% | 0.47 | 21% | 85% / 2% |
| 31–100 | 467 | 28% | 0.44 | 15% | 88% / 2% |
| > 100 | 109 | 23% | 0.41 | 20% | 91% / 2% |

- Bỏ hết NEI khỏi thứ hạng chỉ thêm 0.017 T1. Chỗ bị chiếm là do abstract chưa có nhãn, mà phần lớn trong số đó cũng có bằng chứng ([01_tran_diem.md](01_tran_diem.md), mục 4).
- Cặp dễ trượt hơn khi ít trùng từ, chưa từng là S/R ở claim khác, là Refutes, claim có nhiều gold, hoặc abstract dài. Sau khi tính các yếu tố này, ngôn ngữ không còn ảnh hưởng riêng.

## 2. Có phải do cách gộp điểm không

Trên pool A có 772 cặp S/R nằm trong pool nhưng ngoài top 10. So với abstract chưa nhãn của cùng claim, ở hạng gần nhau (lệch tối đa 5):

| Được ít nhất một tín hiệu đưa vào top 10 | Cặp S/R bị trượt | Abstract chưa nhãn cùng hạng | Chênh lệch [CI 90%] |
|---|---:|---:|---|
| 17 tín hiệu | 68.4% | 68.5% | −0.1 điểm % [−3.2, +3.1] |
| 6 cross-encoder | 49.1% | 46.5% | +2.6 điểm % [−0.6, +5.7] |

528 cặp có vẻ như bị gộp sai, nhưng abstract chưa nhãn cùng hạng cũng trông y như vậy. Đổi cách gộp sẽ kéo cả hai lên cùng lúc.

Xác suất một cặp S/R có điểm cao hơn một abstract chưa nhãn cùng hạng (0.5 là không có thông tin):

| Tín hiệu | Hạng 11–30 | Hạng 31–100 |
|---|---:|---:|
| 14 trong 17 tín hiệu hiện có | 0.47–0.54 | 0.47–0.55 |
| Cosine tới top đầu của lượt một | 0.52–0.54 | 0.56–0.57 |
| kNN trên claim | 0.51–0.52 | 0.53–0.55 |
| MiniLM chấm từng câu | 0.55–0.58 | 0.60–0.61 |
| MiniLM trên bản dịch thứ hai (Qwen3-0.6B) | 0.55 | 0.58 |

Mô phỏng: một tín hiệu mới, độc lập, cần đạt khoảng 0.60 để thêm +0.008 T1, và 0.65 để thêm +0.019.

## 3. Thử trên T1 OOF

Kế hoạch ghi trước khi chạy. Ngưỡng nhận: CI 90% của Δ TB nằm trên 0 với `ens` (LightGBM 5 seed ghép logreg), và không ngôn ngữ nào giảm quá 0.003. Mốc tái tạo 0.3768 / 0.4110.

| Cấu hình | Δ AR | Δ DE | Δ TB [CI 90%] | Δ TB, gộp 10 seed |
|---|---:|---:|---|---|
| (a) Rerank hai lượt | +0.0034 | +0.0007 | +0.0021 [−0.0011, +0.0053] | +0.0043 [+0.0007, +0.0079] |
| (a) kèm hạng của lượt một | +0.0055 | −0.0003 | +0.0026 [−0.0010, +0.0062] | +0.0032 [−0.0006, +0.0071] |
| (b) kNN trên claim | +0.0013 | −0.0008 | +0.0003 [−0.0029, +0.0035] | −0.0001 [−0.0035, +0.0033] |
| (c) MiniLM chấm từng câu | +0.0021 | −0.0048 | −0.0014 [−0.0052, +0.0025] | −0.0008 [−0.0048, +0.0031] |

- Bảy cách cộng tín hiệu vào hạng cuối mà không học lại ranker: Δ TB từ −0.0015 đến +0.0005, CI đều chứa 0.
- Tổng cộng 11 cấu hình trên cùng 658 claim, chưa hiệu chỉnh so sánh nhiều lần.

**Về (a).** Lượt một xếp hạng như cũ. Lượt hai thêm feature: cosine jina giữa mỗi ứng viên và 3, 5, 10 abstract đứng đầu lượt một. Lượt một cho fold huấn luyện được tính lồng fold để không rò nhãn.

- Không cấu hình nào đạt ngưỡng theo kế hoạch 5 seed. Phép gộp 10 seed được thêm sau khi đã thấy kết quả, nên chỉ để tham khảo.
- Kết quả 10 seed phụ thuộc cách phá hòa: điểm `ens` là tổng hai hạng phần trăm và 98.7% claim có điểm bằng nhau trong top 20. Đổi cách phá hòa cho Δ từ +0.0034 đến +0.0044, cận dưới CI 90% từ −0.0003 đến +0.0008.
- LightGBM riêng lẻ giảm 0.0019; chỉ tăng khi ghép với logreg.

## 4. Kiểm tra rò rỉ

- Đổi nhãn của fold 0 thì prior, kNN và lượt một của fold 0 không đổi.
- Xáo nhãn thì phần tăng biến mất: (a) +0.0002 [−0.0024, +0.0028]; (b) quanh 0.
- (c) không dùng nhãn.

## 5. Nếu thử tiếp

1. Chạy (a) trên `E4` với 10 seed đặt trước, phá hòa cố định (theo thứ hạng fusion), và chỉ nhận khi CI 90% của Δ TB nằm trên 0. Vector jina đã có.
2. Chấm lại bằng bản dịch tốt hơn. Bản dịch thứ hai của Qwen3-0.6B kém (7 trong 12 mẫu xem thử sai nghĩa) mà vẫn cho 0.57–0.62 ở DE; AR chỉ 0.52–0.54. Bản dịch tốt có thể cho tín hiệu mạnh hơn, nhưng đây là giả thuyết: (c) có tín hiệu cao hơn mà T1 vẫn không tăng.
3. Dừng (b), (c) và các phép cộng.

## 6. Đã kiểm tra lại và chưa kiểm tra

- **Tính lại độc lập và khớp:** mốc T1, Δ của (a) và (b) với 5 và 10 seed, xác suất cùng hạng của các tín hiệu có sẵn. Phép so "lỗi gộp" tính lại ra +2.5 điểm % cho cross-encoder; cho nhóm rộng hơn ra +0.9 (chỉ 12 tín hiệu), CI đều chứa 0.
- **Chỉ có một lượt tính:** (c), bản dịch thứ hai, mô phỏng tín hiệu mới.
- Chưa đo T1 của bất kỳ ý tưởng nào trên `E4`.
