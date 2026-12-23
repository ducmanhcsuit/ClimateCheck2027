# Nghiên cứu 2026-12-23: rerank và fusion, nên làm gì trước hạn 2027-01-04

- **Câu hỏi:** ở tầng rerank và fusion của `v4_ens_br_llm` trên `E4` (OOF T1 0.4076 AR / 0.4362 DE), thay đổi nào còn đáng làm?
- **Cách làm:** bốn nhánh nghiên cứu độc lập, đọc nguồn gốc và chạy thêm phép đo trên máy. Không chạy Kaggle, không nộp bài, không sửa mã.
- **Trạng thái:** mọi việc ở mục 2 là **đề xuất**, trừ `mt2` và `mt2_late` (gộp muộn) đã cài đặt và mock-test (v5.3.1).
- **Đơn vị:** T1 là Task1-Score. TB là trung bình AR và DE trên 658 claim có S/R. CI là 90%, bootstrap theo claim.

| File | Nội dung |
|---|---|
| [01_fusion.md](01_fusion.md) | Cách gộp điểm, gộp hai bản dịch, cách chọn ứng viên vào pool |
| [02_rerank.md](02_rerank.md) | Reranker mới, listwise, fine-tune, rerank hai lượt, chi phí trên T4 |
| [03_nhan_thieu_va_danh_gia.md](03_nhan_thieu_va_danh_gia.md) | Học khi thiếu nhãn, luật chấm, mức chênh nhỏ nhất đo được |
| [04_he_thong_thang_giai.md](04_he_thong_thang_giai.md) | Tầng rerank và fusion của các đội đứng đầu, 2024–2026 |

## 1. Kết luận

1. **Công thức fusion đã đủ tốt.** Tín hiệu mới đáng tin nhất là bản dịch AR thứ hai, không phải một cách gộp mới.
2. **Reranker mạnh hơn chỉ giúp ít.** Khoảng 10–16% mức tăng khi đứng riêng còn lại sau khi vào ensemble (`bgeft`, `qwenft`).
3. **Không sửa nhãn khi học fusion.** Năm trong sáu cách xử lý abstract chưa nhãn làm T1 giảm, cách còn lại hòa.
4. **Phần lớn ý tưởng còn lại nhỏ hơn mức đo được.** Với một phép so điển hình, cần chênh khoảng 0.008–0.011 T1 TB để có 80% khả năng phát hiện. Vì vậy nên chạy ít phép so, ghi quy tắc trước, và gộp các ý tưởng nhỏ vào một lượt.

## 2. Việc nên làm, theo thứ tự

| # | Việc | Căn cứ | Chi phí | Quy tắc nhận |
|---|---|---|---|---|
| 1 | Chạy notebook 08 v5.3.1: `mt2` so với `br_s10` trên `E4` | Pool A, feature rẻ: AR +0.0129 [+0.0064, +0.0193] | Ước lượng 1.75–2.25 giờ | Đã đặt trong `PROGRESS.md`: Δ T1 AR có CI trên 0 và DE không giảm quá 0.003 |
| 2 | Phép so phụ `mt2_late` (gộp muộn), chạy cùng lượt với việc 1. **Đã đăng ký và cài đặt** | Ngang `mt2` về T1, an toàn hơn khi bản dịch kém (mục 3.2) | Thêm khoảng 15 phút | Chỉ xét khi `mt2` không đạt: Δ T1 AR có CI 95% trên 0 và DE không giảm quá 0.003 |
| 3 | Một lượt gộp trên `E4`: cấu hình thắng ở việc 1 + `qwenft` + rerank hai lượt | `qwenft` +0.0044 [−0.0003, +0.0088] trên `V44`; rerank hai lượt +0.0021 đến +0.0043 trên pool A | Ước lượng tối đa 4.3 giờ nếu dùng lại 5 state LoRA; phải học lại thì cả bước tối đa 7.7 giờ | Đề xuất: Δ T1 TB có CI trên 0 và không ngôn ngữ nào giảm quá 0.003 |
| 4 | Đọc `recall_without_base_pool` của `E4` trong `fusion/report.json` (output notebook 06) | Pool bỏ ràng buộc 280 ứng viên gốc: recall +0.03 (mục 3.3) | Vài phút, không cần GPU | Chỉ để biết, chưa đổi pool |

- **Việc 1 có khả năng đạt khá cao nếu hiệu ứng giữ nguyên.** Theo sai số trên pool A, điều kiện về AR đạt với xác suất khoảng 95% nếu mức tăng trên `E4` bằng pool A, và khoảng 50% nếu chỉ còn một nửa. Đây là ước lượng xấp xỉ chuẩn, chưa tính điều kiện DE.
- **Việc 3 gộp hai ý tưởng** vì mỗi cái riêng lẻ đều quá nhỏ để đo. Đổi lại, nếu đạt thì chưa biết phần nào tạo ra mức tăng. Trước khi chạy cần kiểm tra 5 state LoRA còn trong output lượt `V44` hay không.
- **Nếu chỉ còn thời gian cho một lượt,** chạy việc 1. Các việc V4, V7 và V11 trong [evidence.md](../../paper/evidence.md) vẫn ưu tiên hơn việc 3, vì V4 (repo công khai) là điều kiện để được xếp hạng.

## 3. Căn cứ chính

### 3.1 Cách gộp LightGBM và logreg

- Bảy cách gộp khác cho Δ T1 TB từ −0.0015 đến +0.0015 trên hai bộ seed, mọi CI chứa 0. Học trọng số cũng không hơn 1:1.
- Ở CheckThat! 2026, learned fusion hơn RRF 0.073 trước khi có reranker mạnh và chỉ còn 0.007 sau đó ([Boyes Boys](https://ceur-ws.org/Vol-4283/paper69.pdf)).
- Không tìm thấy đội thắng nào gộp nhiều điểm rerank bằng LightGBM. Đây là điểm khác biệt có thể nêu trong paper.

### 3.2 Hai cách dùng bản dịch AR thứ hai (pool A)

| Cách | Δ T1 TB, feature rẻ | Δ T1 AR khi bản dịch kém (Qwen3-0.6B) |
|---|---|---|
| Thêm feature, như `mt2` | +0.0062 [+0.0025, +0.0098] | Chưa đo |
| Gộp muộn: mỗi bản dịch một ranker, rồi trung bình thứ hạng | +0.0073 [+0.0043, +0.0105] | −0.0020 [−0.0080, +0.0041] |
| Thay hẳn bản NLLB | Xem [01_fusion.md](01_fusion.md) | −0.0256 [−0.0348, −0.0166] |

- Hai cách đầu không phân biệt được. Mức tăng đến từ bản dịch: chỉ thêm mô hình mà không thêm bản dịch cho +0.0002.
- Gộp muộn được đo sau khi đã biết bản dịch này có ích, nên số của nó lạc quan hơn.

### 3.3 Pool

- Luôn giữ 280 ứng viên gốc làm mất recall. Để logistic regression chọn cả 400 thì recall tăng 0.0308 [+0.0231, +0.0387], đo với 7 nhánh có trên máy, không phải `E4`.
- Chưa nên đổi. Các lần tăng recall trước hầu như không kéo T1 lên (L7, L17), và đổi pool gốc có thể làm mất cache Qwen và state LoRA.

### 3.4 Hai nhánh nghiên cứu mâu thuẫn về LLM lớn, và cách tôi xử lý

Nhánh 04 xếp "LLM từ 14B chấm lại top 20–30" đứng đầu, kỳ vọng +0.01 đến +0.03. Nhánh 02 xếp nhóm này gần cuối. **Tôi không đưa hướng này vào việc trước hạn nộp:**

- Các mức tăng lớn đo trên nền yếu. Ví dụ +0.086 của Qwen2.5-14B là so với RRF, chưa có reranker ([SciClaimSeekers](https://arxiv.org/abs/2607.24803)).
- Đặt sau một reranker mạnh, mức tăng nhỏ hơn nhiều: Qwen3.5-27B +0.000 ([2607.15875](https://arxiv.org/abs/2607.15875)); Gemma-4-31B +0.013; Kimi-K2.6, khoảng 1T tham số, +0.023 ([Claim2Source](https://arxiv.org/abs/2607.04043)).
- Các số này là MRR@5 với một tài liệu đúng, và mới là mức tăng trước khi vào ensemble. Nếu ensemble cũng chỉ giữ lại 10–16% thì phần còn lại dưới 0.005.
- Chưa có tốc độ thật trên T4 cho mô hình từ 14B trở lên. Có thể ghi vào hướng tương lai của paper.

### 3.5 NEI làm positive khi fine-tune reranker

- Mã công khai của ClimateSense, đội thắng 2026, tạo cặp huấn luyện từ mọi dòng có nhãn, nên NEI cũng là positive. Tôi đã đọc lại mã, từ bước tải dữ liệu đến bước tạo cặp, và không thấy bước lọc nhãn.
- Điều này sửa ghi chú 2026-12-11, vốn viết rằng mọi đội top dùng NEI làm negative.
- Repo có sẵn `FT_POSITIVE="judged"` và không thấy kết quả nào của nó. Vẫn xếp ưu tiên thấp: ClimateSense không có ablation, và mức tăng của `bgeft` hầu như không vào được ensemble (L3).

### 3.6 Nhãn thiếu và luật chấm

| Thay đổi khi học fusion (pool A) | Δ T1 TB |
|---|---|
| Bỏ abstract chưa nhãn ở hạng ≤ 10 | −0.0056 [−0.0097, −0.0016] |
| Bỏ abstract chưa nhãn ở hạng ≤ 30 | −0.0097 [−0.0150, −0.0045] |
| Gán S/R giả cho top 5 của Qwen | −0.0657 [−0.0752, −0.0562] |

- Lý do: T1 chỉ thưởng abstract vừa đúng vừa đã được chấm. Trong paper chỉ được viết là "tăng khớp với gold", không viết là "tìm bằng chứng tốt hơn".
- Hai trang luật vẫn mâu thuẫn khi đọc lại ngày 2026-12-23. Mô phỏng gold mở rộng cho thấy khoảng cách giữa các cấu hình co lại nhưng cấu hình chính vẫn gần đầu, nên chưa có lý do đổi.
- Không chọn cấu hình bằng metric bỏ qua abstract chưa nhãn: chỉ số đó gần như không đổi (+0.0001) với thay đổi làm T1 mất 0.0657.

## 4. Không nên làm trước hạn nộp

- Đổi công thức gộp, trọng số theo từng truy vấn, quota đều cho các nhánh.
- Qwen3-Reranker-8B thay 4B: sau fine-tune chỉ hơn khoảng 0.004 đến 0.007 MRR@5 ở [Outsider](https://ceur-ws.org/Vol-4283/paper70.pdf), và không vừa một T4 ở fp16.
- Listwise bằng LLM từ 8B trở xuống: kết quả công bố bằng 0 hoặc âm.
- Thêm nhánh truy hồi hoặc thêm cross-encoder cùng họ.
- Dự phòng nếu dư GPU: `nvidia/llama-nemotron-rerank-1b-v2` trên top 30, ước lượng 0.6–1.1 giờ, kỳ vọng 0 đến +0.004.

## 5. Sửa các ghi chú cũ

| Chỗ cũ | Sửa thành |
|---|---|
| `docs/experiments/v4_notebook.md`, mục 8 và 10.5: `qwenft` chưa chạy trên GPU | Đã chạy 2026-12-21, chưa đạt quy tắc (L16) |
| 2026-12-16/02: LoRA cho 4B không khả thi trên T4 | Khả thi: khoảng 68 phút mỗi fold, cả bước 7.7 giờ |
| 2026-12-16/03: dồn GPU còn lại cho recall | Không còn đúng: chỉ 22% khoảng cách nằm ngoài pool (L22) |
| 2026-12-16/03: chênh dưới 0.004 mới khó phân biệt | Mức phát hiện đáng tin là khoảng 0.008–0.011 |
| 2026-12-16/03: arXiv 2304.01019 của "Jacob" | Tác giả đầu là Jimmy Lin; sửa trước khi đưa vào `references.bib` |
| 2026-12-11/01: mọi đội top dùng NEI làm negative | Sai với ClimateSense |

Các file cũ chưa được sửa.

## 6. Đã kiểm lại và giới hạn

- **Chạy lại và khớp:** cả bốn script fusion và pool; mọi số ở mục 3.1 đến 3.3 lấy từ các phép đo này đều trùng. Đây là chạy lại cùng script, không phải cài đặt độc lập.
- **Đối chiếu với `PROGRESS.md` hoặc nguồn gốc:** kết quả `qwenft`, mã của ClimateSense, ba số của Claim2Source.
- **Chỉ đối chiếu với log, chưa chạy lại:** bảng nhãn thiếu.
- **Chưa kiểm lại:** các số còn lại từ paper, và mức chênh nhỏ nhất đo được.
- Mọi T1 đo mới đều trên pool A. Chưa có số nào trên `E4`.
- 658 claim này đã dùng cho rất nhiều phép so, nên CI lạc quan.
- Mức tăng kỳ vọng và giờ GPU là phán đoán hoặc ước lượng.
- Chưa biết phương pháp của các bài đứng trên trong bảng xếp hạng.

## 7. Chạy lại

```bash
export PYTHONIOENCODING=utf-8
py -3.14 outputs/fusion_probe/probe.py    # gộp LGBM + logreg; hai bản dịch, mọi feature
py -3.14 outputs/fusion_probe/probe2.py   # đối chứng số mô hình, tách theo ngôn ngữ
py -3.14 outputs/fusion_probe/probe3.py   # feature rẻ, bản dịch kém
py -3.14 outputs/fusion_probe/pool.py     # recall theo cách chọn pool
```

Script của phần nhãn thiếu ở `outputs/label_probe/`; `run.log` ghi khoảng 19 phút cho lượt chạy đủ. `outputs/` không vào git. Muốn dẫn các số này trong paper thì chuyển script vào `scripts/paper/` và chạy lại.
