# Nghiên cứu 2026-12-25: chọn hướng novelty cho paper

- **Câu hỏi:** trong năm hướng được đề xuất (counterfactual, translation disagreement, constraint-aware, learning what to translate, distillation), hướng nào đáng theo?
- **Cách làm:** tìm prior art, đối chiếu với kết quả đã có, và đo thêm trên cache. Không dùng GPU, không nộp bài.
- **Mã:** `scripts/paper/label_selection.py`, `scripts/paper/branch_consensus.py`.
- S/R là Supports hoặc Refutes. CI là 95%, bootstrap theo claim.

## 1. Kết luận

**Hướng đề xuất: nhãn của ClimateCheck được chọn bằng cùng loại mô hình mà các hệ thống dùng để xếp hạng.** Trong pool A, scorer dự báo tốt nhất "đã có nhãn" không phải scorer phân biệt tốt nhất S/R với NEI. Đây là quan sát, cần thí nghiệm ở mục 5 mới viết được thành kết luận về nguyên nhân.

Tên tạm: *Judged Is Not Relevant: Annotation-Pipeline Bias in Cross-Lingual Scientific Evidence Retrieval*.

## 2. Bằng chứng chính

Ban tổ chức tạo ứng viên gán nhãn bằng BM25, rồi cross-encoder MS MARCO lấy top 20, rồi giữ cặp có ít nhất 3 trên 6 mô hình phân loại cho là có bằng chứng ([dataset card](https://huggingface.co/datasets/rabuahmad/climatecheck)). Theo ghi chú ngày 2026-12-11, cross-encoder đó là `ms-marco-MiniLM-L-12-v2`, cũng là scorer MiniLM của pipeline. Trong 1.904 cặp test, 1.233 cặp được gán nhãn thêm từ bài nộp của các đội năm 2025.

AUC trong từng claim, trên cùng 60 ứng viên mỗi claim mà Qwen3-Reranker-4B đã chấm:

| Scorer | Có nhãn / chưa nhãn | S/R / NEI |
|---|---:|---:|
| MiniLM MS MARCO | **0.838** [0.828, 0.847] | 0.610 [0.565, 0.655] |
| BGE, bản dịch | 0.697 [0.680, 0.713] | 0.648 [0.604, 0.690] |
| Qwen3-Reranker-4B | 0.705 [0.691, 0.720] | **0.697** [0.651, 0.741] |
| BGE tinh chỉnh (OOF) | 0.781 [0.768, 0.794] | 0.662 [0.617, 0.705] |

- Qwen − MiniLM: −0.132 [−0.148, −0.116] ở cột đầu, +0.087 [+0.034, +0.140] ở cột sau.
- Trên cả 280 ứng viên, MiniLM đạt 0.950 [0.946, 0.954] ở cột đầu, cao nhất trong 10 scorer.
- Kết quả này gợi ý một cách giải thích khác cho L29 (chỉ MiniLM hưởng lợi từ bản dịch thứ hai) và cho việc reranker mạnh hơn ít giúp ensemble (L16, L27). **Chưa kiểm chứng.**

**Giới hạn:**

- Cột S/R / NEI chỉ tính trên abstract đã qua bước chọn, nên khoảng điểm của MiniLM bị cắt và AUC của nó bị kéo xuống. Không so độ lớn giữa hai cột.
- Ban tổ chức chấm trên claim tiếng Anh gốc, còn ở đây là bản dịch.
- Giả thuyết đã được nêu trong ghi chú 2026-12-11 và 2026-12-16; phần mới hôm nay là số đo.

## 3. Đồng thuận giữa các nhánh

8 nhánh có trên máy (không phải 16 nhánh của `E4`), top 100:

| Số nhánh tìm thấy | Ứng viên | Có nhãn | S/R trong số có nhãn | Cặp S/R vào top 10 của `mt2` |
|---:|---:|---:|---:|---:|
| 1 | 554.343 | 0,11% | 56% | 27% |
| 2 | 153.221 | 0,50% | 60% | 31% |
| 3 | 52.400 | 1,3% | 68% | 55% |
| 4 | 25.294 | 2,7% | 67% | 59% |
| 5 | 10.023 | 5,1% | 75% | 73% |
| 6 | 5.983 | 9,1% | 67% | 82% |
| 7 | 2.966 | 14,5% | 76% | 88% |
| 8 | 1.058 | 15,8% | 73% | 94% |

- Abstract một nhánh xếp top 10 mà bảy nhánh kia không có trong top 100: khoảng 16.000, chỉ 13 là S/R. "Khôi phục evidence hiếm" vì vậy khó tăng điểm.
- Bảng này một mình **không** chứng minh thiên lệch: abstract ít nhánh tìm thấy có thể thật sự kém liên quan.

## 4. Đánh giá năm hướng

| Hướng | Prior art gần nhất | Số liệu của dự án | Quyết định |
|---|---|---|---|
| Counterfactual | [2602.18693](https://arxiv.org/abs/2602.18693) truy hồi bằng claim gốc và claim phủ định, có phân tích bất đồng giữa nguồn; [CoBiT](https://aclanthology.org/2026.emnlp-main.44/); [2608.28283](https://arxiv.org/abs/2608.28283) | Refutes vào top 10 ít hơn Supports 6,7 điểm % [1,3; 12,2]. Chỉ 55 claim có cả hai nhãn; so trong cùng claim thì CI chứa 0 | Phân tích phụ |
| Translation disagreement | Như trên; phần đa ngữ còn trống | L26, L29, mục 3 | Đổi thành câu hỏi về đánh giá |
| Constraint-aware | [Numbers Matter](https://arxiv.org/abs/2407.10283), [QuanTemp++](https://arxiv.org/abs/2510.22055), [SciClaimHunt](https://arxiv.org/abs/2502.10003) | 22–27% claim có chữ số, khoảng 9% có số kèm đơn vị | Để dành |
| Learning what to translate | Chưa thấy bài trùng, mới tìm sơ bộ | L7, L17: recall tăng thường không kéo T1 | Bỏ lúc này |
| Distillation | [Translate-Distill](https://arxiv.org/abs/2401.04810), [LAMAR](https://arxiv.org/abs/2607.22042) | Reranker mạnh hơn giữ 10–16% mức tăng khi vào ensemble | Bỏ |

Oracle Fusion không dùng làm trần được: oracle đạt 0.523, xáo nhiễu thứ hạng cũng cho 0.525.

## 5. Kế hoạch

1. **Đến 2027-01-11, paper workshop:** viết từ L1, L19, L22, L23, L26 và các kết quả âm; mục 2 đưa vào như quan sát. Bài nộp hệ thống và repo công khai (hạn 2027-01-04) vẫn ưu tiên hơn.
2. **Thí nghiệm quyết định:** `judged_bias`, chấm mù các abstract chưa nhãn mà MiniLM và Qwen xếp trái ngược. Đăng ký trước trong `PROGRESS.md` ngày 2026-12-25.
3. **Chỉ khi thí nghiệm đạt:** lặp lại trên bộ có nhãn dày như [NeuCLIRBench](https://arxiv.org/abs/2511.14758) (khoảng 150 truy vấn, 250.128 nhãn), mô phỏng cách chọn nhãn của ClimateCheck rồi đo thứ hạng hệ thống đổi ra sao.

Thiên lệch pooling là chủ đề cũ trong IR. Phần mới phải nằm ở việc bước chọn nhãn dùng chung mô hình với hệ thống được chấm, bối cảnh đa ngữ, và kiểm chứng trên bộ thứ hai.

## 6. Mức đọc

- 2602.18693: khoảng 60% toàn văn. CoBiT, 2608.28283 và 2112.07618: chỉ abstract. Các bài khác ở mục 4 và NeuCLIRBench: chỉ kết quả tìm kiếm.
- Paper dữ liệu ClimateCheck 2025: chưa đọc được PDF trong phiên này; quy trình lấy từ dataset card và ghi chú 2026-12-11.
- Trước khi viết phần related work phải đọc toàn văn và thêm trích dẫn từ nguồn gốc vào `references.bib`.
