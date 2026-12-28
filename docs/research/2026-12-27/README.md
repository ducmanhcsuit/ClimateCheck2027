# Giữ nguyên truy hồi, dồn sức cho NEI

Tài liệu không chỉ ra thay đổi truy hồi lai hay dịch máy nào có khả năng cao vượt mức T1 mà dự án đo được (khoảng 0.008–0.011, trung bình AR và DE). Trên văn bản khoa học, phần lợi của truy hồi lai gần như biến mất sau một reranker mạnh, đúng với điều dự án đã thấy (L17, `mlft_br`). Chỗ còn đáng thử trước hạn hệ thống 2027-01-04 là Task 2: mô hình hay gán Supports hoặc Refutes cho abstract cùng chủ đề nhưng không đủ để kết luận, và `stack` chưa dùng thông tin nào ở mức claim. Vì vậy báo cáo đề xuất một thí nghiệm chính cho hệ thống là `KC3` (ngữ cảnh mức claim), sau đó mới tới `KC4` (câu hỏi "đủ bằng chứng chưa"). Thời gian còn lại nên dành cho ablation và phân tích của paper, hạn 2027-01-11. Bốn lượt đã đẩy lên Kaggle (V23–V26) đã phủ phần lớn nhu cầu ablation, nên chưa cần thêm lượt cùng loại. Nếu `KC3` không qua cổng, `final_full` vẫn là hệ thống nộp cuối.

**Bổ sung 2026-12-27 18:45.** V25 (`src_*`) đã xong: theo quy tắc chỉ bản dịch có đóng góp riêng; xem L34 trong [evidence.md](../../paper/evidence.md). Đã đẩy thêm V30 (`q27c`) và V31 (`dlft`) cho Task 2, chưa có kết quả.

**Trạng thái lúc 2026-12-27 15:20.** Notebook 09–12 đã xong. V23 (`ab_*`) và V24 (`full_seed`) đã đẩy; V25 (`src_*`) và V26 (`fac_*`) đang chạy trên Kaggle CPU; cả bốn chưa có kết quả. `final_full` đã nộp: test T1 0.4952 / 0.5386, T2 0.5447 / 0.5649 (AR / DE). Các điểm test này không dùng để chọn cấu hình.

**Cập nhật 2026-12-27 16:30.** Dòng 1 và 2 của bảng ở mục 5 đã đóng, đều đăng ký trước: `KC3` **không qua cổng** bước 0 (0,447, cần ≥ 0,50); `KC2` **không đạt** (Δ T2 TB −0,0005, CI 97,5% [−0,0029; +0,0018]). Xem `PROGRESS.md`.

**Cập nhật 2026-12-27 18:00.** Dòng 3 (`KC4`) cũng đã đóng, **không qua cổng**: AUC tách S/R với NEI kém `q9c` 0,0209, CI 95% [−0,0377; −0,0039]. Ba đề xuất cho hệ thống đều không đổi cấu hình; `final_full` là hệ thống nộp cuối.

**Cập nhật 2026-12-28.** V30 (`q27c`) và V31 (`dlft`) đều **đạt** trên stack tại máy, nên câu "`final_full` là hệ thống nộp cuối" ở trên không còn đúng: lượt `final_t2` (V35) đang được chuẩn bị. Xem `PROGRESS.md`.

**Cách đọc.** Mức đọc từng bài nằm ở cuối mỗi ghi chú. Phần lớn bài mới đọc một phần, nên trước khi trích trong paper phải mở lại đúng bảng và thêm trích dẫn: đa số bài dẫn ở đây chưa có trong `references.bib`. Trong báo cáo, *(bảng)* là chỉ đọc abstract và bảng, *(suy luận)* là nhận định của nhóm chứ không phải của bài. L, V là mã trong [evidence.md](../../paper/evidence.md). TB là trung bình AR và DE.

| Ghi chú | Chủ đề |
|---|---|
| [01](01_truy_hoi_lai_xuyen_ngu.md) | Truy hồi lai xuyên ngữ |
| [02](02_bm25_dense_va_dich.md) | BM25, dense và bản dịch |
| [03](03_kiem_chung_bang_chung.md) | Kiểm chứng bằng chứng |
| [04](04_cai_tien_va_ablation.md) | Cải tiến và thiết kế ablation |

## 1. Lợi ích của truy hồi lai gần như mất sau reranker mạnh

Trên tin tức, gộp nhiều họ truy hồi đứng đầu tầng một. Trên abstract khoa học thì chưa chắc: ở NeuCLIRTech *(bảng)*, RRF ba nhánh đạt nDCG@20 0.431, thua riêng Qwen3-Embedding-8B với 0.472 ([NeuCLIRTech](https://arxiv.org/abs/2602.05334)). Điều này cùng chiều với L1, tức LTR hơn RRF.

Quan trọng hơn là phần còn lại sau rerank. Các hiệu số dưới đây do ghi chú 01 tính từ bảng của bài. Metric khác nhau giữa các hàng; chỉ hàng của dự án có CI.

| Nguồn | Tầng đầu tăng | Còn lại sau reranker |
|---|---:|---:|
| [NeuCLIR 2024](https://arxiv.org/abs/2509.14355), abstract khoa học, Anh → Trung, thêm ColBERT-X | +0.079 | −0.006 đến +0.006 |
| [HYRR](https://arxiv.org/abs/2212.10528), SciFact, đơn ngữ Anh | +0.029 | −0.002 đến +0.007 |
| [Naver](https://arxiv.org/abs/2602.20986), tin tức, Anh → ba ngôn ngữ | +0.019 | +0.003 |
| Dự án (L17), thêm năm họ nhánh vào pool | recall +0.045 AR / +0.040 DE | T1 TB −0.0001 [−0.0053, +0.0052] |

Con số "còn 16–32%" trong ghi chú 01 chỉ là trung bình trên tin tức, **không dùng cho văn bản khoa học**. Giữ điểm tầng đầu bên cạnh điểm reranker thì vẫn có ích: Naver tăng thêm 0.011 so với chỉ dùng reranker, không có kiểm định ([Naver](https://arxiv.org/abs/2602.20986)). Dự án thấy cùng chiều ở L19: T1 TB +0.0098 [+0.0031, +0.0165] khi đưa tín hiệu nhánh vào ranker.

Có một điểm **trái với tài liệu**. CLIRudit thấy dịch truy vấn hơi hại dense đa ngữ, trên cặp Anh–Pháp ([CLIRudit](https://arxiv.org/abs/2504.16264)). Với dự án, dịch lại giúp nhiều: recall@100 của Qwen3-Embedding-0.6B tăng 0.319 → 0.548 ở AR và 0.478 → 0.585 ở DE. Số này đo trên train và chưa có CI. Cặp Anh–Pháp dễ hơn, nên hai kết quả không loại trừ nhau *(suy luận)*. Tài liệu chưa có số Levantine → abstract tiếng Anh, vì vậy bảng này đáng đưa vào paper sau khi tính CI.

Loại tín hiệu duy nhất dự án chưa có là khớp từ vựng đọc thẳng claim gốc, như MILCO. Bằng chứng về nó trái chiều: đứng đầu ở truy vấn Ả Rập → Anh trên câu hỏi Wikipedia ([MILCO](https://arxiv.org/abs/2510.00671)), nhưng thấp hơn BM25 trên abstract khoa học, nơi một phần ba kết quả đầu của nó chưa được chấm ([NeuCLIRTech](https://arxiv.org/abs/2602.05334)). Chỉ nên thử khi `src_no_orig` (V25) cho thấy điểm trên claim gốc còn đóng góp riêng.

Khi viết về tính mới của V25, chỉ nói "chưa tìm thấy phép đo **xuyên ngữ, có CI**". Bản đơn ngữ không có CI đã tồn tại ([ABAI](https://arxiv.org/abs/2609.26237)).

## 2. Bản dịch tốt giúp hệ này, nhưng chưa thành quy luật chung

Tài liệu ủng hộ một nửa của L29. Cross-encoder nhạy với cách diễn đạt truy vấn ngay cả khi pool không đổi: nDCG@10 giảm khoảng 9%, có ý nghĩa thống kê, trên dữ liệu đơn ngữ Anh ([Penha và cộng sự](https://arxiv.org/abs/2111.13057)). Nhưng cùng bài, khi cả pipeline dùng truy vấn dịch vòng, BM25 mất 17.3% còn BERT cross-encoder mất 15.2%. **Không bài nào cho thấy cross-encoder hưởng lợi nhiều nhất từ bản dịch tốt**, và chưa tìm thấy bài nào đo việc *thêm* bản dịch thứ hai.

Vì vậy, kết quả "4 cột MiniLM tạo ra gần hết mức tăng" (T1 TB +0.0108, CI 97.5% [+0.0034, +0.0185]) phải viết là kết quả của hệ này. Cần nêu kèm hai cách giải thích khác *(suy luận)*: MiniLM không được đọc claim gốc, còn BGE thì có; và MiniLM mang cả thông tin "cặp nào đã được chấm nhãn" (L32).

Lỗ hổng lớn hơn của paper là tính tái lập, vì bản dịch thứ hai đến từ một LLM đóng. Bản mở đã thử, Qwen3.5-9B, kém bản Claude 0.0101 T1 TB trên pool A (CI 90% [−0.0152, −0.0049]). Hai ứng viên tiếp theo là Index-Translate-9B, cùng nền Qwen3.5-9B, và TranslateGemma-12B, có học tiếng Bắc Levant ([TranslateGemma](https://arxiv.org/abs/2601.09012)). Trên WMT26, hai mô hình đạt 75.35 và 71.19, so với 60.31 của Qwen3.5-9B, nhưng đây là số do chính nhóm Index báo cáo ([Index-Translate](https://arxiv.org/abs/2609.40181)). **Chưa có số Levantine → Anh cho cả hai.** Không nên chọn bằng BLEU: ở bốn ngôn ngữ châu Phi, bản dịch có BLEU thấp hơn vẫn cho rerank tốt hơn ở 3/4 trường hợp, không có kiểm định, và bản đó gộp ba mẫu dịch ([Adeyemi và cộng sự](https://arxiv.org/abs/2312.16159)).

Thay bằng mô hình mở giải quyết tính tái lập, không giải quyết nghi vấn nhiễm bẩn. Nghiên cứu có kiểm soát thấy mô hình chỉ từng gặp một phía của cặp câu thì điểm dịch đổi ít, nhưng mới đo ở cỡ 1B–8B ([Kocyigit và cộng sự](https://arxiv.org/abs/2501.18771)). Không suy ra được cho Claude, nên vẫn phải công khai.

Chỉnh thêm BM25 gần như hết chỗ. Trên tweet, bước duy nhất có ý nghĩa thống kê là làm sạch hashtag và emoji ([SEUPD Cobalt](https://ceur-ws.org/Vol-4283/paper58.pdf)), mà bản dịch thứ hai và tokenizer của dự án đã tách được hầu hết hashtag.

## 3. Chỗ nghẽn của Task 2 là gọi nhầm NEI, không phải bỏ sót Refutes

Với `final_full`, trong top 10, recall của Refutes đã là 86.3% (AR) và 83.7% (DE), nhưng precision chỉ 0.615 và 0.609, chủ yếu vì NEI bị đoán thành Refutes. Khoảng 40% NEI bị đoán thành Supports. Tài liệu gặp cùng loại lỗi: encoder học với NEI khó vẫn gán nhầm 16.7–24.7% NEI thành Refutes ([NEI-CAP](https://arxiv.org/abs/2605.26663)). Ở AVeriTeC, khi người chấm nói chưa đủ bằng chứng, hệ thống đoán Refuted 60.3% ([AVeriTeC 2024](https://arxiv.org/abs/2410.23850)). Hướng lỗi có vẻ đi theo lớp phổ biến của bộ dữ liệu *(suy luận từ vài bộ, chưa kiểm soát mô hình)*.

Bảng dưới là **trần lý thuyết**, đếm từ dự đoán OOF của `final_full`, không phải dự báo.

| Nếu sửa hết loại lỗi này trong top 10 | T2 e2e AR | T2 e2e DE |
|---|---:|---:|
| Hiện tại | 0.5559 | 0.5648 |
| S và R đổi chỗ cho nhau | +0.0260 | +0.0348 |
| NEI bị đoán S hoặc R | +0.0562 | +0.0611 |
| Mọi lỗi nhãn | +0.1176 | +0.1326 |

**Ngữ cảnh mức claim (`KC3`) có cơ sở số liệu rõ nhất.** Trên nhãn train, khi các cặp khác của cùng claim có Supports mà không có Refutes, chỉ 2.3% trong 1,781 cặp là Refutes. `stack` hiện chỉ thấy từng cặp riêng lẻ. `KC3` thêm trung bình và giá trị lớn nhất của điểm mô hình trên các abstract khác cùng claim, không dùng nhãn. Rủi ro là nếu mô hình hiểu sai cả claim thì feature này củng cố lỗi. Đây cũng là prior dựa vào cách gán nhãn của ClimateCheck, nên phải công khai.

**Câu hỏi "đủ chưa" (`KC4`) nên là feature, không phải bộ lọc.** Tách hai bước giúp khi truy hồi tốt (F1 62.50 → 64.52) nhưng gây hại khi truy hồi yếu (52.06 → 47.52), một lần chạy, không có CI ([QMUL-SDS](https://arxiv.org/abs/2104.11572)). Đưa nhãn "đủ" vào hồi quy logistic, giống `stack`, có ích ở vài cấu hình, nhưng hệ số bằng 0 ở một cấu hình khác ([Sufficient Context](https://arxiv.org/abs/2411.06037)).

**Viết lý do trước khi ra nhãn** trông hứa hẹn trên chính ClimateCheck: weighted F1 0.62 so với 0.41 ở Phi-3 14B, không có CI ([DFKI](https://aclanthology.org/2026.nslp-1.25/)). Nhưng mốc so ở đó là *sinh* nhãn, còn dự án *đọc xác suất* nhãn, nên bài này chưa trả lời câu hỏi của ta. `KC5` lấp chỗ trống này cho paper.

Hai điều phải tránh khi viết:

- **Thiên lệch thứ tự nhãn không phải phát hiện mới.** Việc hướng lệch khác nhau giữa các mô hình đã được báo từ 2024 ([PriDe](https://arxiv.org/abs/2309.03882)). Số của dự án là một lần xác nhận trên bài toán ba nhãn.
- **Không trích kết luận "chỉ đọc claim thắng đọc bằng chứng"** của [bài EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1915/). Theo mã công khai, hai vế được chấm trên hai tập dòng khác nhau; tác giả chưa xác nhận. **Không tải repo FCBench của bài về**: repo nhiều khả năng chứa claim tiếng Anh gốc, thứ luật thi cấm dùng.

## 4. Ablation cần đo cả sự trùng lặp, và V26 đang làm việc đó

Bỏ từng thành phần sẽ gán giá trị 0 cho hai đầu vào trùng nhau dù cả hai đều quan trọng ([Ethayarajh và Jurafsky](https://arxiv.org/abs/2105.14652)). Một thiết kế giai thừa 2^4 cho ví dụ cụ thể: một thành phần thêm 0.30 khi đứng một mình nhưng chỉ 0.06 khi thành phần kia đã bật ([arXiv 2609.35774](https://arxiv.org/abs/2609.35774)). Bốn lượt đang chờ trả lời bốn câu khác nhau:

| Lượt | Câu hỏi | Điều chưa trả lời |
|---|---|---|
| V23 `ab_*` | Bỏ một nhóm feature thì mất bao nhiêu? | CI chứa 0 là trùng lặp hay không có tác dụng |
| V24 `full_seed` | Mức tăng của `mlft_full` so với `mlft` có lặp lại với seed khác không? | Claim độc lập |
| V25 `src_*` | Từ vựng, dense, claim gốc, bản dịch góp gì, khi có và không có cross-encoder? | Tách điểm truy hồi khỏi điểm cross-encoder trên claim gốc |
| V26 `fac_*` | Bốn họ cross-encoder trùng nhau tới đâu? | Task 2 |

Khi báo cáo, mỗi hàng cần Δ, CI ghép cặp theo claim, và tỷ lệ abstract có nhãn trong top 10. Lý do là nhãn được chọn bằng mô hình cùng họ với MiniLM. Trong BEIR, sau khi chấm bù nhãn cho TREC-COVID, hệ BM25 + MiniLM gần như đứng yên (0.757 → 0.760) còn một hệ dense tăng 0.654 → 0.735 ([BEIR](https://arxiv.org/abs/2104.08663)). CI chứa 0 chỉ được viết là "không phát hiện được"; muốn viết "nhỏ hơn 0.005" thì cả CI phải nằm trong biên đã chốt trước, như V25.

Về cải tiến, câu hỏi còn mở và đo được là **cửa sổ negative khi tinh chỉnh MiniLM** (`mlft_neg`). Một bài thấy InfoNCE sụp khi negative lấy từ top 50, có lẽ do nhiều bài đúng chưa có nhãn ([arXiv 2603.03010](https://arxiv.org/abs/2603.03010)). Bài khác thấy negative khó dần giúp MiniLM +0.0445 MAP@10, không kiểm định ([BIT.UA](https://arxiv.org/abs/2609.04999)). Dự án có đúng điều kiện để phân xử, nhưng khả năng cao không tăng được T1 của tổ hợp *(suy luận)*.

## 5. Việc tiếp theo: hai thí nghiệm cho hệ thống, còn lại cho paper

**Trước mọi thí nghiệm:** công khai mã nguồn (V4, điều kiện để được xếp hạng) và gửi email hỏi ban tổ chức về gold cuối (V7).

Mọi dòng dưới đây là **đề xuất, chưa chạy**. Trừ V20, tất cả phải đăng ký trước trong `PROGRESS.md`. Chi phí là ước lượng từ các ghi chú, chưa đo. "Đạt" nghĩa là được nhận hoặc được viết thành luận điểm; mọi quyết định dựa trên OOF, không dựa trên Codabench.

| # | Đề xuất | Chi phí | Quy tắc quyết định | Phục vụ |
|---:|---|---|---|---|
| 1 | **`KC3`**: ngữ cảnh mức claim trong `stack`. Bước 0: đếm trên OOF xem điểm các cặp khác cùng claim có chỉ đúng hướng ở các lỗi S/R không | Bước 0 vài phút CPU; chấm bù khoảng 13,000 cặp, 44–54 phút laptop | Dừng nếu đúng hướng dưới một nửa số lỗi. Đạt khi Δ T2 e2e TB có CI 95% trên 0 và không ngôn ngữ nào giảm quá 0.003 | **Hệ thống**, trước 01-04 |
| 2 | **`KC2`**: đưa điểm Qwen3.5-9B của cả hai bản dịch vào `stack` | Vài phút CPU; nếu đạt, thêm 12–15 phút laptop cho test | Như trên, có hiệu chỉnh nhiều phép so | **Hệ thống**; kết quả âm vẫn dùng cho paper |
| 3 | **`KC4`**: câu hỏi "đủ để kết luận chưa", hai thứ tự đáp án, làm feature | Cổng 17–21 phút; tổng 64–80 phút laptop | Cổng: AUC tách S/R với NEI hơn 1 − P(NEI), CI của hiệu trên 0. Sau đó như dòng 2 | **Hệ thống**, chỉ khi xong kịp |
| 4 | **`KC1`** (**xong 2026-12-28**: 0.465 khi chia theo claim, dưới 0.55; chia theo cặp thổi phồng +0.141, L38): mốc chỉ đọc claim, chia theo claim và chia theo cặp. **`KC8`**: so các cách sửa thứ tự nhãn trên điểm đã lưu | Chỉ CPU; `KC1` vài phút | `KC1`: nếu chia theo claim vẫn đạt macro-F1 từ khoảng 0.55 thì phải công khai tín hiệu tắt. `KC8`: mô tả | Paper |
| 5 | **`view_gap`** (**xong 2026-12-28, được ủng hộ**, có lưu ý, L25): CI cho recall của claim gốc và bản dịch, độ trùng top 10 và top 100. Kèm bảng "còn lại sau rerank" ở mục 1 | Vài phút CPU | Nếu hiệu AR − DE của độ trùng có CI chứa 0 thì không viết rằng mô hình đa ngữ góp phần vào L25 | Paper |
| 6 | **`open_mt`** (xong 2026-12-28 với Index-Translate-9B: có mức tăng, Δ T1 TB +0.0111, CI 97,5% [+0.0031, +0.0193]): Index-Translate-9B và TranslateGemma-12B, thêm 4 cột MiniLM vào `br_s10` | 4–6 giờ T4 x2; thử tốc độ trên 50 claim trước | Bản mở − `br_s10`, CI 97.5% trên 0. Hiệu với bản Claude chỉ mô tả | Paper (tái lập, L26, L29) |
| 7 | **Đợt người đọc**: V14, V20 (`judged_bias`, **LLM chấm xong 2026-12-28, đạt**, còn chờ người kiểm, L32) và `mt_probe` (đổi số trong claim nguồn để dò nhiễm bẩn) | Không cần GPU đáng kể; cần người đọc tiếng Ả Rập và tiếng Đức | V20 theo đăng ký. `mt_probe`: Claude trả giá trị cũ nhiều hơn NLLB rõ rệt là dấu hiệu nhiễm bẩn; gần 0 chỉ loại trừ việc chép nguyên văn | Paper (L23, L25, L32) |
| 8 | **`mlft_neg`** (xong 2026-12-28, notebook 19: `deep` − `top` T1 TB −0.0143 [−0.0268, −0.0021], dồn vào một fold; `deep` không đạt quy tắc nhận; vùng sâu là 100–280 vì cascade chỉ có 280 ứng viên): negative ở hạng 0–50 so với 100–400, hai seed | 6–7 giờ T4 x2, sau V24 | Câu hỏi chính: MiniLM đứng riêng, CI 95% của hiệu hai cửa sổ; hai seed trái dấu thì không kết luận | Paper (L30, L33) |
| 9 | **`KC5`** (xong 2026-12-28: chưa kết luận, Δ macro-F1 +0.0171, CI 95% [−0.0216, +0.0567]): viết lý do ngắn rồi đọc xác suất nhãn, 400 cặp | Chưa có tốc độ sinh; đo 50 cặp trước | Dừng nếu Δ macro-F1 ≤ 0 hoặc recall NEI giảm | Paper, sau 01-04 |
| 10 | **`mt_dose`**: T1 từng scorer theo chất lượng bản dịch, dùng lại bản dịch của dòng 6 | 1–2 giờ một GPU | Nếu CI của hiệu MiniLM − BM25 chứa 0 thì giữ L29 ở mức "của hệ này" | Paper, nếu còn thời gian |
| 11 | **Tách `src_no_orig`** thành phần truy hồi và phần cross-encoder; sau đó mới tới **`native_lex`** (MILCO) | 30–40 phút CPU; MILCO: cổng khoảng 1 giờ, rồi 3–4 giờ T4 x2 | Chỉ chạy khi `src_no_orig` có CI trên 0. MILCO còn phải qua cổng: xác suất thắng ≥ 0.60 và cận dưới CI 90% trên 0.55 | Paper hoặc hướng tương lai |

Có ba bổ sung của báo cáo này, chưa có trong ghi chú 03:

- **Bước 0 của `KC3` cần đếm cả chiều hại.** Một nửa chỉ ngang tung đồng xu giữa S và R. Nên đếm thêm số cặp đang đúng mà ngữ cảnh claim sẽ kéo sai, rồi chốt ngưỡng cho cả hai số trước khi xem.
- **Điều kiện "không ngôn ngữ nào giảm quá 0.003"** lấy theo các quy tắc trước của dự án, vì AR và DE được xếp hạng riêng.
- **Chi phí của `KC2`–`KC4` chưa gồm lượt ghép vào notebook 08 và sinh ZIP.** Nên có quyết định trước 2026-12-31 để kịp kiểm tra và khóa hệ thống.

Nếu quota GPU chỉ đủ cho một trong hai dòng 6 và 8, chọn `open_mt`, vì nó trả lời điểm mà paper bắt buộc phải công khai. Kết quả của nó không đổi hệ thống nộp.

**Để dành, kỳ vọng thấp:** NLI đọc ngược chiều (`KC6`), claim phủ định (`KC7`), trung bình điểm hai bản dịch (`ml_avg`), tinh chỉnh trên cả hai bản dịch (`mlft_mix`), claim tổng hợp (`mlft_syn`) và pseudo-label. Hai hướng cuối còn phải kiểm tra luật thi trước.

**Không làm:** thêm nhánh hoặc bản dịch thứ ba, công thức gộp mới, feature đo bất đồng giữa hai bản dịch, chỉnh BM25, sinh câu hỏi cho 394,269 abstract, tách claim thành mệnh đề, lọc cứng theo "đủ chưa".

## Kết luận

Bốn hướng đọc dẫn tới cùng một hình ảnh: thành phần nào cũng có thể trông có ích khi nền yếu, rồi co lại khi nền mạnh lên. Vì vậy giá trị của dự án với người đọc paper nằm ở chỗ ít bài làm: đo phần còn lại của từng thành phần **trong tổ hợp cuối, xuyên ngữ, có CI**, kể cả khi kết quả là không phát hiện được. V23–V26 cung cấp đúng phần này, nên đọc chúng theo quy tắc đã chốt quan trọng hơn việc mở thêm lượt mới.

Điều chưa biết lớn nhất là bao nhiêu lỗi NEI sửa được. Ba lượt chấm mù của dự án cho Supports hoặc Refutes ở 27–60% số cặp gold NEI (L23), nên một phần trần ở mục 3 có thể là nhiễu nhãn. Nếu `KC3` và `KC4` đều không đạt, đó là cách giải thích cần kiểm tra trước, bằng người đọc ở dòng 7, chứ không phải bằng một mô hình lớn hơn.
