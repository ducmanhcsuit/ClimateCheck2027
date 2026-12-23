# Nhãn thiếu: train và đánh giá tầng rerank/fusion khi phần lớn top 10 chưa được chấm

Ngày: 2026-12-23. Trạng thái mọi đề xuất: **đề xuất**. Các probe là phân tích CPU ngoài notebook, chưa cài vào pipeline, chưa nộp.

Ký hiệu:
- **[source]**: nguồn ngoài, kèm URL. Đã mở toàn văn trừ khi ghi "chỉ abstract" hoặc "chỉ kết quả tìm kiếm".
- **[repo]**: tài liệu có sẵn của dự án.
- **[probe]**: tính mới trong phiên này trên dữ liệu OOF của repo.
- **[inference]**: suy luận.

T1 là Task1-Score, TB là trung bình AR/DE theo claim, S/R là Supports hoặc Refutes.

**Tóm tắt cho người viết báo cáo**

1. **Giữ `unjudged = 0` khi train tầng fusion.** Sáu cách đổi nhãn/trọng số đã đo trên pool A: năm cách làm T1 giảm từ 0.006 đến 0.066, cách còn lại hòa. Bỏ hoặc giảm trọng số unjudged hạng cao, hay gán nhãn giả dương, đều hại.
2. **Lý do:** thước đo hỏi "abstract nào liên quan *và* đã được chấm". Văn liệu cho thấy nhãn LLM thường giúp trên tập chấm dày hoặc miền khác, nhưng có thể thua nhãn người trên tập thưa cùng miền.
3. **Nếu dùng LLM:** đưa điểm LLM vào làm *feature*, hoặc pretrain reranker bằng nhãn LLM rồi *kết thúc bằng nhãn người*. Không trộn nhãn LLM vào target của fusion.
4. **Mức chênh nhỏ nhất đo được (80% power) là khoảng 0.008–0.011 T1 TB trên 658 claim**, và 0.016–0.021 trên 176 claim test. Các cải tiến +0.002 đến +0.005 đang bàn nằm dưới mức này.
5. **Nếu gold được mở rộng bằng nhãn tự động,** khoảng cách giữa các cấu hình co lại mạnh, còn thứ tự phần lớn giữ nguyên (mô phỏng). Chưa có lý do đổi cấu hình chính.

## 1. PU learning và learning-to-rank chịu nhiễu: lợi bao nhiêu, và có giữ được khi đánh giá bằng chính nhãn thưa không?

### Takeaway
Có mức tăng công bố trên nhãn thưa, nhưng chủ yếu khi fine-tune neural ranker với negative lấy từ retriever mạnh, và không phải phương pháp nào cũng tăng trên tập thưa. Ở tầng fusion của dự án, các biến thể kiểu PU đơn giản đã đo đều hòa hoặc âm.

### Cited Findings

**Phương pháp tăng cả trên nhãn thưa**
- [source] CET (Cai et al., CIKM 2022) học đồng thời mô hình relevance và mô hình selection. Ranker BERT, MS MARCO passage dev (nhãn thưa), MRR@10 — [arXiv 2209.05072, Table 1](https://arxiv.org/abs/2209.05072):

  | Cách train | MS MARCO dev MRR@10 | TREC DL passage NDCG@10 |
  |---|---:|---:|
  | Negative từ BM25 | 0.3562 | 0.6958 |
  | Negative từ ANCE | 0.3403 | 0.6971 |
  | ANCE + lọc kiểu RocketQA | 0.3476 | 0.7018 |
  | ANCE + CET | **0.3638** | **0.7243** |

  Mức "+6.9%" của bài là so với ANCE thường. So với BM25 negative, mức tăng chỉ khoảng +2.1% tương đối (tính từ bảng).
- [source] Cùng bài: lọc negative kiểu RocketQA giúp passage ranking nhưng "does not work for document ranking" — [arXiv 2209.05072](https://arxiv.org/abs/2209.05072).

**Phương pháp chỉ tăng khi đo bằng nhãn dày**
- [source] Evidence-based label smoothing (Zerveas et al.) gán nhãn mềm cho ứng viên giống tài liệu gold. Trên MS MARCO dev (thưa), validation loss giảm nhưng MRR@10 "does not register an improvement". Trên TREC DL (dày), nDCG@10 của TAS-B tăng 0.668 → 0.675 (DL19) và 0.623 → 0.637 (DL20) so với fine-tune thường — [arXiv 2305.15720, Table 3, Figure 2](https://arxiv.org/abs/2305.15720).
- [source] Cùng bài: uniform label smoothing không cải thiện đáng kể; nhãn mềm lấy từ điểm của chính mô hình (giống query, không giống gold) làm kết quả "rapidly degrades" — [arXiv 2305.15720](https://arxiv.org/abs/2305.15720).

**Loss chịu nhiễu cho GBDT**
- [source] Bruch 2021: `xendcg` giảm chậm hơn LambdaMART khi thêm nhiễu nhãn, thêm tài liệu negative, hoặc nhiễu click trên Web30K và Yahoo — [arXiv 1911.09798, mục 5.4–5.5](https://arxiv.org/abs/1911.09798). Nhiễu ở đây là nhiễu tổng hợp, không phải nhiễu do pooling.
- [source] Haddad 2022: với nhiễu *class-conditional* (xác suất sai nhãn chỉ phụ thuộc lớp), tối ưu của bài toán xếp hạng nhiễu cũng là tối ưu của bài toán sạch, cho một lớp loss "order-preserving" — [arXiv 2208.02126](https://arxiv.org/abs/2208.02126).
- [repo] `rank_xendcg` đã đo: +0.0001 so với lambdarank — `docs/research/2026-12-16/03_ltr_fusion_metric.md`, mục 7.2.

**Probe mới trên pool A**

[probe] Thiết lập:
- Pool A, 280 ứng viên; mốc `v4_ens` (LightGBM 5 seed 27–31 + logreg, có prior) tái tạo đúng 0.3768 / 0.4110.
- Hạng dùng để chọn unjudged lấy từ lượt một lồng fold, không thấy nhãn của fold đánh giá. Fold early stopping giữ nhãn gốc.
- Bảy cấu hình (gồm mốc) ghi vào kế hoạch trước khi chạy. CI 90%, 10,000 mẫu bootstrap ghép theo `claim_id`.

| Thay đổi khi train | T1 AR / DE | Δ T1 TB [CI 90%] | t | Δ condensed T1 TB |
|---|---|---|---:|---:|
| Mốc: unjudged = 0 | 0.3768 / 0.4110 | – | – | – |
| Bỏ unjudged hạng ≤ 10 | 0.3747 / 0.4020 | −0.0056 [−0.0097, −0.0016] | −2.26 | −0.0016 |
| Bỏ unjudged hạng ≤ 30 | 0.3700 / 0.3984 | −0.0097 [−0.0150, −0.0045] | −3.05 | −0.0009 |
| Trọng số 0.3 cho unjudged hạng ≤ 30 | 0.3723 / 0.4022 | −0.0066 [−0.0101, −0.0033] | −3.20 | −0.0025 |
| Trọng số 3 cho unjudged hạng ≤ 30 (đối chứng ngược) | 0.3793 / 0.4097 | +0.0006 [−0.0022, +0.0034] | 0.35 | −0.0002 |
| Unjudged trong top 5 Qwen → nhãn 1 (bằng NEI) | 0.3655 / 0.3931 | −0.0146 [−0.0202, −0.0089] | −4.20 | −0.0000 |
| Unjudged trong top 5 Qwen → nhãn 2 (bằng S/R) | 0.3170 / 0.3393 | −0.0657 [−0.0752, −0.0562] | −11.28 | +0.0001 |

- Condensed T1 là T1 sau khi bỏ abstract chưa nhãn khỏi thứ hạng (mốc 0.6663).
- Với LightGBM đứng riêng, "bỏ hạng ≤ 30" giảm 0.0194; logreg giảm 0.0064. Ở dòng nhãn 1, logreg không đổi vì target của nó chỉ là S/R.
- Tỷ lệ abstract có nhãn trong top 10: mốc 16.0%; gán nhãn 2 cho top 5 Qwen còn 13.7%.

### Inferences
- [inference] Gọi e(x) là xác suất một abstract được chấm. Khi train với unjudged = 0, mô hình ước lượng P(được chấm và S/R | x) = e(x)·P(S/R | x, được chấm). Đó gần đúng là đại lượng T1 thưởng. PU learning tìm cách chia cho e(x), tức rời khỏi thước đo.
- [inference] Kết quả của Haddad không áp dụng trọn vẹn: xác suất thiếu nhãn ở đây phụ thuộc tài liệu (BM25, MiniLM, đội 2025), không phải chỉ phụ thuộc lớp.
- [inference] Khác với CET: CET fine-tune neural ranker từ văn bản. Tầng fusion chỉ có khoảng 65 feature và học chính ranh giới "được chấm hay không" giữa các abstract hạng cao. Bỏ vùng đó là bỏ dữ liệu có ích nhất.
- **Xác nhận** ghi chú 2026-12-16 (mục 4.2 và mục 9): giảm trọng số unjudged được dự đoán "âm hoặc bằng 0"; nay đã đo và là âm.
- **Bổ sung:** hai bài CET và label smoothing trước đây chỉ [gián tiếp] hoặc chưa có; nay đã đọc bảng gốc.

### Gaps
- Probe chỉ trên pool A, không phải `E4`. Hướng rất rõ nên khó đảo chiều, nhưng độ lớn có thể khác.
- Chưa đo ở tầng fine-tune reranker, nơi văn liệu báo lợi. Kết quả âm ở fusion **không** bác bỏ việc lọc false negative khi fine-tune BGE/Qwen.
- "Top 5 Qwen" là nhãn giả thô (luôn 5 abstract mỗi claim, không có ngưỡng) và chính điểm Qwen là feature, nên mô hình dễ chép lại nhãn giả. Một LLM judge chặt hơn có thể hại ít hơn.
- Không tìm được nghiên cứu nào đo PU learning cho LambdaMART trên feature với nhãn thiếu do pooling.

## 2. Nhãn relevance do LLM sinh ra để train reranker hoặc fusion

### Takeaway
Nhãn LLM giúp nhiều nhất khi chuyển miền hoặc khi đo bằng nhãn dày. Trên tập test nhãn người thưa cùng miền, nhãn LLM một mình kém nhãn người; kết hợp thì tăng nhẹ nếu nhãn người được dùng ở bước cuối.

### Cited Findings

**Mức tăng công bố**
- [source] RLHN (Thakur et al., Findings of EMNLP 2025), dùng GPT-4o-mini rồi GPT-4o để gán lại false negative. Reranker Qwen2.5-3B trên BEIR: +0.5 rồi +0.8 điểm nDCG@10; riêng bảy tập ngoài miền: +1.0 rồi +1.8 điểm — [arXiv 2505.16967, Table 5](https://arxiv.org/abs/2505.16967).
- [source] Cùng bài: tác giả nhận xét cross-encoder có vẻ bền với false negative hơn retriever. Retriever tăng 0.7–1.4 điểm trên BEIR và 1.7–1.8 trên AIR-BENCH (nhãn do LLM sinh) — [arXiv 2505.16967](https://arxiv.org/abs/2505.16967).
- [source] Utility-focused annotation (Zhang et al. 2025), nhãn Qwen-2.5-32B trên MS MARCO, retriever — [arXiv 2504.05220, Table 2](https://arxiv.org/abs/2504.05220):

  | Nhãn train (RetroMAE) | Dev, nhãn người: MRR@10 (%) | Hybrid test, nhãn người + GPT: MRR@10 (%) |
  |---|---:|---:|
  | Người | 38.6 | 83.7 |
  | Chỉ LLM (UtilSel) | 35.3 (kém có ý nghĩa) | 87.5 (hơn có ý nghĩa) |
  | LLM trước, 20% nhãn người sau | 38.2 (không khác có ý nghĩa) | 83.4 |
  | LLM trước, 100% nhãn người sau | 39.3 (hơn có ý nghĩa) | 84.7 |

  Đây là bằng chứng trực tiếp nhất cho câu hỏi của dự án: cùng một mô hình thua trên nhãn thưa và thắng trên nhãn mở rộng.
- [source] Cùng bài: dùng nhãn người ở bước cuối tốt hơn gộp chung positive của người và LLM; tiêu chí chặt hơn, ít positive hơn thì tốt hơn cho cùng miền; LLM gán nhiều positive hơn thực tế khi tác giả kiểm khoảng 200 nhãn — [arXiv 2504.05220](https://arxiv.org/abs/2504.05220).
- [source] Fitte-Rey et al. (workshop LLM4Eval 2025) chia hard negative thành nhiều mức bằng LLM nhỏ đã fine-tune, 18k query, tập validation **không** đổi nhãn: NDCG tăng khoảng 0.008, MRR 0.02–0.03. Mô hình là bi-encoder, dữ liệu độc quyền — [arXiv 2504.09816, Table 5–6](https://arxiv.org/abs/2504.09816).
- [source] Cùng bài cảnh báo tránh trộn nhãn gốc với nhãn mới, vì thang điểm không khớp dù thứ tự tốt; họ giữ mức mới *giữa* negative và positive, không đổi loại — [arXiv 2504.09816](https://arxiv.org/abs/2504.09816).

**Vòng lặp khi đánh giá cũng bằng LLM**
- [source] Clarke & Dietz: trên TREC RAG 2024, Kendall τ giữa chấm người và Umbrela là 0.84 với 60 hệ thống đầu. Nếu mọi hệ thống dùng Umbrela để rerank rồi lại chấm bằng Umbrela, τ còn 0.63; còn 0.38 trong top 10 và −0.40 trong top 5 — [arXiv 2412.17156](https://arxiv.org/abs/2412.17156).
- [source] Cùng bài: rerank bằng Umbrela vẫn *cải thiện* điểm chấm bằng người. Vấn đề nằm ở phép đo, không phải ở việc dùng LLM làm ranker — [arXiv 2412.17156](https://arxiv.org/abs/2412.17156).
- [source] Dietz et al. liệt kê rò rỉ qua dữ liệu train, lựa chọn thuật toán hoặc heuristic chung là circularity, kể cả khi vô ý — [arXiv 2504.19076](https://arxiv.org/abs/2504.19076).
- [source] Soboroff (NIST): để LLM viết truth data đặt LLM đó làm trần của phép đo — [arXiv 2409.15133](https://arxiv.org/abs/2409.15133).

### Inferences
- [inference] Với gold hiện tại, thứ tự ưu tiên là:
  1. LLM relevance làm **feature** của ranker. Ranker tự học mức tin cậy từ nhãn người. Dự án đang làm việc này với Qwen3-Reranker.
  2. Fine-tune cross-encoder: nhãn LLM trước, nhãn S/R của người sau, rồi đưa điểm OOF vào fusion.
  3. Bỏ false negative khỏi tập *hard negative* của reranker (không phải của fusion).
  4. Không dùng nhãn LLM làm target của fusion (probe ở mục 1).
- [inference] Nếu làm (2) hoặc (3): judge phải không thấy nhãn gold của fold đánh giá, và phải khác mô hình đang làm feature. Lợi ích dự kiến ở T1 nhỏ: L16 cho thấy ngay cả mức +0.039 của reranker đơn chỉ còn +0.0044 [−0.0011, +0.0098] trong ensemble [repo].
- [inference] Tỷ lệ 70–86% ở blind rating là bằng chứng nhãn thiếu, không phải bằng chứng nên lật nhãn. Người chấm LLM cũng cho S/R ở 27–60% cặp gold NEI [repo, `2026-12-22/01_tran_diem.md`], nên nhãn giả sẽ nhiễu ở đúng ranh giới S/R–NEI.

### Gaps
- Mọi số ở trên là query web/QA, phần lớn tiếng Anh và retriever. Không tìm được số cho claim khoa học xuyên ngữ, hoặc cho fusion/LTR bằng feature.
- Chưa có ước lượng chi phí LLM judge cho train của dự án; chưa đo.

## 3. Học thiên lệch chấm/pooling có giúp không, có hợp lệ không, và nếu gold được mở rộng thì sao?

### Takeaway
Với gold hiện tại, học thiên lệch này giúp điểm và không thấy điều luật nào cấm, nhưng nó không đồng nghĩa truy hồi bằng chứng tốt hơn nên phải công khai. Hai trang luật vẫn mâu thuẫn; trang Codabench nói rõ hơn rằng leaderboard chỉ dùng gold hiện có.

### Cited Findings

**Luật (cả hai trang đọc lại 2026-12-23)**
- [source] Codabench, trang Evaluation: "The leaderboard scores are computed against the existing gold annotations only"; abstract chưa chấm "will be evaluated automatically and reported as additional scores"; "final standings are based on this score" nói về Task1-Score — [API Codabench 18711](https://www.codabench.org/api/competitions/18711/).
- [source] Trang task: abstract chưa chấm "will be evaluated automatically and added to the gold data, and the final scores will be computed on the extended gold data" — [trang task 2027](https://nfdi4ds.github.io/nslp-sdp-2027/docs/climatecheck_shared_task.html). **Mâu thuẫn chưa giải quyết.**
- [source] Phần Competition Rules trên Codabench chỉ nêu claim đầu vào, công bố mã, mô hình đóng/mở và tài nguyên ngoài; không có điều khoản nào về pooling bias — [API Codabench 18711](https://www.codabench.org/api/competitions/18711/).

**Ban tổ chức nghĩ gì về thiên lệch này**
- [source] Overview 2026: hệ thống xếp cuối về retrieval có Ev2R(r) cao nhất (0.672, các hệ thống khác 0.554–0.606) và trung bình 4.06/5 abstract chưa chấm. Tác giả viết các hệ thống tối ưu theo gold "may be learning retrieval biases introduced by the annotation process" — [arXiv 2603.26449, Table 4](https://arxiv.org/abs/2603.26449).
- [source] Cách chấm tự động năm 2026: trung bình của (a) F1 khớp atomic fact với abstract gold gần nhất, do Gemini 2.5 Pro tách, và (b) xác suất nhãn gold từ DeBERTa-v3-large. Điểm mỗi claim lấy **max** trên các abstract truy hồi, chỉ chạy cho bài tốt nhất của mỗi đội — [arXiv 2603.26449, mục 5.2 và phụ lục C](https://arxiv.org/abs/2603.26449). Chưa có xác nhận 2027 dùng cùng cách.

**Văn liệu về pooling bias**
- [source] MacAvaney & Soldaini: khi chỉ có một nhãn từ một hệ thống, hệ thống góp vào qrels được lợi thế giả và thứ hạng có tương quan rất thấp hoặc âm với qrels đầy đủ — [arXiv 2302.11266](https://arxiv.org/abs/2302.11266).
- [source] Arabzadeh et al.: nhãn thưa của MS MARCO có thể kém hơn kết quả đầu bảng của ranker mạnh, nên ranker hoàn hảo theo nhãn chưa chắc tốt nhất — [arXiv 2109.00062](https://arxiv.org/abs/2109.00062).
- [source] Phản chứng: chấm lại pool TREC-8 cho các mô hình neural, phần lớn abstract chưa chấm là *không* liên quan và thứ tự hệ thống gần như giữ nguyên — [arXiv 2201.11086](https://arxiv.org/abs/2201.11086). Pool TREC-8 sâu và đa dạng, khác hẳn pool ≤ 5 nhãn/claim ở đây.

**Học thiên lệch trong dữ liệu của dự án**
- [repo] Prior tăng T1 TB +0.0100 [+0.0047, +0.0154] trên pool B (L6), nhưng chỉ lợi cho claim có abstract đã gán nhãn ở claim khác (+0.027) và hại phần còn lại (−0.009) (L11).
- [repo] Tách tường minh P(judged) × P(S/R | judged) kém 0.021 so với học một mô hình — ghi chú 2026-12-16, mục 7.2.

**Mô phỏng gold mở rộng**

[probe] Thiết lập: chín cấu hình của gói v5.2.0-E4. Mỗi abstract chưa nhãn mà ít nhất một cấu hình đưa vào top 10 được gán S/R với xác suất q, còn lại NEI. Trung bình ba lần gán.

| | R trung bình mỗi claim | T1 `rrf_v2_qwen` | T1 `v4_ens` | T1 cấu hình chính | Chính − RRF | Spearman với gold gốc |
|---|---:|---:|---:|---:|---:|---:|
| Gold hiện tại | 2.8 | 0.321 | 0.412 | 0.422 | 0.101 | – |
| q = 0.30 | 7.4 | 0.416 | 0.448 | 0.451 | 0.035 | 0.90 |
| q = 0.55 | 11.1 | 0.572 | 0.587 | 0.590 | 0.018 | 0.93 |
| q = 0.80 | 15.0 | 0.765 | 0.770 | 0.772 | 0.007 | 0.75 |

### Inferences
- [inference] Khi gold mở rộng có R ≥ 10, mẫu số min(R, K) bằng K, nên Recall@K trở thành Precision@K. Mục tiêu tối ưu đổi từ "S/R và đã chấm" sang "bộ chấm tự động sẽ gán S/R". Tín hiệu giống pool mất phần lớn giá trị; độ chính xác về bằng chứng được thưởng.
- [inference] Mô phỏng giả định q không phụ thuộc hệ thống hay hạng. Nếu một cấu hình tìm bằng chứng tốt hơn, chênh lệch thật sẽ lớn hơn bảng này. Bảng chỉ cho thấy phần lợi do khớp gold co lại.
- [inference] Hối tiếc của việc giữ cấu hình chính là thấp: nó gần đầu bảng ở cả bốn dòng. Chỉ nên cân nhắc bản bỏ prior nếu ban tổ chức xác nhận dùng gold mở rộng.
- [inference] Về tính hợp lệ: dùng nhãn train để ước lượng thói quen gán nhãn là học hợp lệ trong khuôn khổ cuộc thi, nhưng chỉ được viết là "tăng khớp với gold", không viết là "tìm bằng chứng tốt hơn". Mục 1 và 6 trong danh sách công khai của `evidence.md` đã đúng hướng.
- [inference] Không nên bắt chước bộ chấm tự động (Gemini + DeBERTa) để tối ưu điểm mở rộng. Đó đúng là circularity mà Clarke & Dietz mô tả, và cách chấm 2027 chưa được công bố.
- **Xác nhận** ghi chú 2026-12-16, mục 4.2–4.3 (không khử pooling bias với gold hiện tại). **Bổ sung:** kết luận đó chỉ đúng khi gold không mở rộng.

### Gaps
- Chưa biết trang nào quyết định thứ hạng cuối. Cần câu trả lời của ban tổ chức (V7 [repo]); phiên này không liên hệ.
- Chưa đo bản bỏ prior dưới gold mở rộng.
- Không tìm được bài nào bàn trực tiếp về tính hợp lệ của việc *chủ động* dự đoán "judged" trong shared task.

## 4. B-pref và Recall@K khi nhãn thiếu; thước đo phụ

### Takeaway
Không thước đo phụ nào nên thay T1 để chọn cấu hình. Condensed list đặc biệt nguy hiểm ở đây: nó không nhận ra một thay đổi làm T1 mất 0.066.

### Cited Findings

**Tính chất đã công bố**
- [source] Sakai 2009, dữ liệu TREC và NTCIR: thước đo condensed list, *gồm cả bpref*, đánh giá quá cao hệ thống không góp vào pool; thước đo truyền thống đánh giá quá thấp; mức quá cao lớn hơn mức quá thấp. Khi có system bias hoặc pool nông, condensed list không nhất thiết hơn bản gốc — [IMT 4(2)](https://www.jstage.jst.go.jp/article/imt/4/2/4_2_547/_article/-char/en).
- [source] Cùng bài: AP′ và Q′ thường phân biệt hệ thống tốt hơn bpref và RBP kể cả khi có bias — [IMT 4(2)](https://www.jstage.jst.go.jp/article/imt/4/2/4_2_547/_article/-char/en).
- [source] infAP (Yilmaz & Aslam) ước lượng AP tốt hơn bpref khi nhãn thiếu, nhưng được dẫn xuất và kiểm bằng cách lấy mẫu **ngẫu nhiên** từ tập nhãn đầy đủ — [NIST PDF](https://www-nlpir.nist.gov/projects/tv2006/infap/inferredAP.pdf).
- [source] Codabench: B-pref bỏ qua abstract chưa chấm, chia cho min(R, 10), chỉ xét top 10 — [API Codabench 18711](https://www.codabench.org/api/competitions/18711/).

**Lấp chỗ trống bằng LLM**
- [source] MacAvaney & Soldaini (SIGIR 2023): one-shot labeler cho tương quan thứ hạng hệ thống ≥ 0.86 với các thước đo thiên precision. Tác giả viết cách này "likely inadequate for estimating system recall" vì F1 cao nhất chỉ 0.63 — [arXiv 2302.11266](https://arxiv.org/abs/2302.11266).
- [source] Cùng bài: họ cố ý loại labeler zero-shot vì chúng thực chất là ranker và sẽ thiên vị hệ thống dùng chúng — [arXiv 2302.11266](https://arxiv.org/abs/2302.11266).
- [source] Abbasiantaeb et al. (TREC iKAT 2023): trộn nhãn người với nhãn LLM cho tương quan thấp hơn hẳn so với chấm lại **toàn bộ** pool bằng LLM; sai lệch tăng theo số lỗ hổng — [arXiv 2405.05600](https://arxiv.org/abs/2405.05600).
- [source] Kết quả ngược chiều: mô phỏng bỏ ngẫu nhiên nhãn TREC DL rồi lấp bằng LLM cho tương quan cao — [arXiv 2405.04727](https://arxiv.org/abs/2405.04727) (chỉ abstract và kết quả tìm kiếm). Bỏ ngẫu nhiên khác với thiếu do pooling.

**Đo trên các cấu hình của dự án**
- [probe] 36 cấu hình khác nhau từ các gói v5.0-V44 và v5.1, 658 claim. Cột cuối: xếp hạng cấu hình trên nửa số claim rồi so với T1 ở nửa kia (500 lần chia).

  | Thước đo | Median \|t\| giữa hai cấu hình | Spearman với T1 | Dự báo T1 ở nửa claim kia |
  |---|---:|---:|---:|
  | T1 | 1.32 | 1.00 | **0.52** |
  | nDCG@10 | 1.25 | 0.91 | 0.50 |
  | DCG trên cả pool, không cắt | 2.03 | 0.67 | 0.48 |
  | B-pref | 1.31 | 0.74 | 0.45 |
  | R@2 | 1.06 | 0.77 | 0.41 |
  | AP trên condensed list | 3.92 | 0.43 | 0.35 |
  | R@5 | 0.83 | 0.82 | 0.34 |
  | R@10 | 0.92 | 0.66 | 0.33 |

- [probe] Trong bảng ở mục 1, gán nhãn 2 cho top 5 Qwen làm T1 giảm 0.0657 nhưng condensed T1 đổi +0.0001.

### Inferences
- [inference] AP condensed "nhạy" (|t| = 3.9) chủ yếu vì nó đo cỡ/recall của pool, không phải thứ hạng top 10. Nhạy hơn không có nghĩa là dự báo T1 tốt hơn.
- [inference] infAP không áp dụng đúng nghĩa: nhãn ở đây không phải mẫu ngẫu nhiên và không biết xác suất được chọn.
- [inference] B-pref trong T1 không trung hòa được nhãn thiếu, vì vẫn cắt ở top 10: abstract chưa nhãn đẩy gold ra khỏi top 10 thì B-pref cũng mất điểm.
- [inference] Bộ chẩn đoán nên báo cạnh T1, không dùng để chọn:
  1. Judged@10 và NEI@10, để thấy một cấu hình tăng vì khớp pool hay vì đẩy NEI xuống.
  2. DCG trên cả pool, để thấy cặp S/R có đang tiến lên dù chưa vào top 10.
  3. Chấm LLM **toàn bộ** top 10 (cả abstract đã có nhãn) của đúng hai cấu hình cuối, bằng mô hình không nằm trong pipeline, mù về cấu hình. Báo như phân tích phụ cho paper.

### Gaps
- Chưa mở toàn văn SIGIR 2007 "Alternatives to Bpref"; phần Sakai ở đây dựa trên bài 2009 đã đọc toàn văn.
- 36 cấu hình đều cùng họ, nên Spearman ở bảng trên không suy rộng cho hệ thống khác kiến trúc.

## 5. Chọn cấu hình với khoảng 658 claim và cùng bộ fold

### Takeaway
Mức phát hiện được thực tế là khoảng 0.008–0.011 T1 TB cho *một* phép so định trước. Với hàng chục phép so, cần khoảng 0.011–0.015. Dưới mức đó, nên gộp mô hình thay vì chọn mô hình.

### Cited Findings

**Văn liệu**
- [source] Urbano et al. (SIGIR 2019), 500 triệu p-value mô phỏng: t-test và permutation test giữ đúng mức sai số loại I — [arXiv 1905.11096](https://arxiv.org/abs/1905.11096).
- [source] Otero et al. (ECIR 2025): khi so nhiều hệ thống, Wilcoxon kèm Benjamini–Hochberg có power tốt nhất trong khi sai số loại I gần mức danh nghĩa — [arXiv 2501.03930](https://arxiv.org/abs/2501.03930). BH kiểm soát false discovery rate, không kiểm soát family-wise error.
- [source] Bouthillier et al. (MLSys 2021): nên ngẫu nhiên hóa càng nhiều nguồn biến thiên càng tốt. Chỉ đổi khởi tạo cho lợi nhỏ; đổi cách chia dữ liệu giảm sai số chuẩn nhiều hơn — [arXiv 2103.03098](https://arxiv.org/abs/2103.03098).
- [source] Dwork et al. 2015: dùng lại holdout một cách thích nghi dễ dẫn tới overfit chính holdout — [arXiv 1506.02629](https://arxiv.org/abs/1506.02629) (chỉ abstract và phần mở đầu).
- [source] Ladder (Blum & Hardt 2015): chỉ công nhận cải tiến khi vượt mức tốt nhất trước đó một khoảng đủ lớn là cách chống overfit leaderboard — [arXiv 1502.04585](https://arxiv.org/abs/1502.04585) (đọc abstract, phần mở đầu và mô tả thuật toán).

**Power đo trên OOF của dự án**

[probe] 58 cấu hình có thứ hạng khác nhau ở các gói v5.x, mọi cặp trừ RRF. Độ lệch chuẩn (SD) là của hiệu T1 theo claim, sau khi lấy trung bình AR và DE.

| Cặp cấu hình | SD hiệu | SE, n = 658 | MDE 80%, α = 0.05 hai phía | MDE, Bonferroni 20 phép so | MDE trên test, n = 176 |
|---|---:|---:|---:|---:|---:|
| Rất giống nhau (phân vị 10) | 0.074 | 0.0029 | 0.0081 | 0.0112 | 0.0156 |
| Điển hình (trung vị) | 0.101 | 0.0039 | 0.0110 | 0.0152 | 0.0213 |
| Khác nhiều (phân vị 90) | 0.129 | 0.0050 | 0.0141 | 0.0194 | 0.0272 |

- [probe] Tính riêng một ngôn ngữ: SD trung vị 0.127, MDE khoảng 0.014 trên OOF và 0.027 trên test.
- [probe] Tương quan giữa hiệu AR và hiệu DE của cùng claim có trung vị khoảng 0.23–0.25. Trung bình hai ngôn ngữ vì vậy giảm phương sai thật, nhưng phải bootstrap theo `claim_id`.
- [probe] Lạc quan do chọn: rút claim có hoàn lại, chọn cấu hình tốt nhất trong nhóm, đo trên claim không được rút. Lợi thế so với trung bình nhóm bị thổi phồng trung bình **0.0050** (khoảng 5–95%: −0.003 đến +0.014). Cấu hình "tốt nhất" thắng nhiều nhất chỉ trong 29% số lần rút.
- [probe] Max-T bằng cách đổi dấu theo claim: khi so 52 cấu hình với `V44 v4_ens`, |t| phải vượt 3.06 để đạt mức 5% cho cả họ. Cấu hình chính có Δ +0.0097, t = 2.59, p hiệu chỉnh 0.18.
- [probe] Trong gói v5.2, không cấu hình nào hơn cấu hình chính; chênh lớn nhất là `no_dense` +0.0003 (t = 0.14).

### Inferences
- **Sửa** ghi chú 2026-12-16, mục 5.3: ghi chú viết SD khoảng 0.05–0.10 và chênh dưới 0.004 "gần như không thể phân biệt". SD đo được là 0.07–0.13, và 0.004 chỉ là khoảng một SE; mức phát hiện đáng tin (80% power) cao gấp khoảng 2–3,5 lần.
- [inference] Với quy tắc hiện tại (CI 90% nằm trên 0), một cải tiến thật +0.004 chỉ được nhận khoảng 27% số lần khi SD = 0.10 và 40% khi SD = 0.074. Để có 80% power ở α = 0.05 cần khoảng 2,700–4,900 claim.
- [inference] Kết quả âm sát 0 (như rerank hai lượt +0.0021) vì vậy là "chưa đủ power", không phải "không có ích".
- [inference] p hiệu chỉnh 0.18 không lật lại L19. L19 là một phép so đặt trước trên cùng pool; họ 52 phép so ở đây rộng và hậu nghiệm. Nó cho thấy không nên chọn thêm cấu hình bằng cách quét bảng v5.
- [inference] Về OOF tăng nhiều hơn test từ v4-B đến v5.1:
  - AR: chênh giữa hai mức tăng là 0.020, với SE khoảng 0.0099 (test 0.0085, OOF 0.0050), tức khoảng 2 SE. DE: 0.004, khoảng 0.4 SE.
  - Trừ lạc quan do chọn khoảng 0.005 thì AR còn khoảng 1.5 SE. Dữ liệu khớp với "nhiễu cộng lạc quan do chọn"; chưa đủ để kết luận có overfit nặng hoặc lệch phân phối.
- [inference] Thêm seed và lặp lại cách chia fold chỉ giảm nhiễu do huấn luyện. Chúng không tăng số claim, nên MDE ở bảng trên là sàn gần đúng.

**Giao thức đề xuất đến 2027-01-04**
1. Chốt trước tối đa 2–3 phép so xác nhận trên `E4`. Mọi thứ khác là thăm dò.
2. Mỗi phép so: 10 seed đặt trước × 3 cách chia fold khác nhau theo `claim_id`, trung bình điểm theo claim **trước** khi bootstrap. Không coi các lần lặp là mẫu độc lập.
3. Dùng ít nhất hai cách chia fold chưa từng dùng để chọn. Feature fine-tune OOF (`bgeft`, `nliFT`) gắn với fold cũ; chia lại fold cho fusion mà không train lại chúng sẽ rò nhãn. Khi đó chỉ đổi seed, hoặc loại hai nhóm feature này khỏi phép kiểm tra lặp.
4. Nhận thay đổi khi CI 90% của Δ TB nằm trên 0 (sau Holm nếu có hơn một phép so) và không ngôn ngữ nào giảm quá 0.003.
5. Không đạt thì **gộp** cấu hình mới với cấu hình chính bằng trọng số cố định, hoặc giữ nguyên. Không chọn theo chênh dưới 0.004.
6. Tham số liên tục (trọng số fusion, λ): nested CV. Không dùng test để chọn.

### Gaps
- Chưa đo thành phần phương sai riêng do cách chia fold; chỉ có dao động seed ±0.001–0.003 trong ghi chú cũ [repo].
- MDE giả định xấp xỉ chuẩn và claim độc lập. Các claim gần trùng nội dung sẽ làm n hiệu dụng nhỏ hơn 658.
- Số 166 claim ở L13 và 176 claim ở trang luật không khớp nhau; nếu test chỉ tính khoảng 166 claim thì MDE test tăng khoảng 3%.

## 6. Nên làm gì

### Takeaway
Không thay đổi nhãn của fusion. Dành công sức còn lại cho tín hiệu mới (dưới dạng feature) và cho một giao thức chọn chặt hơn.

### Cited Findings

| Thay đổi | Bằng chứng | Rủi ro | Khuyến nghị |
|---|---|---|---|
| Giữ unjudged = 0 ở fusion | Mục 1 [probe] | Học thói quen gán nhãn; phải công khai | **Giữ** |
| Bỏ/giảm trọng số unjudged hạng cao ở fusion | −0.006 đến −0.010 [probe] | Mất T1 | **Không làm** |
| Nhãn giả dương ở fusion | −0.015 đến −0.066 [probe] | Mất T1; chép lại feature | **Không làm** |
| Điểm LLM relevance làm feature | L2, L16 [repo] | Trùng tín hiệu Qwen; tăng nhỏ hơn MDE | Làm nếu GPU rảnh, một phép so đặt trước |
| Reranker: nhãn LLM trước, nhãn người sau | [2504.05220](https://arxiv.org/abs/2504.05220): 38.6 → 39.3 MRR@10 | Tốn GPU theo fold; lợi bị ensemble hấp thụ | Ưu tiên thấp trước hạn nộp |
| Lọc false negative khi fine-tune reranker | [2505.16967](https://arxiv.org/abs/2505.16967): +0.8 nDCG@10 trên BEIR | Có thể không hiện trên gold thưa | Chỉ khi đã phải fine-tune lại |
| 10 seed, phép so đặt trước, gộp khi hòa | Mục 5 | Tốn CPU | **Làm** |
| LLM chấm toàn bộ top 10 của hai cấu hình cuối | Mục 4 | Circularity nếu dùng mô hình trong pipeline | Làm cho paper, không dùng để chọn |

### Inferences
- [inference] Phần 67% khoảng cách do abstract chưa nhãn không phải dư địa có thể lấy lại bằng xử lý nhãn. Các thử nghiệm ở mục 1 cho thấy mô hình hiện tại đã gần điểm tối ưu theo hướng này.

### Gaps
- Script và log của các probe nằm trong `outputs/label_probe/` (không vào git) (`plan.md`, `run.py`, `run.log`, `stats.py`, `disc.py`, `ext.py`). Muốn dẫn số này trong paper thì phải chuyển vào `scripts/paper/` và chạy lại.
