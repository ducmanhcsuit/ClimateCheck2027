# ClimateCheck 2027

Hệ thống tham gia ClimateCheck 2027 trên Codabench: tìm abstract khoa học cho claim về khí hậu bằng tiếng Đức và tiếng Ả Rập Levantine, rồi gán nhãn từng cặp.

## English summary

- **Submission:** `final_dlrel_dl4t2`, Codabench ID 1216802 (the same package was first submitted as 1214605).
- **Retrieval:** sparse, dense, ColBERT, graph and generated-query branches, merged into one candidate pool.
- **Task 1 ranking:** LightGBM and logistic regression over retrieval and cross-encoder scores, including a fine-tuned MiniLM, Qwen3.6-27B evidence ratings and a fine-tuned DeBERTa-v3-large. The last two only re-rank the top 20 of each list.
- **Task 2 labels:** logistic regression over the label probabilities of Qwen3.6-27B and a fine-tuned four-class DeBERTa-v3-large.
- **Claim translation:** NLLB, plus a second translation produced by Claude. The original English claims are never used.
- **Use of the other language:** the Arabic predictions are those of our German system for the same `claim_id`. The German predictions read only the German claim. Our last submission that does not use the other language is `final_dlrel3`; see [the section below](#dùng-claim-của-ngôn-ngữ-kia).
- **Selection:** the ranking was chosen by Codabench score over two alternatives; see [how the configuration was chosen](#cách-chọn-cấu-hình).
- **Reproduction:** notebooks run on Kaggle (T4 x2); the last steps run locally on CPU. Intermediate score files are not in this repository, and a full run from scratch has not been tested.

## Bài toán

- **Task 1 — Abstract Retrieval:** nhận claim tiếng Đức hoặc tiếng Ả Rập Levantine và xếp hạng tối đa 10 abstract khoa học bằng tiếng Anh.
- **Task 2 — Claim Verification:** với các cặp claim–abstract, dự đoán `Supports`, `Refutes` hoặc `Not Enough Information`.

## Hệ thống đang nộp

Gói `final_dlrel_dl4t2` (v5.43.0), submission 1216802, sha256 `2824970d97071bc0b452dae5d781e37a2f0d1e11287574ec8526ffd09b8bc2f6`. Đây là lần nộp lại của bài 1214605.

1. **Truy hồi:** các nhánh BM25, SPLADE, dense, ColBERT, đồ thị và truy vấn sinh, gộp thành pool `E4` (notebook 00–06).
2. **Xếp hạng nền (`mlft_full`):** LightGBM và hồi quy logistic gộp điểm của các nhánh và cross-encoder, có MiniLM tinh chỉnh và bản dịch claim thứ hai (notebook 08).
3. **Xếp lại top 20 (`dlrel`):** thêm vào hai ranker đó mức bằng chứng 0–9 do Qwen3.6-27B chấm và điểm của DeBERTa-v3-large tinh chỉnh, một seed (notebook 22, 23, 25, 26).
4. **Thứ hạng DE** là thứ hạng của `dlrel` cho claim tiếng Đức. **Thứ hạng AR** lấy nguyên thứ hạng đó theo cùng `claim_id`.
5. **Nhãn Task 2:** hồi quy logistic trên xác suất nhãn của Qwen3.6-27B (`q27c`) và của DeBERTa-v3-large học bốn lớp (`dl4`, trung bình hai seed), học trên claim train tiếng Đức (notebook 17, 33). Nhãn AR cũng lấy nguyên từ DE.

Dự đoán của hai ngôn ngữ giống hệt nhau nên điểm cũng bằng nhau:

| AR = DE | T1 | T2 |
|---|---|---|
| Train, OOF 5 fold | 0.4828 | 0.5999 |
| Test, Codabench | 0.5623 | 0.5701 |

T1 là trung bình của Recall@2, Recall@5, Recall@10 và B-Pref. T2 là end-to-end macro-F1.

### Cách chọn cấu hình

Các thành phần được chọn trên train. Riêng thứ hạng cuối cùng được **chọn theo điểm Codabench**, ở hai chỗ:

- **`dlrel` (một seed) thay vì `dlrel3` (ba seed):** trên train hai bản gần như bằng nhau (T1 DE 0.4828 và 0.4831); trên test `dlrel` cao hơn (0.5623 và 0.5563).
- **Nộp lại gói này thay cho `final_dlrel_bide` (1216800):** bản đó xếp DE bằng ba seed và có thêm điểm tính từ claim tiếng Ả Rập. Trên train nó hơn `dlrel3` 0.0048, CI 95% [−0.0037, +0.0135], nên chưa coi là tăng; trên test T1 DE của nó thấp hơn gói này (0.5601 và 0.5623).

Vì vậy điểm test ở trên có thể hơi lạc quan.

### Dùng claim của ngôn ngữ kia

Claim AR và DE là các bản song song, chung `claim_id`. Hệ thống đang nộp chỉ dùng điều này cho AR:

- **AR:** dự đoán không đọc claim tiếng Ả Rập; đó là dự đoán của hệ thống tiếng Đức.
- **DE:** khi dự đoán chỉ đọc claim tiếng Đức, ở cả thứ hạng lẫn nhãn.

Repo chưa có văn bản của ban tổ chức cho phép cách dùng này. Kết quả của hệ thống chỉ dùng claim của chính ngôn ngữ cần dự đoán là hai bài nộp dưới đây:

| Test, Codabench | T1 AR | T1 DE | T2 AR | T2 DE |
|---|---|---|---|---|
| `final_dlrel3` (bài nộp cuối không dùng claim ngôn ngữ kia) | 0.5239 | 0.5563 | 0.5601 | 0.5705 |
| `final_dlrel` | 0.5243 | 0.5623 | 0.5562 | 0.5705 |

## Chạy lại

Mỗi notebook tự chứa mã, tải lên Kaggle là chạy, không cần clone repo. Input của từng notebook ghi ở ô đầu và trong [danh sách notebook](notebooks/README.md).

**A. Trên Kaggle**

| Bước | Notebook | Kết quả cần giữ | Thời gian đã đo |
|---|---|---|---|
| 1 | 00–06, theo [hướng dẫn chạy](docs/experiments/v5_notebooks.md) | dữ liệu chung, các nhánh, pool | |
| 2 | [`08`](notebooks/08_rerank_verify_submit.ipynb), `PHIEN = "D"` | `v5_store/features.parquet`, cache điểm | 2,5 giờ T4 x2, khi có đủ cache |
| 3 | [`17`](notebooks/17_exp_t2_llm_large.ipynb), [`18`](notebooks/18_exp_t2_nli_large.ipynb) | `q27c.jsonl`, `dlft.jsonl` | 17: khoảng 5,2 giờ T4 x2 |
| 4 | [`22`](notebooks/22_exp_rel27_rank.ipynb), lượt một | `rel27_pairs.json` | |
| 5 | [`23`](notebooks/23_exp_rel27_score.ipynb), `PART = "A"` và `"B"` | `rel27.jsonl`, `q27c_rel27.jsonl` | 9 giờ T4 x2 mỗi nửa |
| 6 | [`25`](notebooks/25_exp_dlrel_score.ipynb), thêm `SEED=27` vào `CONFIG` | `dlrel.jsonl` | 3,6 giờ T4 x2 (seed 27) |
| 7 | `22` lượt hai, rồi [`24`](notebooks/24_exp_final_rel27.ipynb) | cache và `submissions/` | 45 phút CPU; 2,7 giờ T4 x2 |
| 8 | [`26`](notebooks/26_exp_dlrel_rule.ipynb), rồi [`28`](notebooks/28_exp_final_cpu.ipynb) | `exp_E4_final_dlrel.zip`, `oof_*.parquet` | 28: 1,7 giờ CPU |
| 9 | [`33`](notebooks/33_exp_dl4_score.ipynb), `SEED` 27 và 127 | `dl4.jsonl` của từng seed | 3,6 giờ T4 x2 (seed 27) |

**B. Tại máy, chỉ cần CPU**

Cần Python với `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `lightgbm` (đã chạy với Python 3.14, scikit-learn 1.8.0, lightgbm 4.7.0). Đặt output Kaggle đúng các đường dẫn sau, vì script đọc đường dẫn cố định:

| Output | Đường dẫn |
|---|---|
| `submissions/` của notebook 28 | `outputs/dlrel/nb28/submissions/` |
| `q27c.jsonl` của notebook 17 | `outputs/llm_gate/t2/` |
| `labeling/` của notebook 23, nửa A và B | `outputs/rel27/nb23a/labeling/`, `outputs/rel27/nb23b/labeling/` |
| `dl4.jsonl` của notebook 33, seed 27 và 127 | `outputs/dl4/s27/labeling/`, `outputs/dl4/gop/s127/work/labeling/` |

Chạy từ thư mục gốc của repo:

```bash
# 1. AR = dự đoán DE của final_dlrel
python scripts/rerank_trial/ar_from_de.py --run outputs/dlrel/nb28/submissions --name final_dlrel

# 2. Nhãn Task 2 từ q27c + dl4. Gói nộp cuối: outputs/nop/final_dlrel_dl4t2_v5.43.0.zip
python scripts/rerank_trial/t2_dl4_zip.py --name final_dlrel_dl4t2 \
  --source outputs/nop/final_dlrel_arde_v5.38.0.zip --gold outputs/dlrel/nb28/submissions \
  --q27c outputs/llm_gate/t2/q27c.jsonl outputs/rel27/nb23a/labeling/q27c_rel27.jsonl outputs/rel27/nb23b/labeling/q27c_rel27.jsonl \
  --dl4 outputs/dl4/s27/labeling/dl4.jsonl outputs/dl4/gop/s127/work/labeling/dl4.jsonl
```

**Giới hạn khi chạy lại**

- **Chưa thử chạy lại toàn bộ từ đầu.** Với các file điểm đã lưu, hai bước của phần B cho lại đúng sha256 của gói đã nộp (kiểm ngày 2027-01-02).
- Các file điểm trung gian ở hai bảng trên không nằm trong repo.
- Học lại ranker trên loại máy khác có thể lệch T1 khoảng 0.001.
- Thời gian của notebook 08 và 24 tính khi có cache điểm của các lượt trước. Không có cache thì lâu hơn nhiều.
- Bản dịch claim do Claude tạo và xác suất nhãn của Qwen3.5-9B đã đi kèm trong `src/climatecheck/rerank/data/`.

Các notebook 07, 09–16, 19–21, 27, 29–32 và 34 là thí nghiệm, không thuộc hệ thống đang nộp. Xem thêm [pipeline](PIPELINE.md) và nhật ký kết quả [`PROGRESS.md`](PROGRESS.md).

## Cấu trúc

```text
notebooks/00…08_*.ipynb  Chín notebook của pipeline (sinh tự động, không sửa tay)
notebooks/09…34_*.ipynb  Hai mươi sáu notebook chạy riêng; 17, 18, 22–26, 28 và 33 thuộc hệ thống đang nộp (sinh tự động)
notebooks/archive/       Notebook và mã nguồn V2–V4, giữ nguyên làm mốc
src/climatecheck/
  common/                Cấu hình, dữ liệu dùng chung, hợp đồng Parquet, encoder, LLM
  preprocessing/         Notebook 00
  retrieval/             Notebook 01–05
  fusion/                Notebook 06 (fuse) và 07 (agent)
  rerank/                Notebook 08 và phần lớn notebook 09–28: xếp hạng, gán nhãn, tạo gói
  labeling/              Chấm điểm bằng LLM và tinh chỉnh DeBERTa (notebook 17, 18, 23, 25, 33…)
  pipeline/              Profiler
scripts/build_notebooks.py   Sinh notebook từ src/
scripts/package_vectors.py   Đóng gói vector corpus có sẵn thành Kaggle Dataset
scripts/paper/           Bảng và phân tích cho paper
scripts/rerank_trial/    Phép thử tại máy, và hai script tạo gói đang nộp (mục Chạy lại, phần B)
scripts/llm_gate/, dense_trial/, pool_recall/   Phép thử tại máy
scripts/pool_a/          Mã dùng chung của các phép thử tại máy
tests/mock/              Chạy thử notebook trên CPU bằng dữ liệu giả
docs/                    Thể lệ, hướng dẫn, nghiên cứu, tư liệu paper
data/, outputs/          Dữ liệu và kết quả chạy cục bộ (không commit)
```

## Kiểm thử

```bash
python tests/mock/make_mock.py outputs/mock_v5
python tests/mock/run_notebooks.py outputs/mock_v5 full
```

## Ràng buộc cần giữ

- Chỉ dùng claim tiếng Đức hoặc tiếng Ả Rập làm đầu vào. Không dùng claim tiếng Anh gốc và không dò ngược về claim tiếng Anh.
- Task 1 trả tối đa 10 abstract liên quan cho mỗi claim; Task 2 cần dự đoán một trong ba nhãn nêu trên.
- Phải công khai mã nguồn đã nộp và gửi liên kết mã nguồn theo hạn của shared task.
- Đối chiếu định dạng file nộp với tab **Get Started/Files** của Codabench trước khi nộp.

Xem `docs/competition.md` để biết các nguồn dữ liệu và mốc thời gian đã ghi nhận.

## Tài liệu kế hoạch ban đầu

[`docs/pipeline/2027/execution_plan.md`](docs/pipeline/2027/execution_plan.md) và [`configs/pipeline_2027.yaml`](configs/pipeline_2027.yaml) là kế hoạch stage trước V2, giữ làm lịch sử. Notebook V5 không đọc các tệp cấu hình này; cấu hình nằm ở ô `CONFIG` của từng notebook.

## Giấy phép

Mã nguồn: [MIT](LICENSE). Dữ liệu phái sinh từ ClimateCheck-CL và phần dữ liệu nhúng trong notebook: CC BY-NC 4.0, xem [`DATA_LICENSE.md`](DATA_LICENSE.md), gồm cả giấy phép của các mô hình.
