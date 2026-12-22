"""Ghép notebook v3 từ các file stage. Cách dùng: python notebooks/v3_src/build.py [đường dẫn đích]
Mặc định ghi đè notebooks/climatecheck-2027-v3.ipynb."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent

MD = {
"title": """# ClimateCheck 2027 · v3.0.0 — Notebook thí nghiệm score store + LTR

Notebook này cài đặt kiến trúc v3 trong [`docs/pipeline/2027/v3_structural_proposal.md`](../docs/pipeline/2027/v3_structural_proposal.md). **Không thay thế** hai mốc đối chứng V2.0.0 (1093128) và V2.1.0-baseline (1094812, `notebooks/climatecheck-2027.ipynb`).

Notebook chia làm hai tầng:

1. **Tầng GPU (mỗi thứ tính một lần, có cache):** các view truy vấn, một pool ứng viên cố định cho **mọi claim train và test**, rồi các scorer. Mỗi scorer chấm pool đúng một lần và lưu điểm thành một cột trong score store. Cache ghi theo shard 32 claim, nên nếu hết thời gian thì phiên sau chạy tiếp được từ chỗ dừng.
2. **Tầng CPU (nhiều thí nghiệm trong một lần chạy):** mỗi mục trong `EXPERIMENTS` là một cách kết hợp các cột: RRF không học, LightGBM LambdaRank hoặc logistic regression. Mỗi thí nghiệm được đánh giá bằng 5-fold GroupKFold theo `claim_id` trên toàn bộ train, so với mốc bằng paired bootstrap, và xuất một ZIP riêng.

Tầng GPU chỉ tính những scorer mà các thí nghiệm trong `RUN_EXPERIMENTS` cần. Muốn thêm thí nghiệm chỉ dùng cột đã có, chỉ cần thêm một mục vào `EXPERIMENTS` rồi chạy lại với `CACHE_IMPORT`; phần GPU được bỏ qua.

**Trạng thái:** đã cài đặt và mock-test (dữ liệu tổng hợp, model tí hon, CPU). **Chưa chạy trên dữ liệu thật**, chưa có số đo thời gian trên T4.
""",
"config": """## 1. Cấu hình

**Tầng GPU (mục A):**

- `VIEWS`: các view tiếng Anh của claim. View đầu tiên là view chính, dùng cho cross-encoder `_en`, NLI và cửa sổ bằng chứng. Mỗi view thêm 3 nhánh truy hồi (BM25 đầy đủ, BM25 từ hiếm, dense).
- `POOL_K`: kích thước pool. Với `VIEWS=["nllb600"]` và `POOL_K=280`, pool trùng fusion của v2 (sparse weight 0.40).
- Scorer có sẵn: `bge0` (BGE-reranker-v2-m3 zero-shot, view gốc và view tiếng Anh), `minilm` (MiniLM-L12, tiếng Anh), `qwen4` (Qwen3-Reranker-4B zero-shot, top `QWEN_POOL` của cascade), `nli0` (DeBERTa NLI zero-shot), `bgeft` (BGE fine-tune khớp Task 1, OOF), `nliFT` (NLI fine-tune, OOF).
- Cascade là RRF zero-shot của `bge0` và `minilm` với trọng số mặc định của v2. Cascade không học gì, chỉ dùng để chọn ứng viên cho các scorer đắt.

**Tầng CPU (mục B):** mỗi thí nghiệm là một `dict`:

| Khóa | Giá trị |
|---|---|
| `ranker` | `"rrf"`, `"lgbm"` hoặc `"logreg"` |
| `rrf` | danh sách `(cột, trọng số)`; cột `"pool"` là thứ tự pool |
| `qwen_weight` | trộn Qwen vào top `QWEN_POOL` như v2 (chỉ áp dụng cho `rrf`) |
| `features` | nhóm `retrieval`, `ret:<view>`, `meta`, `bge0`, `minilm`, `qwen`, `nli`, `nliFT`, `bgeft`, hoặc tên cột |
| `drop` | các cột cần bỏ |
| `label` | `"A"` (S/R=2, NEI=1, chưa annotation=0), `"SR"` hoặc `"B"` (mọi cặp có annotation là relevant) |
| `t2` | `"nli0"` hoặc `"nliFT"` |

**Lộ trình đề xuất (một tài khoản Kaggle, chạy tuần tự):**

1. **Phiên 1:** giữ nguyên cấu hình. Chạy toàn bộ scorer zero-shot và 9 thí nghiệm. Nếu có output `cc27-cache` của notebook ablation v2.2, gắn nó vào `CACHE_IMPORT` để dùng lại bản dịch, BM25 và vector corpus.
2. **Phiên 2:** gắn output phiên 1 vào `CACHE_IMPORT`, thêm `"rrf_ft_qwen", "ltr_ft", "ltr_ft_nliFT"` vào `RUN_EXPERIMENTS`. Chỉ phần fine-tune OOF được tính thêm.
3. **Phiên 3 (tùy chọn):** thêm `"nllb13"` hoặc `"llm_kw"` vào `VIEWS`. Pool thay đổi, nên mọi scorer phải chấm lại.

Chọn cấu hình theo OOF trên train (cột `Δref` có dấu `*`). Không chọn theo điểm Codabench.
""",
"env": """## 2. Chuẩn bị môi trường (không restart kernel)

Giữ nguyên PyTorch, CUDA và NumPy của Kaggle; chỉ cài thêm khi thiếu. Các ô `%%cc_stage` chỉ đăng ký mã. Ô cuối cùng chạy toàn bộ pipeline trong một Python process mới. Chọn **Run All**.
""",
"data": "## 3. Đọc corpus, claims và chia fold\nTự nhận diện schema như v2. v3 bắt buộc có TRAIN chính thức. Chia 5 fold theo `claim_id`: AR và DE của cùng claim luôn nằm cùng fold.",
"views": "## 4. View truy vấn\nNLLB (cache trùng tên với v2.2) và LLM tùy chọn. Prompt LLM chỉ yêu cầu dịch hoặc diễn đạt lại claim đã cho, không yêu cầu tìm hay nhớ lại claim gốc. Nếu LLM trả về chuỗi rỗng, dùng view NLLB thay thế và ghi số lần thay thế vào manifest.",
"retrieval": "## 5. Truy hồi nhiều nhánh\nBM25 (đầy đủ và từ hiếm) cho mỗi view, dense cho claim gốc và cho mỗi view. Ghi cả hạng lẫn điểm để làm feature.",
"pool": "## 6. Pool ứng viên cố định\nRRF có quota cho từng nhánh, tạo cho mọi claim train và test. Đường cong recall theo K trên train chỉ dùng để chẩn đoán, không dùng để chọn tham số.",
"scorers": "## 7. Score store: scorer zero-shot\nBGE và MiniLM chấm toàn bộ pool. Cascade zero-shot chọn top-N cho Qwen-4B và NLI. Mỗi scorer ghi shard `.npz` vào `cc27-cache/scores/<scorer>/`.",
"ft": "## 8. Fine-tune OOF (chỉ khi cần `bgeft` / `nliFT`)\nBGE học listwise: mỗi nhóm có 1 positive, một ít NEI và các negative chưa có annotation lấy từ hạng 20–200 của cascade. Trên T4×2, hai fold huấn luyện song song. State của từng fold được cache, nên nếu dừng giữa chừng thì phiên sau không phải học lại.",
"features": "## 9. Bảng feature\nGồm điểm thô của từng scorer; z-score, hạng phần trăm và khoảng cách tới top 1 trong cùng claim; hạng và điểm từng nhánh truy hồi; metadata. Cột NaN nghĩa là scorer không chấm cặp đó.",
"experiments": "## 10. Các thí nghiệm (CPU)\nLightGBM: với fold ngoài f, fold (f+1) dùng cho early stopping, các fold còn lại để huấn luyện. Test lấy trung bình 5 model. Paired bootstrap theo claim so mỗi thí nghiệm với `REFERENCE`.",
"task2": "## 11. Task 2\nBổ sung NLI cho các cặp top 10 chưa được chấm. Hiệu chỉnh window weight và neutral bias trên các cặp train có annotation. Macro-F1 end-to-end tính trên mọi cặp gold của train; cặp gold không vào top 10 tính là NEI.",
"export": "## 12. Xuất kết quả\nMỗi thí nghiệm xuất một ZIP (`predictions_ar.csv`, `predictions_de.csv`, schema giống v2). Manifest JSON chứa cấu hình, OOF và bootstrap. `v3_store/features.parquet` dùng để phân tích offline.",
"run": "## 13. Chạy pipeline\nNếu dừng vì hết `TIME_BUDGET_HOURS`, ô này không báo lỗi để bản Save Version vẫn giữ được cache. Phiên sau chỉ cần gắn output đó làm Input và điền `CACHE_IMPORT`.",
}

REGISTER = '''# Đăng ký các stage để chạy trong một Python process mới, không dùng module trong kernel.
from IPython import get_ipython

_CC_STAGES = {}


def _cc_stage(line, cell):
    name = line.strip()
    compile(cell, f"<climatecheck:{name}>", "exec")
    _CC_STAGES[name] = cell
    print(f"Đã chuẩn bị stage: {name}")


get_ipython().register_magic_function(_cc_stage, magic_kind="cell", magic_name="cc_stage")
'''

LAYOUT = [
    ("md", "title"), ("md", "config"), ("code", REGISTER), ("file", "01_config.py"),
    ("md", "env"), ("file", "setup_env.py"), ("file", "02_imports.py"),
    ("md", "data"), ("file", "03_data.py"), ("md", "views"), ("file", "04_views.py"),
    ("md", "retrieval"), ("file", "05_retrieval.py"), ("md", "pool"), ("file", "06_pool.py"),
    ("md", "scorers"), ("file", "07_scorers.py"), ("md", "ft"), ("file", "08_finetune_oof.py"),
    ("md", "features"), ("file", "09_features.py"), ("md", "experiments"), ("file", "10_experiments.py"),
    ("md", "task2"), ("file", "11_task2.py"), ("md", "export"), ("file", "12_export.py"),
    ("md", "run"), ("file", "runner.py"),
]


def lines(text):
    text = text.rstrip("\n")
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


cells = []
for kind, ref in LAYOUT:
    if kind == "md":
        cells.append({"cell_type": "markdown", "metadata": {}, "source": lines(MD[ref])})
    else:
        source = ref if kind == "code" else (HERE / ref).read_text(encoding="utf-8")
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines(source)})

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
for i, cell in enumerate(cells):
    cell["id"] = f"cc27v3-{i:02d}"
target = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "climatecheck-2027-v3.ipynb"
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("Đã ghi", target, len(cells), "ô")
