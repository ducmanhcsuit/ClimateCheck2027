"""Ghép notebook v4.4.1 từ các file stage. Cách dùng: python notebooks/v4_src/build.py [đường dẫn đích]
Mặc định ghi notebooks/climatecheck-2027-v4-4-1.ipynb. Không ghi đè climatecheck-2027-v4.ipynb: tệp đó là mã v4.0.0
đúng như đã chạy phiên A-D; climatecheck-2027-v4-1.ipynb (LLM Task 2), climatecheck-2027-v4-2.ipynb (qwenft) và
climatecheck-2027-v4-3.ipynb (số liệu cho paper) và climatecheck-2027-v4-4.ipynb (v4.4.0, đã chạy Kaggle) cũng giữ nguyên."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent

MD = {
"title": """# ClimateCheck 2027 · v4.4.1 — pool ứng viên có jina-embeddings-v5

**v4.4.1 (19-12-2026):** sửa lỗi nạp model khi fine-tune `qwenft` trên hai GPU (`Cannot copy out of meta tensor`); mặc định chạy thêm `v4_ens_llm`, ba thí nghiệm `_qft` và `v4_ens_qft_llm` trên pool jina.

**v4.4.0 (19-12-2026):** thay phần mở rộng pool của phiên B (120 ứng viên RRF + láng giềng) bằng 120 ứng viên do nhánh dense `jina-embeddings-v5-text-small` giúp tìm ra. Kết quả truy hồi jina đã tính local và đọc từ `cc27-jina5s-branches.npz`. Điểm của các phiên trước được dùng lại cho cặp trùng. Scorer, feature và ranker không đổi. Các thí nghiệm v4.1–v4.3 bên dưới vẫn có trong mã nhưng không nằm trong `RUN_EXPERIMENTS` mặc định.

**v4.3.0 (19-12-2026):** mặc định chạy `v4_ens_llm` (v4.1) cùng ablation bỏ nhóm feature `prior` (`ltr_v4_np`, `logreg_v4_np`, `v4_ens_np`). Thêm CI cho Task 2 (`stack` so với `nliFT`) và xuất dự đoán OOF từng claim (`oof_top10`, `oof_gold`) vào gói tải về. Thuật toán, cờ GPU và cache không đổi. `qwenft` (v4.2) vẫn có trong mã, muốn chạy thì thêm vào `RUN_EXPERIMENTS`.

**v4.2.0 (19-12-2026):** scorer mới `qwenft`: Qwen3-Reranker-4B + LoRA, học theo fold, chấm top 30 của cascade học được. Thí nghiệm `v4_ens_qft` = `v4_ens` + nhóm feature `qwenft`. Có cổng dừng sớm sau 2 fold. Bộ gán nhãn LLM của v4.1 vẫn có trong mã nhưng không nằm trong `RUN_EXPERIMENTS` mặc định.

**v4.1.0 (18-12-2026):** thêm bộ gán nhãn Task 2 bằng LLM (`Qwen/Qwen3-4B-Instruct-2507`, zero-shot, đáp án A/B/C) làm feature cho stacking (`t2="stack_llm"`, thí nghiệm `v4_ens_llm`). Thứ hạng giữ nguyên v4 phiên B; chỉ LLM là chấm mới. Mã v4.0.0 đúng như đã chạy nằm ở `notebooks/climatecheck-2027-v4.ipynb`.

Notebook này nâng cấp v3 (`notebooks/climatecheck-2027-v3.ipynb`). Mô tả và số đo offline: [`docs/experiments/v4_notebook.md`](../docs/experiments/v4_notebook.md). **Không thay thế** hai mốc đối chứng V2.0.0 (1093128) và V2.1.0-baseline (1094812), cũng không ghi đè notebook v3.

Kiến trúc hai tầng giữ như v3: tầng GPU chấm mỗi scorer một lần vào score store (cache theo shard), tầng CPU chạy nhiều thí nghiệm trên score store, đánh giá bằng 5-fold theo `claim_id`.

Thay đổi của v4:

1. **Tầng CPU (đã đo offline trên cache v3 phiên 3, không tốn GPU):** nhóm feature `prior` (abstract từng có annotation với claim train khác / claim láng giềng, lồng theo fold), LightGBM 5 seed, ensemble LightGBM + logistic regression (`v4_ens`), Task 2 bằng stacking OOF (`t2="stack"`).
2. **Tầng GPU (tùy chọn, mặc định tắt, chưa chạy thật):** mở rộng pool (`POOL_EXT_K`, `NN_POOL_CLAIMS`), cascade học được (`STAGE1`) và Qwen trên bản dịch (`QWEN_EN_POOL`). Mọi điểm đã có trong cache được giữ; chỉ cặp mới được chấm (delta).

**Trạng thái (18-12-2026):** phiên A đã chạy Kaggle (RUN_ID `cc27-v4.0.0-20261217T173610257236Z`) và đã nộp: `v4_ens` Codabench T1 AR 0.4383, Task 2 AR 0.5040 / DE 0.5215. Phần GPU (phiên B) mới mock-test.
""",
"config": """## 1. Cấu hình

**v4.4 (pool jina):** cần hai Input ngoài dữ liệu cuộc thi: (1) output phiên D, điền vào `CACHE_IMPORT`; (2) Dataset **riêng tư** chứa `cc27-jina5s-branches.npz` (notebook tự tìm). Giữ nguyên các cờ. Dòng `Recall pool gốc → pool v4` phải ra khoảng 0.795 / 0.840 (AR / DE). Quay về pool phiên B: `JINA_POOL=0`, `POOL_EXT_K=400`, `NN_POOL_CLAIMS=20`.

**v4.3 (ước lượng ≈ 1.5 giờ, chưa đo):** gắn output phiên B hoặc phiên sau nó làm Input, điền `CACHE_IMPORT`, giữ nguyên các cờ. Chỉ LLM Task 2 là chấm mới. `v4_ens` phải ra đúng OOF phiên B (T1 0.3837 / 0.4176).

**v4.2 (phiên `qwenft`, ước lượng ≈ 7.5 giờ; ≈ 2.5 giờ nếu cổng dừng sớm không đạt):** gắn output phiên B hoặc phiên sau nó làm Input, điền `CACHE_IMPORT`, giữ nguyên các cờ phiên B. Hết `TIME_BUDGET_HOURS` thì chạy lại với output của chính phiên đó: fold đã học và shard đã chấm được giữ. Xem dòng `Cổng qwenft` và `T1 OOF v4_ens_qft so với v4_ens` trong log.

**Phiên A (đã chạy 17-12-2026, ≈ 40–60 phút):** gắn output v3 phiên 3 (`cc27-cache`) vào `CACHE_IMPORT`, đặt mọi cờ GPU = tắt (`POOL_EXT_K=0`, `NN_POOL_CLAIMS=0`, `STAGE1=False`, `QWEN_EN_POOL=0`). Mọi scorer lấy từ cache; chỉ chạy lại truy hồi và tầng CPU. Xuất ZIP của `v4_ens` (cấu hình chính) cùng các mốc.

**Phiên B (≈ 4.5–5 giờ):** gắn output phiên A làm Input và điền `CACHE_IMPORT`; đặt `JINA_POOL=0`, `POOL_EXT_K=400`, `NN_POOL_CLAIMS=20`, `STAGE1=True` (`QWEN_EN_POOL=30` nếu còn thời gian). Chỉ cặp mới được chấm. Bỏ trống `CACHE_IMPORT` khi cờ đang bật sẽ báo lỗi ngay.

Khi chạy xong, mọi ZIP nộp bài + manifest + `pipeline.log` được gói trong `/kaggle/working/submissions-<RUN_ID>.zip`: chỉ cần tải tệp này.

Khóa của một thí nghiệm:

| Khóa | Giá trị |
|---|---|
| `ranker` | `"rrf"`, `"lgbm"`, `"logreg"` hoặc `"ens"` (trung bình hạng của `members`) |
| `features` | nhóm `retrieval`, `ret:<view>`, `meta`, `prior`, `bge0`, `minilm`, `qwen`, `nli`, `nliFT`, `bgeft`, `qwenft` (v4.2), hoặc tên cột |
| `label` | `"A"`, `"SR"` hoặc `"B"` |
| `seeds` | số seed LightGBM (mặc định 1 = như v3) |
| `t2` | `"nli0"`, `"nliFT"`, `"stack"` hoặc `"stack_llm"` (v4.1) |

Chọn cấu hình theo OOF trên train. Không chọn theo điểm Codabench.
""",
"env": """## 2. Chuẩn bị môi trường (không restart kernel)

Giữ nguyên PyTorch, CUDA và NumPy của Kaggle; chỉ cài thêm khi thiếu. Các ô `%%cc_stage` chỉ đăng ký mã. Ô cuối cùng chạy toàn bộ pipeline trong một Python process mới. Chọn **Run All**.
""",
"data": "## 3. Đọc corpus, claims và chia fold\nNhư v3. Chia 5 fold theo `claim_id`: AR và DE của cùng claim luôn nằm cùng fold.",
"views": "## 4. View truy vấn\nNhư v3. Mặc định `nllb13` để trùng cache v3 phiên 3.",
"retrieval": "## 5. Truy hồi nhiều nhánh\nNhư v3.",
"pool": "## 6. Pool ứng viên và prior\n`POOL_BASE` giữ đúng pool v3 (280) để dùng lại cache. Phần mở rộng (tùy chọn): ứng viên hạng 280..`POOL_EXT_K` của fusion và abstract có annotation của claim train láng giềng (ngoài fold). v4.4: `JINA_POOL` ứng viên do logistic regression ngoài fold chọn từ 4 nhánh cũ và 2 nhánh jina. `PriorIndex` tính feature prior lồng theo fold.",
"scorers": "## 7. Score store: scorer zero-shot, cascade học được\nMỗi scorer chấm theo lớp: lớp đầu là kế hoạch shard của v3 (lấy từ cache), lớp sau chỉ chấm cặp mới. v4.4: cặp mới đã được phiên trước chấm thì lấy lại điểm từ shard cũ. `STAGE1` (tùy chọn) là LightGBM OOF trên feature rẻ, chọn thêm ứng viên cho Qwen/NLI/BGE-ft; thứ hạng được cache.",
"ft": "## 8. Fine-tune OOF (`bgeft` / `nliFT` / `qwenft`)\n`qwenft` (v4.2): LoRA trên 12 layer cuối của Qwen3-Reranker-4B, loss listwise, 2 fold đầu làm cổng dừng sớm.\n\nNhư v3; state của từng fold lấy từ cache. Cặp mới (nếu mở rộng pool) được chấm bằng đúng các model fold đó.",
"features": "## 9. Bảng feature\nNhư v3, thêm `pool_src` khi pool được mở rộng. Feature của scorer chỉ lấy ở tập cặp được chọn theo cùng một quy tắc cho train và test.",
"experiments": "## 10. Các thí nghiệm (CPU)\nNhư v3, thêm nhóm `prior` (ghép theo từng model fold), nhiều seed và ranker `ens`.",
"task2": "## 11. Task 2\n`nli0`/`nliFT`: hiệu chỉnh như v3. `stack`: logistic regression 3 lớp OOF trên xác suất NLI, điểm reranker và hạng. `stack_llm` (v4.1): như `stack`, thêm xác suất A/B/C của LLM; bootstrap theo claim so với `stack` cùng thứ hạng.",
"export": "## 12. Xuất kết quả\nMỗi thí nghiệm một ZIP (schema như v2/v3). Manifest JSON chứa cấu hình, OOF và bootstrap so với `REFERENCE` (`ltr_ft_nliFT`). `v4_store/features.parquet` dùng để phân tích offline.",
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
    cell["id"] = f"cc27v44-{i:02d}"
target = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "climatecheck-2027-v4-4-1.ipynb"
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("Đã ghi", target, len(cells), "ô")
