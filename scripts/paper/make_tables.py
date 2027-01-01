"""Sinh docs/paper/tables.md từ manifest (outputs/manifests/), EDA và docs/paper/data/codabench.csv.

Chạy từ thư mục gốc repo: python scripts/paper/make_tables.py
Mọi số trong tables.md đều do script này tạo ra; không sửa tay. Thêm run mới: thêm một dòng vào RUNS
và các dòng tương ứng vào codabench.csv. Script dừng nếu số liệu tự mâu thuẫn.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "outputs/manifests"
OUT = ROOT / "docs/paper/tables.md"
RUNS = {  # nhãn -> (file manifest, mô tả)
    "v3-S3": ("manifest-cc27-v3.0.0-20261215T114613098033Z.json", "pool 280"),
    "v4-A": ("manifest-cc27-v4.0.0-20261217T173610257236Z.json", "pool 280, thêm tầng v4"),
    "v4-B": ("manifest-cc27-v4.0.0-20261217T191701151942Z.json", "pool 400 + láng giềng 20 + stage 1 (chính)"),
    "v4-C": ("manifest-cc27-v4.0.0-20261218T014612802861Z.json", "như B, POOL_EXT_K=600"),
    "v4-D": ("manifest-cc27-v4.0.0-20261218T103223719340Z.json", "như B, QWEN_EN_POOL=30"),
    "v4.1": ("manifest-cc27-v4.1.0-20261219T030731400450Z.json", "như B, thêm LLM gán nhãn Task 2"),
    "v4.3": ("manifest-cc27-v4.3.0-20261219T030338952774Z.json", "như B, thêm LLM Task 2 và ablation bỏ prior"),
    "v4.4": ("manifest-cc27-v4.4.0-20261219T051838683230Z.json", "pool 280 + 120 ứng viên jina + stage 1"),
    "v5-V44": ("manifest-cc27-v5.0.0-V44-20261220T073632306908Z.json", "pool V44 của notebook 06 (cùng 6 nhánh với v4.4), thêm LLM Task 2 và qwenft"),
    "v5-E4": ("manifest-cc27-v5.0.0-E4-20261220T193601532899Z.json", "pool E4 của notebook 06 (16 nhánh), LLM Task 2, không qwenft"),
    "v5.1-E4": ("manifest-cc27-v5.1.0-E4-20261221T100257800027Z.json", "như v5-E4, thêm feature hạng/điểm của 12 nhánh mới (`_br`)"),
    "v5-E5": ("manifest-cc27-v5.0.0-E5-20261221T091401593957Z.json", "pool E5 của notebook 07 (E4 + ứng viên của agent)"),
    "v5.1-V44": ("manifest-cc27-v5.1.0-V44-20261221T152312217075Z.json", "như v5-V44 không qwenft, `_br` chỉ có feature của 2 nhánh jina"),
    "v5.1-E1": ("manifest-cc27-v5.1.0-E1-20261221T152630788227Z.json", "pool E1 (sparse + dense + graph), `_br` có feature của 7 nhánh"),
    "v5.1-E5": ("manifest-cc27-v5.1.0-E5-20261221T104131413109Z.json", "như v5-E5, `_br` có feature của 12 nhánh mới và agent"),
    "v5.1-E5_control": ("manifest-cc27-v5.1.0-E5_control-20261221T104245306867Z.json", "E4 + cùng số ứng viên thêm như E5, lấy theo fusion, không dùng LLM; `_br` có feature của 12 nhánh"),
    "v5.2-E4": ("manifest-cc27-v5.2.0-E4-20261221T174436133087Z.json", "như v5.1-E4, thêm `no_*`: bỏ feature của một họ nhánh"),
    "v5.3-E4": ("manifest-cc27-v5.3.1-E4-20261222T201011205082Z.json", "như v5.1-E4, 10 seed (`br_s10`), thêm feature từ bản dịch AR thứ hai (`mt2`, `mt2_late`)"),
    "v5.5-E4": ("manifest-cc27-v5.5.0-E4-20261223T210144577539Z.json", "như v5.3-E4, thêm điểm BGE, NLI và Qwen3-Reranker-4B trên bản dịch AR thứ hai (`mt2_full`)"),
    "v5.6-E4": ("manifest-cc27-v5.6.0-E4-20261224T234815170518Z.json", "như v5.3-E4, thêm feature từ bản dịch DE thứ hai (`mt2_de`)"),
    "v5.9-E4": ("manifest-cc27-v5.9.0-E4-20261226T000853390843Z.json", "như v5.6-E4, thêm điểm MiniLM tinh chỉnh (`mlft`); nhãn Task 2 từ Qwen3.5-9B trên thứ hạng `mt2` (`t2_q9`)"),
    "v5.9C-E4": ("manifest-cc27-v5.9.0-E4-20261226T035413066268Z.json", "như v5.3-E4, nhãn Task 2 từ Qwen3-14B NF4 trên thứ hạng `mt2` (`t2_strong`)"),
    "v5.9B-E4": ("manifest-cc27-v5.9.0-E4-20261226T061538083679Z.json", "như v5.3-E4, thêm `qwenft` và rerank hai lượt trên nền `mt2` (`mt2_combo`)"),
    "v5.10-E4": ("manifest-cc27-v5.10.0-E4-20261226T112518166953Z.json", "như v5.9-E4; `final` là thứ hạng `mlft` với nhãn Task 2 từ Qwen3.5-9B; `mlft_full` thêm bốn scorer trên bản dịch AR thứ hai"),
    "v5.12-E4": ("manifest-cc27-v5.12.0-E4-20261226T210230152232Z.json", "như v5.10-E4, thêm `final_full`: thứ hạng `mlft_full` với nhãn Task 2 từ Qwen3.5-9B"),
    "v5.11-E4": ("manifest-cc27-v5.11.1-E4-20261226T220300111488Z.json", "như v5.9-E4, thêm feature của 5 nhánh chạy trên bản dịch AR thứ hai vào `mlft` (`mlft_br`)"),
    "v5.13-E4": ("manifest-cc27-v5.13.0-E4-20261226T220128897774Z.json", "như v5.9-E4, lặp lại `mlft` với seed tinh chỉnh 127 và 227 (`mlft_s127`, `mlft_s227`)"),
    "v5.14-E4": ("manifest-cc27-v5.14.0-E4-20261226T222037204532Z.json", "như v5.6-E4, ablation 4 cột MiniLM của bản dịch thứ hai (`ml_only`: chỉ thêm 4 cột đó vào `br_s10`; `ml_rest`: `mt2_de` bỏ 4 cột đó); nhãn Task 2 của hai bản này từ NLI, không dùng LLM"),
    "v5.15-E4": ("manifest-cc27-v5.15.0-E4-20261227T073730663699Z.json", "như v5.10-E4, ablation sáu nhóm feature của `mlft_full` (`ab_*`); nhãn Task 2 của các bản `ab_*` từ NLI, không dùng LLM"),
    "v5.16-E4": ("manifest-cc27-v5.16.0-E4-20261227T073807429310Z.json", "như v5.10-E4, lặp lại `mlft` và `mlft_full` với seed tinh chỉnh 127 và 227 (học lại, không dùng trọng số của v5.13-E4)"),
    "v5.21-E4": ("manifest-cc27-v5.21.0-E4-20261227T212658907935Z.json", "như v5.10-E4, `mlft_full_deep*`: MiniLM tinh chỉnh với negative ở hạng 100–280 thay cho 20–200, seed 127 và 227"),
    "v5.22-E4": ("manifest-cc27-v5.22.0-E4-20261227T223235145802Z.json", "như v5.14-E4, `ml_open`: 4 cột MiniLM chấm trên bản dịch của Index-Translate-9B thay cho bản dịch Claude của `ml_only`; nhãn Task 2 từ NLI, không dùng LLM"),
    "v5.23-E4": ("manifest-cc27-v5.23.0-E4-20261228T013313024274Z.json", "như v5.12-E4, thêm `final_t2`: thứ hạng `final_full` với nhãn Task 2 từ Qwen3.6-27B và DeBERTa-v3-large tinh chỉnh; `final_q27`: chỉ Qwen3.6-27B"),
    "v5.24-E4": ("manifest-cc27-v5.24.1-E4-20261229T121837263503Z.json", "`mlft_full` học lại từ bảng feature của v5.10-E4; `rel27`: thêm 4 cột điểm mức bằng chứng 0–9 của Qwen3.6-27B vào ranker, chỉ xếp lại trong top 20; `rel27_mix`: trộn hạng, không học lại; không có Task 2"),
    "v5.26-E4": ("manifest-cc27-v5.26.0-E4-20261229T144201167900Z.json", "như v5.23-E4, thêm `final_rel27`: thứ hạng `rel27` của v5.24-E4 với nhãn Task 2 từ Qwen3.6-27B"),
    "v5.28-E4": ("manifest-cc27-v5.28.0-E4-20261230T014119846685Z.json", "như v5.24-E4, `dlrel`: thêm vào `rel27` 4 cột điểm của DeBERTa-v3-large tinh chỉnh, chỉ xếp lại trong top 20; không có Task 2"),
    "v5.30-E4": ("manifest-cc27-v5.30.1-E4-20261230T063703852427Z.json", "như v5.26-E4, `final_dlrel`: thứ hạng `dlrel` của v5.28-E4 với nhãn Task 2 từ Qwen3.6-27B; năm thí nghiệm nền đọc lại từ v5.26-E4, chạy bằng CPU"),
    "v5.31-E4": ("manifest-cc27-v5.31.0-E4-20261230T163912718121Z.json", "như v5.28-E4, thêm hai seed tinh chỉnh DeBERTa (127, 227); `dlrel3` dùng trung bình ba seed; chạy tại máy (lightgbm 4.7.0), không có Task 2"),
    "v5.30-E4b": ("manifest-cc27-v5.30.1-E4-20261230T180153639072Z.json", "như v5.30-E4, `final_dlrel3`: thứ hạng `dlrel3` của v5.31-E4 với nhãn Task 2 từ Qwen3.6-27B; chạy bằng CPU"),
    "v5.33-E4": ("manifest-cc27-v5.33.0-E4-20261230T193805437376Z.json", "như v5.31-E4, `mbrel`: thêm vào `dlrel3` 4 cột điểm của ModernBERT-large tinh chỉnh; chạy tại máy, không có Task 2"),
    "v5.35-E4": ("manifest-cc27-v5.35.0-E4-20261230T235541166600Z.json", "như v5.31-E4, `dlhard`: thêm vào `dlrel3` 4 cột điểm của DeBERTa-v3-large học với negative trong top 20; chạy tại máy, không có Task 2"),
    "v5.40-E4": ("manifest-cc27-v5.40.0-E4-20261231T085923973933Z.json", "như v5.31-E4, `dl50`: thêm vào `dlrel3` 4 cột điểm của DeBERTa-v3-large chấm top 50, xếp lại trong 50 bài; chạy tại máy, không có Task 2"),
    "v5.41-E4": ("manifest-cc27-v5.41.0-E4-20261231T094949469789Z.json", "như v5.31-E4, `bi`: ranker thấy thêm điểm của cùng bài từ claim ở ngôn ngữ kia, một thứ hạng chung cho AR và DE; `bi_de_rows`, `bi_ar_rows`, `bi_de20` là bản mô tả; không có Task 2"),
    "v5.43-E4": ("manifest-cc27-v5.43.0-E4-20261231T152758770314Z.json", "như v5.31-E4, `dl4`: thêm hai log-odds từ DeBERTa bốn lớp (S, R, NEI, chưa chấm), hai seed; thứ hạng riêng từng ngôn ngữ; không có Task 2"),
}
# (nhãn so sánh, run mới, thí nghiệm mới, run mốc, thí nghiệm mốc)
PAIRS = [
    ("LTR so với RRF", "v3-S3", "ltr_all", "v3-S3", "rrf_v2_qwen"),
    ("Thêm Qwen3-Reranker-4B vào LTR", "v3-S3", "ltr_qwen", "v3-S3", "ltr_base"),
    ("Thêm meta + NLI vào LTR", "v3-S3", "ltr_all", "v3-S3", "ltr_qwen"),
    ("Fine-tune BGE, trong RRF", "v3-S3", "rrf_ft_qwen", "v3-S3", "rrf_v2_qwen"),
    ("Fine-tune BGE, trong LTR", "v3-S3", "ltr_ft", "v3-S3", "ltr_all"),
    ("Thêm NLI fine-tune vào LTR", "v3-S3", "ltr_ft_nliFT", "v3-S3", "ltr_ft"),
    ("LogReg so với LightGBM", "v3-S3", "logreg_all", "v3-S3", "ltr_all"),
    ("Bỏ feature truy hồi", "v3-S3", "ltr_no_ret", "v3-S3", "ltr_all"),
    ("Prior + 5 seed, pool A", "v4-A", "ltr_v4", "v4-A", "ltr_ft_nliFT"),
    ("Cả tầng v4 (prior + ensemble), pool A", "v4-A", "v4_ens", "v4-A", "ltr_ft_nliFT"),
    ("Cả tầng v4 (prior + ensemble), pool B", "v4-B", "v4_ens", "v4-B", "ltr_ft_nliFT"),
    ("Ensemble so với LightGBM đơn, pool B", "v4-B", "v4_ens", "v4-B", "ltr_v4"),
    ("Mở rộng pool A → B, `ltr_all`", "v4-B", "ltr_all", "v4-A", "ltr_all"),
    ("Mở rộng pool A → B, `v4_ens`", "v4-B", "v4_ens", "v4-A", "v4_ens"),
    ("Pool 400 → 600, `v4_ens`", "v4-C", "v4_ens", "v4-B", "v4_ens"),
    ("Qwen trên bản dịch, `v4_ens`", "v4-D", "v4_ens", "v4-B", "v4_ens"),
    ("Chỉ nhóm prior, pool B, `ltr_v4`", "v4.3", "ltr_v4", "v4.3", "ltr_v4_np"),
    ("Chỉ nhóm prior, pool B, `logreg_v4`", "v4.3", "logreg_v4", "v4.3", "logreg_v4_np"),
    ("Chỉ nhóm prior, pool B, `v4_ens`", "v4.3", "v4_ens", "v4.3", "v4_ens_np"),
    ("Cấu hình chính so với RRF cùng pool", "v4-B", "v4_ens", "v4-B", "rrf_v2_qwen"),
    ("Pool B → pool jina, `v4_ens`", "v4.4", "v4_ens", "v4-B", "v4_ens"),
    ("Pool B → pool jina, `ltr_v4`", "v4.4", "ltr_v4", "v4-B", "ltr_v4"),
    ("Pool B → pool jina, `logreg_v4`", "v4.4", "logreg_v4", "v4-B", "logreg_v4"),
    ("Pool B → pool jina, `ltr_ft_nliFT`", "v4.4", "ltr_ft_nliFT", "v4-B", "ltr_ft_nliFT"),
    ("Pool B → pool jina, RRF", "v4.4", "rrf_v2_qwen", "v4-B", "rrf_v2_qwen"),
    ("Pool A → pool jina, `v4_ens`", "v4.4", "v4_ens", "v4-A", "v4_ens"),
    ("Cả tầng v4 (prior + ensemble), pool jina", "v4.4", "v4_ens", "v4.4", "ltr_ft_nliFT"),
    ("Ensemble so với LightGBM đơn, pool jina", "v4.4", "v4_ens", "v4.4", "ltr_v4"),
    ("Pool B → pool V44, `v4_ens`", "v5-V44", "v4_ens", "v4-B", "v4_ens"),
    ("Pool jina v4.4 → pool V44, `v4_ens`", "v5-V44", "v4_ens", "v4.4", "v4_ens"),
    ("Thêm qwenft, `ltr_v4`", "v5-V44", "ltr_v4_qft", "v5-V44", "ltr_v4"),
    ("Thêm qwenft, `logreg_v4`", "v5-V44", "logreg_v4_qft", "v5-V44", "logreg_v4"),
    ("Thêm qwenft, `v4_ens`", "v5-V44", "v4_ens_qft", "v5-V44", "v4_ens"),
    ("Pool V44 → pool E4, `v4_ens`", "v5-E4", "v4_ens", "v5-V44", "v4_ens"),
    ("Pool V44 → pool E4, `ltr_v4`", "v5-E4", "ltr_v4", "v5-V44", "ltr_v4"),
    ("Pool V44 → pool E4, `logreg_v4`", "v5-E4", "logreg_v4", "v5-V44", "logreg_v4"),
    ("Pool V44 → pool E4, `ltr_ft_nliFT`", "v5-E4", "ltr_ft_nliFT", "v5-V44", "ltr_ft_nliFT"),
    ("Pool V44 → pool E4, `rrf_v2_qwen`", "v5-E4", "rrf_v2_qwen", "v5-V44", "rrf_v2_qwen"),
    ("Pool B → pool E4, `v4_ens`", "v5-E4", "v4_ens", "v4-B", "v4_ens"),
    ("Thêm agent (pool E4 → E5), `v4_ens`", "v5-E5", "v4_ens", "v5-E4", "v4_ens"),
    ("Thêm agent (pool E4 → E5), `ltr_v4`", "v5-E5", "ltr_v4", "v5-E4", "ltr_v4"),
    ("Thêm agent (pool E4 → E5), `logreg_v4`", "v5-E5", "logreg_v4", "v5-E4", "logreg_v4"),
    ("Thêm feature nhánh mới, pool E4, `v4_ens`", "v5.1-E4", "v4_ens_br", "v5.1-E4", "v4_ens"),
    ("Thêm feature nhánh mới, pool E4, `ltr_v4`", "v5.1-E4", "ltr_v4_br", "v5.1-E4", "ltr_v4"),
    ("Thêm feature nhánh mới, pool E4, `logreg_v4`", "v5.1-E4", "logreg_v4_br", "v5.1-E4", "logreg_v4"),
    ("Pool V44 → pool E4 + feature nhánh mới, `v4_ens`", "v5.1-E4", "v4_ens_br", "v5-V44", "v4_ens"),
    ("Pool B → pool E4 + feature nhánh mới, `v4_ens`", "v5.1-E4", "v4_ens_br", "v4-B", "v4_ens"),
    ("Ensemble so với LightGBM đơn, pool E4 + feature nhánh mới", "v5.1-E4", "v4_ens_br", "v5.1-E4", "ltr_v4_br"),
    ("Pool V44 → pool E5, `v4_ens`", "v5-E5", "v4_ens", "v5-V44", "v4_ens"),
    ("Thêm feature nhánh mới, pool V44, `v4_ens`", "v5.1-V44", "v4_ens_br", "v5.1-V44", "v4_ens"),
    ("Thêm feature nhánh mới, pool E1, `v4_ens`", "v5.1-E1", "v4_ens_br", "v5.1-E1", "v4_ens"),
    ("Thêm feature nhánh mới, pool E5, `v4_ens`", "v5.1-E5", "v4_ens_br", "v5.1-E5", "v4_ens"),
    ("Thêm feature nhánh mới, pool E5_control, `v4_ens`", "v5.1-E5_control", "v4_ens_br", "v5.1-E5_control", "v4_ens"),
    ("Pool V44 → pool E4, đều có feature nhánh, `v4_ens`", "v5.1-E4", "v4_ens_br", "v5.1-V44", "v4_ens_br"),
    ("Pool V44 → pool E4, đều có feature nhánh, `ltr_v4`", "v5.1-E4", "ltr_v4_br", "v5.1-V44", "ltr_v4_br"),
    ("Pool V44 → pool E4, đều có feature nhánh, `logreg_v4`", "v5.1-E4", "logreg_v4_br", "v5.1-V44", "logreg_v4_br"),
    ("Pool V44 → pool E1, đều có feature nhánh, `v4_ens`", "v5.1-E1", "v4_ens_br", "v5.1-V44", "v4_ens_br"),
    ("Pool V44 → pool E1, đều có feature nhánh, `ltr_v4`", "v5.1-E1", "ltr_v4_br", "v5.1-V44", "ltr_v4_br"),
    ("Pool V44 → pool E1, đều có feature nhánh, `logreg_v4`", "v5.1-E1", "logreg_v4_br", "v5.1-V44", "logreg_v4_br"),
    ("Pool E1 → pool E4, đều có feature nhánh, `v4_ens`", "v5.1-E4", "v4_ens_br", "v5.1-E1", "v4_ens_br"),
    ("Pool E1 → pool E4, đều có feature nhánh, `ltr_v4`", "v5.1-E4", "ltr_v4_br", "v5.1-E1", "ltr_v4_br"),
    ("Pool E1 → pool E4, đều có feature nhánh, `logreg_v4`", "v5.1-E4", "logreg_v4_br", "v5.1-E1", "logreg_v4_br"),
    ("Agent so với đối chứng không LLM, `v4_ens`", "v5.1-E5", "v4_ens", "v5.1-E5_control", "v4_ens"),
    ("Agent so với đối chứng không LLM, `v4_ens_br`", "v5.1-E5", "v4_ens_br", "v5.1-E5_control", "v4_ens_br"),
    ("Agent so với đối chứng không LLM, `ltr_v4_br`", "v5.1-E5", "ltr_v4_br", "v5.1-E5_control", "ltr_v4_br"),
    ("Agent so với đối chứng không LLM, `logreg_v4_br`", "v5.1-E5", "logreg_v4_br", "v5.1-E5_control", "logreg_v4_br"),
    ("Pool E4 → E5, đều có feature nhánh, `v4_ens`", "v5.1-E5", "v4_ens_br", "v5.1-E4", "v4_ens_br"),
    ("Pool E4 → E5_control, đều có feature nhánh, `v4_ens`", "v5.1-E5_control", "v4_ens_br", "v5.1-E4", "v4_ens_br"),
    ("Bỏ feature họ colbert, pool E4, `no_colbert`", "v5.2-E4", "no_colbert", "v5.2-E4", "v4_ens_br_llm"),
    ("Bỏ feature họ colbert, pool E4, `ltr_no_colbert`", "v5.2-E4", "ltr_no_colbert", "v5.2-E4", "ltr_v4_br"),
    ("Bỏ feature họ colbert, pool E4, `logreg_no_colbert`", "v5.2-E4", "logreg_no_colbert", "v5.2-E4", "logreg_v4_br"),
    ("Bỏ feature họ generative, pool E4, `no_gen`", "v5.2-E4", "no_gen", "v5.2-E4", "v4_ens_br_llm"),
    ("Bỏ feature họ generative, pool E4, `ltr_no_gen`", "v5.2-E4", "ltr_no_gen", "v5.2-E4", "ltr_v4_br"),
    ("Bỏ feature họ generative, pool E4, `logreg_no_gen`", "v5.2-E4", "logreg_no_gen", "v5.2-E4", "logreg_v4_br"),
    ("Bỏ feature họ sparse, pool E4, `no_sparse`", "v5.2-E4", "no_sparse", "v5.2-E4", "v4_ens_br_llm"),
    ("Bỏ feature họ sparse, pool E4, `ltr_no_sparse`", "v5.2-E4", "ltr_no_sparse", "v5.2-E4", "ltr_v4_br"),
    ("Bỏ feature họ sparse, pool E4, `logreg_no_sparse`", "v5.2-E4", "logreg_no_sparse", "v5.2-E4", "logreg_v4_br"),
    ("Bỏ feature họ dense, pool E4, `no_dense`", "v5.2-E4", "no_dense", "v5.2-E4", "v4_ens_br_llm"),
    ("Bỏ feature họ dense, pool E4, `ltr_no_dense`", "v5.2-E4", "ltr_no_dense", "v5.2-E4", "ltr_v4_br"),
    ("Bỏ feature họ dense, pool E4, `logreg_no_dense`", "v5.2-E4", "logreg_no_dense", "v5.2-E4", "logreg_v4_br"),
    ("Bỏ feature họ graph, pool E4, `no_graph`", "v5.2-E4", "no_graph", "v5.2-E4", "v4_ens_br_llm"),
    ("Bỏ feature họ graph, pool E4, `ltr_no_graph`", "v5.2-E4", "ltr_no_graph", "v5.2-E4", "ltr_v4_br"),
    ("Bỏ feature họ graph, pool E4, `logreg_no_graph`", "v5.2-E4", "logreg_no_graph", "v5.2-E4", "logreg_v4_br"),
    ("Thêm feature bản dịch AR thứ hai, `mt2` (phép so chính)", "v5.3-E4", "mt2", "v5.3-E4", "br_s10"),
    ("Gộp muộn hai bản dịch AR, `mt2_late` (phép so phụ)", "v5.3-E4", "mt2_late", "v5.3-E4", "br_s10"),
    ("Thêm feature bản dịch AR thứ hai, `ltr`", "v5.3-E4", "ltr_mt2", "v5.3-E4", "ltr_br_s10"),
    ("Thêm feature bản dịch AR thứ hai, `logreg`", "v5.3-E4", "logreg_mt2", "v5.3-E4", "logreg_v4_br"),
    ("10 seed so với 5 seed", "v5.3-E4", "br_s10", "v5.3-E4", "v4_ens_br_llm"),
    ("Cấu hình mới so với cấu hình chính trước đó", "v5.3-E4", "mt2", "v5.3-E4", "v4_ens_br_llm"),
    ("Thêm scorer trên bản dịch AR thứ hai, `mt2_full` (phép so chính)", "v5.5-E4", "mt2_full", "v5.5-E4", "mt2"),
    ("Thêm scorer trên bản dịch AR thứ hai, `ltr`", "v5.5-E4", "ltr_mt2_full", "v5.5-E4", "ltr_mt2"),
    ("Thêm scorer trên bản dịch AR thứ hai, `logreg`", "v5.5-E4", "logreg_mt2_full", "v5.5-E4", "logreg_mt2"),
    ("Thêm feature bản dịch DE thứ hai, `mt2_de` (phép so chính)", "v5.6-E4", "mt2_de", "v5.6-E4", "mt2"),
    ("Thêm feature bản dịch DE thứ hai, `ltr`", "v5.6-E4", "ltr_mt2_de", "v5.6-E4", "ltr_mt2"),
    ("Thêm feature bản dịch DE thứ hai, `logreg`", "v5.6-E4", "logreg_mt2_de", "v5.6-E4", "logreg_mt2"),
    ("Thêm điểm MiniLM tinh chỉnh, `mlft` (phép so chính)", "v5.9-E4", "mlft", "v5.9-E4", "mt2_de"),
    ("Thêm điểm MiniLM tinh chỉnh, `ltr`", "v5.9-E4", "ltr_mlft", "v5.9-E4", "ltr_mt2_de"),
    ("Thêm điểm MiniLM tinh chỉnh, `logreg`", "v5.9-E4", "logreg_mlft", "v5.9-E4", "logreg_mt2_de"),
    ("`mlft` so với `mt2`", "v5.9-E4", "mlft", "v5.9-E4", "mt2"),
    ("Thêm `qwenft` và rerank hai lượt, `mt2_combo`", "v5.9B-E4", "mt2_combo", "v5.9B-E4", "mt2"),
    ("Lượt gộp cuối `final` so với `mt2`", "v5.10-E4", "final", "v5.10-E4", "mt2"),
    ("Thêm scorer trên bản dịch AR thứ hai vào `mlft`, `mlft_full` (phép so chính)", "v5.10-E4", "mlft_full", "v5.10-E4", "mlft"),
    ("Thêm scorer trên bản dịch AR thứ hai vào `mlft`, `ltr`", "v5.10-E4", "ltr_mlft_full", "v5.10-E4", "ltr_mlft"),
    ("Thêm scorer trên bản dịch AR thứ hai vào `mlft`, `logreg`", "v5.10-E4", "logreg_mlft_full", "v5.10-E4", "logreg_mlft"),
    ("`mlft_full` so với `mt2`", "v5.10-E4", "mlft_full", "v5.10-E4", "mt2"),
    ("Ghép thứ hạng `mlft_full` với nhãn của `final`, `final_full` so với `final`", "v5.12-E4", "final_full", "v5.12-E4", "final"),
    ("`final_full` so với `mlft_full` (cùng thứ hạng)", "v5.12-E4", "final_full", "v5.12-E4", "mlft_full"),
    ("Thêm 5 nhánh trên bản dịch AR thứ hai vào `mlft`, `mlft_br` (phép so chính)", "v5.11-E4", "mlft_br", "v5.11-E4", "mlft"),
    ("Thêm 5 nhánh trên bản dịch AR thứ hai vào `mlft`, `ltr`", "v5.11-E4", "ltr_mlft_br", "v5.11-E4", "ltr_mlft"),
    ("Thêm 5 nhánh trên bản dịch AR thứ hai vào `mlft`, `logreg`", "v5.11-E4", "logreg_mlft_br", "v5.11-E4", "logreg_mlft"),
    ("Lặp lại `mlft` với seed 127, `mlft_s127` so với `mt2_de`", "v5.13-E4", "mlft_s127", "v5.13-E4", "mt2_de"),
    ("Lặp lại `mlft` với seed 227, `mlft_s227` so với `mt2_de`", "v5.13-E4", "mlft_s227", "v5.13-E4", "mt2_de"),
    ("Chỉ thêm 4 cột MiniLM của bản dịch thứ hai, `ml_only` so với `br_s10` (P1)", "v5.14-E4", "ml_only", "v5.14-E4", "br_s10"),
    ("4 cột MiniLM khi đã có các cột khác, `mt2_de` so với `ml_rest` (P2)", "v5.14-E4", "mt2_de", "v5.14-E4", "ml_rest"),
    ("Bản dịch thứ hai không có MiniLM, `ml_rest` so với `br_s10`", "v5.14-E4", "ml_rest", "v5.14-E4", "br_s10"),
    ("Tác dụng của hai nhóm prior trong `mlft_full`, so với `ab_prior`", "v5.15-E4", "mlft_full", "v5.15-E4", "ab_prior"),
    ("Tác dụng của 12 nhánh ngoài BM25 và e5 trong `mlft_full`, so với `ab_branches`", "v5.15-E4", "mlft_full", "v5.15-E4", "ab_branches"),
    ("Tác dụng của MiniLM trong `mlft_full`, so với `ab_minilm`", "v5.15-E4", "mlft_full", "v5.15-E4", "ab_minilm"),
    ("Tác dụng của BGE trong `mlft_full`, so với `ab_bge`", "v5.15-E4", "mlft_full", "v5.15-E4", "ab_bge"),
    ("Tác dụng của NLI trong `mlft_full`, so với `ab_nli`", "v5.15-E4", "mlft_full", "v5.15-E4", "ab_nli"),
    ("Tác dụng của Qwen3-Reranker-4B trong `mlft_full`, so với `ab_qwen`", "v5.15-E4", "mlft_full", "v5.15-E4", "ab_qwen"),
    ("`mlft_full` so với `br_s10` (toàn bộ phần của bản dịch thứ hai)", "v5.15-E4", "mlft_full", "v5.15-E4", "br_s10"),
    ("Lặp lại `mlft_full` với seed 127, so với `mlft_s127`", "v5.16-E4", "mlft_full_s127", "v5.16-E4", "mlft_s127"),
    ("Lặp lại `mlft_full` với seed 227, so với `mlft_s227`", "v5.16-E4", "mlft_full_s227", "v5.16-E4", "mlft_s227"),
    ("Nhãn Task 2 mới, `final_t2` so với `final_full` (cùng thứ hạng)", "v5.23-E4", "final_t2", "v5.23-E4", "final_full"),
    ("Negative ở hạng 100–280, `mlft_full_deep127` so với `mlft_full_s127` (cùng seed, khác lượt)", "v5.21-E4", "mlft_full_deep127", "v5.16-E4", "mlft_full_s127"),
    ("Negative ở hạng 100–280, `mlft_full_deep227` so với `mlft_full_s227` (cùng seed, khác lượt)", "v5.21-E4", "mlft_full_deep227", "v5.16-E4", "mlft_full_s227"),
    ("Chỉ thêm 4 cột MiniLM trên bản dịch của mô hình mở, `ml_open` so với `br_s10` (phép so chính, đăng ký ở CI 97,5%)", "v5.22-E4", "ml_open", "v5.22-E4", "br_s10"),
    ("Bản dịch của mô hình mở so với bản dịch Claude, `ml_open` so với `ml_only`", "v5.22-E4", "ml_open", "v5.22-E4", "ml_only"),
    ("Điểm mức bằng chứng của Qwen3.6-27B làm feature, `rel27` so với `mlft_full` (đăng ký ở CI 97,5%)", "v5.24-E4", "rel27", "v5.24-E4", "mlft_full"),
    ("Trộn hạng với Qwen3.6-27B, `rel27_mix` so với `mlft_full` (đăng ký ở CI 97,5%)", "v5.24-E4", "rel27_mix", "v5.24-E4", "mlft_full"),
    ("Lượt gộp `final_rel27` so với `final_t2`", "v5.26-E4", "final_rel27", "v5.26-E4", "final_t2"),
    ("Thêm điểm DeBERTa-v3-large tinh chỉnh, `dlrel` so với `rel27`", "v5.28-E4", "dlrel", "v5.28-E4", "rel27"),
    ("`dlrel` so với `mlft_full`", "v5.28-E4", "dlrel", "v5.28-E4", "mlft_full"),
    ("Lượt gộp `final_dlrel` so với `final_rel27`", "v5.30-E4", "final_dlrel", "v5.26-E4", "final_rel27"),
    ("Lượt gộp `final_dlrel3` so với `final_dlrel`", "v5.30-E4b", "final_dlrel3", "v5.30-E4", "final_dlrel"),
    ("Trung bình ba seed DeBERTa, `dlrel3` so với `dlrel`", "v5.31-E4", "dlrel3", "v5.31-E4", "dlrel"),
    ("`dlrel3` so với `rel27`", "v5.31-E4", "dlrel3", "v5.31-E4", "rel27"),
    ("Lặp lại `dlrel` với seed 127, so với `rel27`", "v5.31-E4", "dlrel_s127", "v5.31-E4", "rel27"),
    ("Lặp lại `dlrel` với seed 227, so với `rel27`", "v5.31-E4", "dlrel_s227", "v5.31-E4", "rel27"),
    ("Thêm điểm ModernBERT-large, `mbrel` so với `dlrel3`", "v5.33-E4", "mbrel", "v5.33-E4", "dlrel3"),
    ("Negative trong top 20, `dlhard` so với `dlrel3`", "v5.35-E4", "dlhard", "v5.35-E4", "dlrel3"),
    ("DeBERTa chấm top 50, `dl50` so với `dlrel3`", "v5.40-E4", "dl50", "v5.40-E4", "dlrel3"),
    ("Dùng cả claim AR và DE, `bi` so với `dlrel3` cùng ngôn ngữ (mốc đăng ký là cột DE)", "v5.41-E4", "bi", "v5.31-E4", "dlrel3"),
    ("Thêm xác suất bốn lớp, `dl4` so với `dlrel3` (mốc đăng ký là cột DE)", "v5.43-E4", "dl4", "v5.31-E4", "dlrel3"),
]
SAMPLES, SEED = 10_000, 27
SUB = ["t1", "r2", "r5", "r10", "bpref", "t2", "macro_f1", "weighted_f1"]


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|"]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def per_claim(run, name):
    values = manifests[run]["experiments"][name]["per_claim_t1_A"]
    claims = sorted({k.split(":", 1)[1] for k in values})
    array = np.array([[values[f"{lang}:{c}"] for lang in ("ar", "de")] for c in claims])
    for i, lang in enumerate(("ar", "de")):
        expected = manifests[run]["experiments"][name]["t1_oof_A"][lang]["mean"]
        if abs(array[:, i].mean() - expected) > 1e-4:
            raise SystemExit(f"{run}/{name}/{lang}: trung bình per-claim {array[:, i].mean()} khác manifest {expected}")
    return claims, array


def paired(new, base):
    claims, a = per_claim(*new)
    other, b = per_claim(*base)
    if claims != other:
        raise SystemExit(f"{new} và {base} không cùng tập claim")
    diff = a - b
    diff = np.column_stack([diff, diff.mean(axis=1)])  # lấy mẫu theo claim nên AR/DE của cùng claim đi cùng nhau
    index = np.random.default_rng(SEED).integers(0, len(diff), (SAMPLES, len(diff)))
    boot = diff[index].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return [f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]" + (" *" if lo > 0 or hi < 0 else "") for m, lo, hi in zip(diff.mean(axis=0), low, high)]


manifests = {run: json.loads((MANIFESTS / file).read_text(encoding="utf8")) for run, (file, _) in RUNS.items()}
with open(ROOT / "docs/paper/data/codabench.csv", encoding="utf8", newline="") as handle:
    test = list(csv.DictReader(handle))
if len({r["submission_id"] for r in test}) != len(test):
    raise SystemExit("codabench.csv có submission_id trùng")
for r in test:
    for lang in ("ar", "de"):
        if r[f"{lang}_r2"]:
            mean = np.mean([float(r[f"{lang}_{m}"]) for m in ("r2", "r5", "r10", "bpref")])
            if abs(mean - float(r[f"{lang}_t1"])) > 1e-4:  # bảng xếp hạng công khai chỉ cho 4 chữ số
                raise SystemExit(f"{r['submission_id']} {lang}: T1 {r[f'{lang}_t1']} khác trung bình bốn chỉ số {mean:.6f}")

out = ["# Bảng số liệu cho paper", "",
       "> File sinh tự động bởi `scripts/paper/make_tables.py`. Không sửa tay; chạy lại script sau mỗi lần có kết quả mới.", ""]

eda = json.loads(max((ROOT / "outputs/eda").glob("*/summary.json")).read_text(encoding="utf8"))
pairs, total = eda["label_pairs"], sum(eda["label_pairs"].values())
out += ["## T1. Dữ liệu", "", table(["Đại lượng", "Giá trị"], [
    ["Claim train / test (mỗi ngôn ngữ)", f"{eda['files'][0]['claims']} / {eda['files'][1]['claims']}"],
    ["Cặp train có nhãn (mỗi ngôn ngữ)", f"{total:,}"],
    *[[k, f"{v:,} ({v / total:.1%})"] for k, v in pairs.items()],
    ["Abstract có annotation mỗi claim train (TB / trung vị)", f"{eda['per_claim_abstracts']['mean']:.2f} / {eda['per_claim_abstracts']['50%']:.0f}"],
    ["Abstract có annotation khác nhau (train)", f"{eda['gold_abstracts']['unique']:,}"],
    ["… trong đó gắn với từ 2 claim trở lên", f"{eda['gold_abstracts']['shared_by_multiple_claims']:,}"],
    ["Corpus", f"{eda['corpus']['rows']:,}"],
]), "", "Claim train có ít nhất một cặp Supports/Refutes (dùng để tính OOF T1): "
    f"{manifests['v4-B']['experiments']['v4_ens']['t1_oof_A']['ar']['n_claims']} mỗi ngôn ngữ.", ""]

detail = [r for r in test if r["ar_r2"]]
out += ["## T2. Kết quả test trên Codabench (các submission có điểm chi tiết)", "",
        "Không có CI: chỉ có điểm tổng hợp, không có nhãn test. Không dùng bảng này để chọn cấu hình.", "",
        "Bài có đuôi `_arde` hoặc `_dl4t2`: phần AR là dự đoán của hệ thống DE (đọc claim DE), không phải kết quả của hệ thống AR. Bài `_bide`: phần AR chép từ bài `_dl4t2`, phần DE đọc claim của cả hai ngôn ngữ.", ""]
for lang in ("ar", "de"):
    out += [f"**{lang.upper()}**", "", table(
        ["Run / thí nghiệm", "ID", "Task 1", "R@2", "R@5", "R@10", "B-pref", "Task 2 e2e", "Macro-F1 judged", "Weighted-F1 judged"],
        [[f"{r['run']} `{r['experiment']}`", r["submission_id"], *[f"{float(r[f'{lang}_{m}']):.4f}" for m in SUB]] for r in detail]), ""]

rows = []
for run, m in manifests.items():
    for name, e in m["experiments"].items():
        a, d, t2 = e["t1_oof_A"]["ar"], e["t1_oof_A"]["de"], e["t2_oof_e2e"]
        score = next((r for r in test if r["run"] == run and r["experiment"] == name), None)
        rows.append([f"{run} `{name}`", *[f"{x['mean']:.4f}" for x in (a, d)], f"{a['r@10']:.4f} / {d['r@10']:.4f}",
                     f"{a['bpref']:.4f} / {d['bpref']:.4f}", *[f"{t2[k]['macro_f1']:.4f}" if t2 else "—" for k in ("ar", "de")],
                     f"{float(score['ar_t1']):.4f}" if score else "—"])
out += ["## T3. Kết quả OOF (5 fold theo claim) và Task 1 AR trên test", "",
        table(["Run / thí nghiệm", "T1 AR", "T1 DE", "R@10 AR / DE", "B-pref AR / DE", "T2 e2e AR", "T2 e2e DE", "Test T1 AR"], rows), ""]

rho = []
for run, m in manifests.items():
    both = [(e["t1_oof_A"]["ar"]["mean"], float(r["ar_t1"])) for name, e in m["experiments"].items()
            for r in test if r["run"] == run and r["experiment"] == name and name != "v4_ens_nliFT"]
    # Hạng trung bình khi bằng điểm: v4_ens và v4_ens_llm có cùng T1, argsort sẽ cho kết quả tùy phiên bản numpy.
    ranks = [[np.mean(np.flatnonzero(np.sort(x) == v)) for v in x] for x in zip(*both)]
    rho.append([run, len(both), f"{np.corrcoef(*ranks)[0, 1]:.2f}" if len(both) >= 5 else "quá ít điểm"])
out += ["**Tương quan Spearman OOF–test (T1 AR)**, bỏ `v4_ens_nliFT` vì cùng thứ hạng với `v4_ens`:", "",
        table(["Run", "Số thí nghiệm", "Spearman"], rho), ""]

out += ["## T4. So sánh ghép cặp OOF Task 1", "",
        f"Bootstrap theo claim, {SAMPLES:,} mẫu, CI **95%**, seed {SEED}. TB = trung bình AR và DE của cùng claim. "
        "`*` = CI không chứa 0 (chưa hiệu chỉnh so sánh nhiều lần). PROGRESS.md dùng CI 90% nên khoảng ở đây rộng hơn.", "",
        table(["So sánh", "Mới − mốc", "Δ AR", "Δ DE", "Δ TB"],
              [[label, f"{r1} `{n1}` − {r0} `{n0}`", *paired((r1, n1), (r0, n0))] for label, r1, n1, r0, n0 in PAIRS]), ""]

rows = []
for run, m in manifests.items():
    if "pool" not in m["validation"]:  # lượt chỉ học lại ranker từ bảng feature có sẵn, không dựng pool
        continue
    v, pool = m["validation"], m["validation"]["pool"]
    cascade = v.get("stage1_recall") or v["cascade_recall"]
    final = pool.get("pool_recall_final") or {k: c["280"] for k, c in pool["candidate_recall_curve"].items()}
    rows.append([run, RUNS[run][1], f"{pool['mean_pool_size']:.0f}", *[f"{final[k]:.4f}" for k in ("ar", "de")],
                 *[f"{cascade['ar'][k]:.3f} / {cascade['de'][k]:.3f}" for k in ("30", "100")],
                 f"{(m['stage_seconds'].get('07_scorers') or m['stage_seconds']['scorers']) / 3600:.2f}", f"{sum(m['stage_seconds'].values()) / 3600:.2f}"])
out += ["## T5. Recall của pool ứng viên (train, cặp S/R) và chi phí", "",
        table(["Run", "Cấu hình", "Cỡ pool TB", "Recall AR", "Recall DE", "Cascade@30 AR / DE", "Cascade@100 AR / DE", "Giờ chấm scorer", "Tổng giờ"], rows), "",
        "Thời gian trên 2×T4 và chỉ tính phần mới của phiên đó: phần lấy từ cache phiên trước không được cộng vào.", ""]

base = manifests["v4-B"]
out += ["## T6. Mô hình và phiên bản (cấu hình chính v4-B)", "", table(["Vai trò", "Mô hình", "Revision"],
        [[k, f"`{n}`", f"`{s[:7]}`"] for k, (n, s) in base["models"].items()]), "",
        "Thư viện: " + ", ".join(f"{k} {v}" for k, v in base["packages"].items()) + ".", ""]
out += ["## Nguồn", "", table(["Run", "RUN_ID", "SHA-256 manifest (16 ký tự đầu)"],
        [[run, manifests[run]["run_id"], hashlib.sha256((MANIFESTS / f).read_bytes()).hexdigest()[:16]] for run, (f, _) in RUNS.items()]), "",
        f"Codabench: `docs/paper/data/codabench.csv`, {len(test)} submission có điểm (chép từ `PROGRESS.md`, không gồm bài nộp lại).", ""]
OUT.write_text("\n".join(out), encoding="utf8", newline="\n")
print(f"Đã ghi {OUT.relative_to(ROOT)}")
