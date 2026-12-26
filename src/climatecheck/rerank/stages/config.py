"""Cấu hình notebook 08. Mọi hằng số viết HOA ở đây đều có thể ghi đè từ ô CONFIG của notebook."""
from pathlib import Path

VERSION = "5.12.0"
POOL_EXPERIMENT = "E4"  # tên pool của notebook 06 (V44, E0-E4) hoặc 07 (E5, E5_control)
SEED = 27

# ============ A. TẦNG GPU: những gì được tính (mỗi thứ tính một lần, cache theo shard) ============
# View tiếng Anh của claim. View đầu tiên là view chính (cross-encoder "_en", NLI, evidence window).
#   nllb600: NLLB-200-distilled-600M (giống v2.1.0) · nllb13: NLLB-200-distilled-1.3B
#   llm_tr: LLM dịch · llm_kw: LLM viết lại thành truy vấn khoa học (chỉ diễn đạt lại claim, không thêm dữ kiện)
VIEWS = ["nllb13"]  # bản dịch thống nhất của notebook 00, trùng cache V3/V4
BRANCH_K = 600       # độ sâu mỗi nhánh truy hồi
POOL_K = 280         # pool gốc (giữ 280 để dùng lại cache V3/V4); phần mở rộng lấy từ POOL_EXPERIMENT
QWEN_POOL = 60       # Qwen3-Reranker-4B chấm top-N của cascade (zero-shot, và cascade học được nếu STAGE1)
NLI_POOL = 30        # NLI chấm top-N của cascade (+ mọi cặp train có annotation)
FT_POOL = 100        # BGE fine-tune OOF chấm top-N của cascade
N_FOLDS = 5          # GroupKFold theo claim_id (AR và DE của cùng claim luôn cùng fold)
SHARD_CLAIMS = 32    # số claim mỗi shard score store (đơn vị cache/resume)
TIME_BUDGET_HOURS = 11.0  # quá ngân sách: dừng sạch, giữ cache, chạy lại phiên sau với CACHE_IMPORT

# Fine-tune BGE khớp Task 1 (scorer "bgeft", OOF theo fold)
FT_POSITIVE = "SR"   # "SR": Supports/Refutes là positive · "judged": mọi cặp có annotation là positive
FT_NEI = "negative"  # với FT_POSITIVE="SR": "negative" dùng NEI làm negative · "skip": bỏ NEI
FT_NEG_RANKS = (20, 200)  # lấy negative chưa annotation từ hạng [20, 200) của cascade
FT_GROUP = 6         # 1 positive + 5 negative mỗi nhóm, loss softmax (listwise)
FT_MAX_POS = 4       # tối đa số nhóm mỗi claim
FT_LAYERS = 4        # số layer cuối được fine-tune
FT_EPOCHS = 1
FT_LR = 1e-5
# Fine-tune NLI OOF (scorer "nliFT"): giống adapt_nli của v2 nhưng epoch cố định, không chọn trên dev
NLI_FT_EPOCHS = 2
NLI_FT_LAYERS = 2

# ---- Độ phủ của scorer đắt ----
STAGE1 = True         # True: cascade học được (LightGBM OOF trên feature rẻ) chọn thêm ứng viên cho Qwen/BGE-ft/NLI
QWEN_EN_POOL = 0      # > 0: Qwen chấm thêm claim bản dịch trên top-N của cascade. 0 = tắt
# Pool (POOL_EXT_K, NN_POOL_CLAIMS) của các phiên V4, chỉ để dựng lại kế hoạch shard cũ và lấy lại điểm đã chấm.
REUSE_POOLS = [(400, 20), (600, 20)]
# Feature "prior" (CPU): abstract từng có annotation với claim train khác và với claim train láng giềng.
# Tính lồng theo fold (không dùng nhãn của fold đang dự đoán), nên không rò nhãn.
PRIOR_KNN = 20        # số claim train láng giềng (TF-IDF trên view chính) cho feature nn_*

# ---- v5.3: bản dịch thứ hai của claim Ả Rập (nhóm feature "mt2" và "prior_mt2") ----
# Không nằm trong VIEWS: pool, cascade, NLI, BGE và prompt gán nhãn vẫn dùng bản NLLB, nên điểm trong cache dùng lại được.
MT2_FILE = ""         # "": tệp đi kèm mã nguồn (rerank/data/claims_ar_mt2.json); hoặc đường dẫn tới tệp cùng cấu trúc
MT2_MAX_DE_DROP = 0.003  # quy tắc nhận đặt trước: Δ T1 AR có CI 90% trên 0, và T1 DE không giảm quá mức này

# ---- v5.5: "mt2_full" = "mt2" + điểm BGE, BGE tinh chỉnh, NLI và Qwen3-Reranker tính trên bản dịch AR thứ hai (nhóm feature "mt2_full") ----
# Đăng ký trước trong PROGRESS.md (2026-12-24). True: stage checks thêm ltr_mt2_full, logreg_mt2_full, mt2_full vào RUN_EXPERIMENTS và xuất ZIP.
RUN_MT2_FULL = False
MT2_BGE_POOL, MT2_NLI_POOL, MT2_QWEN_POOL = 100, 30, 30  # top-N của eligible(): cascade zero-shot hợp cascade học được, như các scorer cũ
MT2_FULL_MAX_DE_DROP = 0.003  # quy tắc nhận: so với mt2, Δ T1 AR có CI 95% trên 0 và T1 DE không giảm quá mức này

# ---- v5.6: "mt2_de" = "mt2", nhưng ở claim DE các cột của "mt2" lấy từ bản dịch DE thứ hai thay vì lặp lại bản NLLB. Số cột và dòng AR không đổi ----
# Đăng ký trước trong PROGRESS.md (2026-12-24). True: stage checks thêm ltr_mt2_de, logreg_mt2_de, mt2_de vào RUN_EXPERIMENTS và xuất ZIP.
RUN_MT2_DE = False
MT2_DE_FILE = ""      # "": tệp đi kèm mã nguồn (rerank/data/claims_de_mt2.json); hoặc đường dẫn tới tệp cùng cấu trúc
MT2_DE_MAX_AR_DROP = 0.003  # quy tắc nhận: so với mt2, Δ T1 DE có CI 95% trên 0 và T1 AR không giảm quá mức này

# ---- v5.8: "mlft" = "mt2_de" + điểm MiniLM tinh chỉnh OOF trên bản dịch thứ hai của cả AR và DE (nhóm feature "mlft") ----
# Đăng ký trước trong PROGRESS.md (2026-12-25). True: stage checks thêm bộ ba mt2_de, rồi ltr_mlft, logreg_mlft, mlft vào RUN_EXPERIMENTS và xuất ZIP.
# Nhóm huấn luyện như bgeft (FT_GROUP, FT_MAX_POS, FT_NEG_RANKS, FT_EPOCHS, FT_LR), nhưng học mọi layer và chỉ dùng claim tiếng Anh. Chấm toàn bộ pool.
RUN_MLFT = False
MLFT_MAX_LANG_DROP = 0.003  # quy tắc nhận: so với mt2_de VÀ so với mt2, Δ T1 TB có CI 95% trên 0 và không ngôn ngữ nào giảm quá mức này

# ---- v5.4: lượt gộp "combo" = qwenft + rerank hai lượt, đăng ký trước trong PROGRESS.md (2026-12-23) ----
# "": không chạy, mọi thứ như v5.3.1. Nếu không, điền nền do dòng CẤU HÌNH THEO QUY TẮC của lượt trước quyết định:
# "mt2" · "mt2_late" · "br_s10" (khi dòng đó ghi v4_ens_br_llm). Stage checks tự thêm các thí nghiệm cần thiết vào RUN_EXPERIMENTS.
COMBO_BASE = ""
COMBO_MAX_LANG_DROP = 0.003     # quy tắc nhận: Δ T1 TB có CI 90% trên 0, và không ngôn ngữ nào giảm quá mức này
PASS1_ROUNDS, PASS1_SEEDS = 70, 2  # LightGBM lượt một lồng fold: số vòng cố định và số seed (27, 28), như phép đo trên pool A
PASS2_TOPS, PASS2_NEIGHBORS = (3, 5, 10), 10
PASS2_ENCODER = "jina"          # vector corpus của notebook 02: vectors/<encoder>/vectors.json và các khối .npy

# ---- v4.1: LLM gán nhãn Task 2 (G3) ----
# Một LLM instruct đọc claim (gốc + bản dịch view chính) và abstract, trả lời A/B/C (Supports / Refutes / NEI).
# Lấy logit của 3 token đáp án ở vị trí sinh đầu tiên (một lượt forward, không generate) -> xác suất llm_S/R/N.
# Chỉ chấm các cặp Task 2 cần: mọi cặp train có annotation (để học stack) + top 10 test của thí nghiệm t2="stack_llm".
# Zero-shot, không học gì trên dữ liệu, nên điểm của cặp train không phụ thuộc fold. Cache theo shard như scorer khác.
LLM_T2_LENGTH = 1024  # tối đa token mỗi prompt; abstract bị cắt cho vừa
LLM_T2_BATCH = 4
LLM_T2_ANSWERS = ("A", "B", "C")  # token đáp án, cùng thứ tự với LABELS (Supports, Refutes, NEI)

# ---- v5.7: "t2_strong" = đúng thứ hạng của "mt2", nhưng xác suất A/B/C trong stack lấy từ một LLM lớn hơn thay cho llm_t2 ----
# Đăng ký trước trong PROGRESS.md (2026-12-24, chi tiết chốt 2026-12-25). Cùng prompt, độ dài và cách đọc logit; chỉ đổi mô hình.
# True: stage checks thêm t2_strong vào RUN_EXPERIMENTS và xuất ZIP. Quy tắc nhận: so với mt2, Δ T2 e2e TB (macro-F1) có CI 95% trên 0.
RUN_T2_STRONG = False
T2S_BATCH = 4
T2S_QUANT = "nf4"     # "nf4": lượng tử hóa 4-bit bằng bitsandbytes khi nạp (14B ≈ 10 GB mỗi T4) · "": fp16, chỉ dùng với model nhỏ
T2S_MIN_DISK_GB = 35  # đĩa trống cần có ở đầu phiên để tải trọng số gốc (29.5 GB)

# ---- v5.9: "t2_q9" = đúng thứ hạng của "mt2", xác suất A/B/C lấy từ điểm chấm sẵn của Qwen3.5-9B (4-bit, bản dịch thứ hai trong prompt) ----
# Đăng ký trước trong PROGRESS.md (2026-12-25). Điểm được chấm trên máy riêng bằng scripts/llm_gate/t2_local.py và đi kèm notebook, nên lượt này không
# tốn thêm GPU. Tệp chỉ có xác suất của LLM zero-shot, không có nhãn. Quy tắc nhận như t2_strong: so với mt2, Δ T2 e2e TB có CI 95% trên 0.
RUN_T2_Q9 = False
T2_Q9_FILE = ""       # "": tệp đi kèm mã nguồn (rerank/data/t2_q9.json); hoặc đường dẫn tới tệp cùng cấu trúc

# ---- v5.10: lượt gộp cuối "final" và phép thử "mlft_full" ----
# Đăng ký trước trong PROGRESS.md (2026-12-26). RUN_FINAL: "" · "mlft" (khi combo không đạt) · "mlft_combo" (khi combo đạt).
# "final" = thứ hạng của RUN_FINAL + nhãn stack_llm3 (t2_q9). Quy tắc nhận: so với mt2, Δ T1 TB có CI 90% trên 0 và không ngôn ngữ nào giảm quá
# FINAL_MAX_LANG_DROP; với "mlft_combo" thì T1 TB còn không được thấp hơn mlft, nếu thấp hơn thì dùng "final_mlft" (thứ hạng của mlft, cùng bộ gán nhãn).
RUN_FINAL = ""
FINAL_MAX_LANG_DROP = 0.003
# True: chạy thêm "mlft_full" = "mlft" + nhóm "mt2_full". Quy tắc nhận: so với mlft, Δ T1 AR có CI 95% trên 0 và T1 DE không giảm quá MT2_FULL_MAX_DE_DROP.
RUN_MLFT_FULL = False
# ---- v5.12: "final_full" = thứ hạng của "mlft_full" + nhãn stack_llm3 của "final". Đăng ký trước trong PROGRESS.md (2026-12-27) ----
# Cần RUN_FINAL và RUN_MLFT_FULL. Thay "final" khi quy tắc mlft_full tái lập ĐẠT và T2 e2e so với "final" không giảm quá mức dưới đây ở ngôn ngữ nào.
RUN_FINAL_FULL = False
FINAL_FULL_MAX_T2_DROP = 0.003

# ---- v4.2: fine-tune Qwen3-Reranker bằng LoRA, xếp lại top 30 (scorer "qwenft", OOF theo fold) ----
# Model fold f học trên claim train ngoài fold f; chấm top QFT_POOL của cascade học được (STAGE1). Test = trung bình 5 fold.
# LoRA chỉ gắn vào QFT_LAYERS layer cuối: các layer dưới không cần backward, nên 4B vừa một T4 và đỡ tốn thời gian.
QFT_POOL = 30             # số ứng viên mỗi claim được chấm (cùng quy tắc cho train và test)
QFT_GROUP = 4             # 1 positive (Supports/Refutes) + 3 negative, loss softmax (listwise)
QFT_MAX_POS = 2           # tối đa số nhóm mỗi claim (chọn ngẫu nhiên theo seed)
QFT_NEG_RANKS = (10, 60)  # negative chưa annotation: hạng [10, 60) của cascade zero-shot (không dùng nhãn);
                          # bỏ top 10 vì abstract chưa annotation ở đó dễ là liên quan thật. Thêm tối đa 1 NEI mỗi nhóm
QFT_LAYERS, QFT_RANK, QFT_ALPHA = 12, 16, 32
QFT_EPOCHS, QFT_LR, QFT_ACCUM, QFT_WARMUP = 1, 1e-4, 4, 0.05  # ACCUM: số nhóm mỗi bước optimizer
# Cổng dừng sớm: huấn luyện và chấm 2 fold này trước (mỗi GPU một fold). Nếu qwenft xếp top 30 không hơn Qwen
# zero-shot (trung bình AR và DE trên claim ngoài fold) quá QFT_GATE_MIN thì bỏ các thí nghiệm qwenft, khỏi tốn GPU cho
# 3 fold còn lại và test. QFT_GATE_MIN = None: luôn chạy hết.
QFT_GATE_FOLDS = (0, 1)
QFT_GATE_MIN = 0.0

# ============ B. TẦNG CPU: các thí nghiệm fusion trên score store ============
# ranker: "rrf" (không học) · "lgbm" (LightGBM LambdaRank) · "logreg" (logistic regression pointwise)
#         · "ens" (trung bình hạng phần trăm trong claim của các thí nghiệm trong members; members chạy trước)
# features: nhóm "retrieval", "branches" (v5.1: hạng/điểm của mọi nhánh trong pool ngoài BM25 và e5), "branches-<họ>" (v5.2: như "branches" nhưng bỏ một họ nhánh), "mt2" và "prior_mt2" (v5.3: tính từ bản dịch thứ hai của claim AR), "mt2_full" (v5.5: reranker và NLI trên bản dịch đó), "ret:<view>", "meta", "prior", "bge0", "minilm", "qwen", "nli", "nliFT", "bgeft", "qwenft" hoặc tên cột
# pass1: tên thí nghiệm "ens" đứng trước làm lượt một; thêm 16 cột độ giống với abstract đứng đầu lượt một (stage twopass)
# label: "A" (S/R=2, NEI=1, chưa annotation=0) · "SR" (S/R=1, còn lại 0) · "B" (mọi cặp có annotation=1)
# seeds: số seed LightGBM (trung bình hạng trong claim); mặc định 1 = giống v3
# base: thí nghiệm đứng trước để so T1 ghép cặp (in thêm dòng so sánh, ngoài REFERENCE)
# t2: bộ phân loại Task 2 trên top 10: "nli0" (DeBERTa zero-shot) · "nliFT" (DeBERTa fine-tune OOF)
#     · "stack" (logistic regression OOF trên xác suất nli0 + nliFT, điểm reranker và hạng; cần cả nli0 lẫn nliFT)
#     · "stack_llm" (v4.1: như "stack", thêm xác suất A/B/C của LLM gán nhãn; cần thêm model llm_t2)
#     · "stack_llm2" (v5.7: như "stack_llm", nhưng xác suất lấy từ model llm_t2s)
#     · "stack_llm3" (v5.9: như "stack_llm", nhưng xác suất đọc từ T2_Q9_FILE)
V2_RRF = [("bge0_orig", .35), ("bge0_en", .35), ("minilm_en", .20), ("pool", .10)]
FT_RRF = [("bgeft_orig", .35), ("bgeft_en", .35), ("minilm_en", .20), ("pool", .10)]
ALL = ["retrieval", "meta", "bge0", "minilm", "qwen", "nli"]
EXPERIMENTS = {
    # Mốc trên cùng score store, không học: xấp xỉ ensemble v2.1.0 (BGE zero-shot, trọng số mặc định).
    "rrf_v2":       dict(ranker="rrf", rrf=V2_RRF),
    "rrf_v2_qwen":  dict(ranker="rrf", rrf=V2_RRF, qwen_weight=.35),       # xấp xỉ qwen4 (1097284)
    "ltr_base":     dict(ranker="lgbm", features=["retrieval", "bge0", "minilm"], label="A"),
    "ltr_qwen":     dict(ranker="lgbm", features=["retrieval", "bge0", "minilm", "qwen"], label="A"),
    "ltr_all":      dict(ranker="lgbm", features=ALL, label="A"),
    "ltr_all_SR":   dict(ranker="lgbm", features=ALL, label="SR"),
    "ltr_all_B":    dict(ranker="lgbm", features=ALL, label="B"),
    "ltr_no_ret":   dict(ranker="lgbm", features=["meta", "bge0", "minilm", "qwen", "nli"], label="A"),
    "logreg_all":   dict(ranker="logreg", features=ALL, label="A"),
    # Cần scorer fine-tune OOF (đắt hơn, nên để phiên 2):
    "rrf_ft_qwen":  dict(ranker="rrf", rrf=FT_RRF, qwen_weight=.35),
    "ltr_ft":       dict(ranker="lgbm", features=ALL + ["bgeft"], label="A"),
    "ltr_ft_nliFT": dict(ranker="lgbm", features=ALL + ["bgeft", "nliFT"], label="A", t2="nliFT"),
    # v4 (đo offline trên cache phiên 3, xem docs/experiments/v4_notebook.md):
    "ltr_v4":       dict(ranker="lgbm", features=ALL + ["bgeft", "nliFT", "prior"], label="A", seeds=5, t2="nliFT"),
    "logreg_v4":    dict(ranker="logreg", features=ALL + ["bgeft", "nliFT", "prior"], label="A", t2="nliFT"),
    "v4_ens":       dict(ranker="ens", members=["ltr_v4", "logreg_v4"], t2="stack"),       # cấu hình chính v4
    "v4_ens_nliFT": dict(ranker="ens", members=["ltr_v4", "logreg_v4"], t2="nliFT"),       # ablation Task 2
    # v4.1 (G3): cùng thứ hạng với v4_ens, chỉ đổi bộ gán nhãn Task 2 -> so sánh Task 2 sạch với v4_ens.
    "v4_ens_llm":   dict(ranker="ens", members=["ltr_v4", "logreg_v4"], t2="stack_llm"),
    # v4.2: chỉ thêm nhóm feature qwenft (top 30) so với ltr_v4 / logreg_v4 / v4_ens.
    "ltr_v4_qft":    dict(ranker="lgbm", features=ALL + ["bgeft", "nliFT", "prior", "qwenft"], label="A", seeds=5, t2="nliFT", base="ltr_v4"),
    "logreg_v4_qft": dict(ranker="logreg", features=ALL + ["bgeft", "nliFT", "prior", "qwenft"], label="A", t2="nliFT", base="logreg_v4"),
    "v4_ens_qft":    dict(ranker="ens", members=["ltr_v4_qft", "logreg_v4_qft"], t2="stack", base="v4_ens"),
    # v4.4.1: thứ hạng v4_ens_qft + nhãn LLM, tức cấu hình cần nộp nếu qwenft đạt quy tắc chọn.
    "v4_ens_qft_llm": dict(ranker="ens", members=["ltr_v4_qft", "logreg_v4_qft"], t2="stack_llm", base="v4_ens_llm"),
    # v5.1: chỉ thêm nhóm feature "branches" so với ltr_v4 / logreg_v4 / v4_ens. Cần output của notebook 01-05 (07 với pool E5).
    "ltr_v4_br":     dict(ranker="lgbm", features=ALL + ["bgeft", "nliFT", "prior", "branches"], label="A", seeds=5, t2="nliFT", base="ltr_v4"),
    "logreg_v4_br":  dict(ranker="logreg", features=ALL + ["bgeft", "nliFT", "prior", "branches"], label="A", t2="nliFT", base="logreg_v4"),
    "v4_ens_br":     dict(ranker="ens", members=["ltr_v4_br", "logreg_v4_br"], t2="stack", base="v4_ens"),
    "v4_ens_br_llm": dict(ranker="ens", members=["ltr_v4_br", "logreg_v4_br"], t2="stack_llm", base="v4_ens_llm"),
    # v4.3 (số liệu cho paper): bỏ đúng nhóm "prior", mọi thứ khác giữ nguyên. Δ in ra = bản bỏ prior − bản đủ.
    "ltr_v4_np":    dict(ranker="lgbm", features=ALL + ["bgeft", "nliFT"], label="A", seeds=5, t2="nliFT", base="ltr_v4"),
    "logreg_v4_np": dict(ranker="logreg", features=ALL + ["bgeft", "nliFT"], label="A", t2="nliFT", base="logreg_v4"),
    "v4_ens_np":    dict(ranker="ens", members=["ltr_v4_np", "logreg_v4_np"], t2="stack", base="v4_ens"),
}
# v5.3: "mt2" chỉ thêm feature của bản dịch AR thứ hai so với "br_s10"; cả hai cùng 10 seed, để Δ không lẫn dao động do seed.
# "br_s10" là v4_ens_br_llm với 10 seed. logreg không có seed nên dùng chung logreg_v4_br.
BR = ALL + ["bgeft", "nliFT", "prior", "branches"]
EXPERIMENTS |= {
    "ltr_br_s10":  dict(ranker="lgbm", features=BR, label="A", seeds=10, t2="nliFT", base="ltr_v4_br"),
    "br_s10":      dict(ranker="ens", members=["ltr_br_s10", "logreg_v4_br"], t2="stack_llm", base="v4_ens_br_llm"),
    "ltr_mt2":     dict(ranker="lgbm", features=BR + ["mt2", "prior_mt2"], label="A", seeds=10, t2="nliFT", base="ltr_br_s10"),
    "logreg_mt2":  dict(ranker="logreg", features=BR + ["mt2", "prior_mt2"], label="A", t2="nliFT", base="logreg_v4_br"),
    "mt2":         dict(ranker="ens", members=["ltr_mt2", "logreg_mt2"], t2="stack_llm", base="br_s10"),
}
# v5.3.1: "mt2_late" = gộp muộn hai bản dịch, phép so phụ đăng ký trước trong PROGRESS.md (2026-12-23). "*_mt2sub" thay 13 cột của bản
# NLLB (và 6 cột prior) bằng 19 cột tương ứng của bản dịch thứ hai; "mt2_late" trung bình hạng của 2 ranker NLLB và 2 ranker mt2sub.
MT2_REPLACED = [f"{kind}_{b}_{VIEWS[0]}" for b in ("bm25", "bm25rare", "dense") for kind in ("rank", "score")] + [
    "pool_rank", "pool_rrf", "n_top50", "minilm_en", "minilm_en__z", "minilm_en__rk", "minilm_en__gap"]
MT2_SUB = [g for g in BR if g != "prior"] + ["mt2", "prior_mt2"]
EXPERIMENTS |= {
    "ltr_mt2sub":    dict(ranker="lgbm", features=MT2_SUB, drop=MT2_REPLACED, label="A", seeds=10, t2="nliFT", base="ltr_br_s10"),
    "logreg_mt2sub": dict(ranker="logreg", features=MT2_SUB, drop=MT2_REPLACED, label="A", t2="nliFT", base="logreg_v4_br"),
    "mt2_late":      dict(ranker="ens", members=["ltr_br_s10", "logreg_v4_br", "ltr_mt2sub", "logreg_mt2sub"], t2="stack_llm", base="br_s10"),
}
# v5.5: chỉ thêm nhóm "mt2_full" so với "mt2"; cùng 10 seed. Chạy khi RUN_MT2_FULL = True.
MT2_FULL_RUN = ["ltr_mt2_full", "logreg_mt2_full", "mt2_full"]
EXPERIMENTS |= {
    "ltr_mt2_full":    dict(ranker="lgbm", features=BR + ["mt2", "prior_mt2", "mt2_full"], label="A", seeds=10, t2="nliFT", base="ltr_mt2"),
    "logreg_mt2_full": dict(ranker="logreg", features=BR + ["mt2", "prior_mt2", "mt2_full"], label="A", t2="nliFT", base="logreg_mt2"),
    "mt2_full":        dict(ranker="ens", members=["ltr_mt2_full", "logreg_mt2_full"], t2="stack_llm", base="mt2"),
}
# v5.6: thay nhóm "mt2" và "prior_mt2" của "mt2" bằng "mt2de" và "prior_mt2de"; cùng 10 seed. Chạy khi RUN_MT2_DE = True.
MT2_DE_RUN = ["ltr_mt2_de", "logreg_mt2_de", "mt2_de"]
EXPERIMENTS |= {
    "ltr_mt2_de":    dict(ranker="lgbm", features=BR + ["mt2de", "prior_mt2de"], label="A", seeds=10, t2="nliFT", base="ltr_mt2"),
    "logreg_mt2_de": dict(ranker="logreg", features=BR + ["mt2de", "prior_mt2de"], label="A", t2="nliFT", base="logreg_mt2"),
    "mt2_de":        dict(ranker="ens", members=["ltr_mt2_de", "logreg_mt2_de"], t2="stack_llm", base="mt2"),
}
# v5.8: chỉ thêm nhóm "mlft" so với "mt2_de"; cùng 10 seed. Chạy khi RUN_MLFT = True.
MLFT_RUN = ["ltr_mlft", "logreg_mlft", "mlft"]
EXPERIMENTS |= {
    "ltr_mlft":    dict(ranker="lgbm", features=BR + ["mt2de", "prior_mt2de", "mlft"], label="A", seeds=10, t2="nliFT", base="ltr_mt2_de"),
    "logreg_mlft": dict(ranker="logreg", features=BR + ["mt2de", "prior_mt2de", "mlft"], label="A", t2="nliFT", base="logreg_mt2_de"),
    "mlft":        dict(ranker="ens", members=["ltr_mlft", "logreg_mlft"], t2="stack_llm", base="mt2_de"),
}
# v5.7: cùng thứ hạng với "mt2", chỉ đổi LLM gán nhãn Task 2. Chạy khi RUN_T2_STRONG = True.
EXPERIMENTS["t2_strong"] = EXPERIMENTS["mt2"] | {"t2": "stack_llm2", "base": "mt2"}
# v5.9: như trên, xác suất chấm sẵn của Qwen3.5-9B. Chạy khi RUN_T2_Q9 = True.
EXPERIMENTS["t2_q9"] = EXPERIMENTS["mt2"] | {"t2": "stack_llm3", "base": "mt2"}
# v5.10: chỉ thêm nhóm "mt2_full" so với "mlft"; cùng 10 seed. Chạy khi RUN_MLFT_FULL = True.
MLFT_FULL_RUN = ["ltr_mlft_full", "logreg_mlft_full", "mlft_full"]
EXPERIMENTS |= {f"{m}_full": EXPERIMENTS[m] | {"features": EXPERIMENTS[m]["features"] + ["mt2_full"], "base": m} for m in ("ltr_mlft", "logreg_mlft")}
EXPERIMENTS["mlft_full"] = dict(ranker="ens", members=["ltr_mlft_full", "logreg_mlft_full"], t2="stack_llm", base="mlft")
# v5.4: với mỗi nền B, "<B>_combo_q" = B thêm feature qwenft (cũng là lượt một); "<B>_combo" học lại các thành viên đó với feature
# lượt hai. Chỉ chạy cho nền ghi ở COMBO_BASE. COMBO_RUN: thứ tự chạy các thí nghiệm của từng nền.
COMBO_RUN = {}
for b in ("br_s10", "mt2", "mt2_late", "mlft"):  # "mlft": chỉ cho RUN_FINAL (v5.10), không dùng làm COMBO_BASE
    members = EXPERIMENTS[b]["members"]
    for m in members:
        with_q = EXPERIMENTS[m] | {"features": EXPERIMENTS[m]["features"] + ["qwenft"], "base": m}
        EXPERIMENTS |= {f"{m}_q": with_q, f"{b}_2p_{m}": with_q | {"pass1": f"{b}_combo_q", "base": f"{m}_q"}}
    EXPERIMENTS |= {
        f"{b}_combo_q": dict(ranker="ens", members=[f"{m}_q" for m in members], t2="stack_llm", base=b),
        f"{b}_combo":   dict(ranker="ens", members=[f"{b}_2p_{m}" for m in members], t2="stack_llm", base=b),
    }
    COMBO_RUN[b] = [f"{m}_q" for m in members] + [f"{b}_combo_q"] + [f"{b}_2p_{m}" for m in members] + [f"{b}_combo"]
FINAL_RUN = {"mlft": MT2_DE_RUN + MLFT_RUN + ["final"], "mlft_combo": MT2_DE_RUN + MLFT_RUN + COMBO_RUN["mlft"] + ["final", "final_mlft"]}
# v5.2: bỏ feature của đúng một họ nhánh, giữ nguyên pool và mọi thứ khác. Δ in ra = bản bỏ − v4_ens_br_llm, nên Δ âm nghĩa
# là họ nhánh đó có ích. Họ của từng nhánh đọc từ metadata của branches/*.parquet: sparse = RM3, SPLADE · dense = jina, Qwen3
# · graph = PageRank · colbert = ColBERTv2 · generative = HyDE, multi-query, decomposition. BM25 và e5 luôn được giữ.
for tag, family in (("no_colbert", "colbert"), ("no_gen", "generative"), ("no_sparse", "sparse"), ("no_dense", "dense"), ("no_graph", "graph")):
    kept = ALL + ["bgeft", "nliFT", "prior", f"branches-{family}"]
    EXPERIMENTS |= {
        f"ltr_{tag}":    dict(ranker="lgbm", features=kept, label="A", seeds=5, t2="nliFT", base="ltr_v4_br"),
        f"logreg_{tag}": dict(ranker="logreg", features=kept, label="A", t2="nliFT", base="logreg_v4_br"),
        tag:             dict(ranker="ens", members=[f"ltr_{tag}", f"logreg_{tag}"], t2="stack_llm", base="v4_ens_br_llm"),
    }
RUN_EXPERIMENTS = ["ltr_ft_nliFT", "ltr_v4", "logreg_v4", "v4_ens_llm", "ltr_v4_br", "logreg_v4_br", "v4_ens_br_llm",
                   "ltr_br_s10", "br_s10", "ltr_mt2", "logreg_mt2", "mt2", "ltr_mt2sub", "logreg_mt2sub", "mt2_late"]
REFERENCE = "ltr_ft_nliFT"  # mốc cho paired bootstrap: cấu hình tốt nhất của v3 (Codabench T1 AR 0.4278)
# "all" hoặc danh sách tên: mỗi thí nghiệm một ZIP exp_<pool>_<thí nghiệm>.zip. Mọi thí nghiệm vẫn có đủ số OOF trong manifest.
EXPORT_EXPERIMENTS = ["br_s10", "mt2", "mt2_late"]
BOOTSTRAP_SAMPLES = 2000
LGBM_PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], learning_rate=0.05,
                   num_leaves=15, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                   bagging_freq=1, lambda_l2=1.0, lambdarank_truncation_level=20, verbose=-1)
LGBM_ROUNDS, LGBM_EARLY_STOP = 1000, 50

# ============ C. Đường dẫn, dữ liệu, model ============
INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
# Thư mục cc27-cache của phiên trước (V4.4 hoặc V5). Để trống: tự tìm mọi thư mục cc27-cache trong INPUT_ROOT.
CACHE_IMPORT = []
ALLOW_COLD_START = False  # True: chấp nhận chạy không có cache, mọi scorer chấm lại từ đầu (rất lâu)
MAX_DEVICES = 2
LANGUAGES = ("ar", "de")
EXPECTED_CORPUS = 394269
EXPECTED_TEST_PER_LANGUAGE = 176
LABELS = ("Supports", "Refutes", "Not Enough Information")

CATALOG = {
    "mt_nllb600": ("facebook/nllb-200-distilled-600M", "f8d333a098d19b4fd9a8b18f94170487ad3f821d"),
    "mt_nllb13": ("facebook/nllb-200-distilled-1.3B", "7be3e24664b38ce1cac29b8aeed6911aa0cf0576"),
    "llm": ("Qwen/Qwen2.5-3B-Instruct", "main"),
    "dense": ("intfloat/multilingual-e5-base", "ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610"),
    "rank": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
    "rank_en": ("cross-encoder/ms-marco-MiniLM-L12-v2", "d1ad1e3531cbdbea05902537c4c01e107f99e3d1"),
    "qwen": ("Qwen/Qwen3-Reranker-4B", "f16fc5d5d2b9b1d0db8280929242745d79794ef5"),
    "qwen_ft": ("Qwen/Qwen3-Reranker-4B", "f16fc5d5d2b9b1d0db8280929242745d79794ef5"),  # nền cho LoRA, cùng checkpoint với "qwen"
    "nli": ("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"),
    "llm_t2": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),  # fp16 ≈ 8 GB: mỗi T4 một bản, không cần lượng tử hóa
    "llm_t2s": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),  # cùng họ với llm_t2; nạp 4-bit, tắt chế độ suy nghĩ
}
LOCAL_MODELS = {}  # ví dụ {"qwen": "/kaggle/input/qwen3-reranker-4b/transformers/default/1"}
VIEW_ROLE = {"nllb600": "mt_nllb600", "nllb13": "mt_nllb13", "llm_tr": "llm", "llm_kw": "llm"}
MT_LANG = {"ar": "apc_Arab", "de": "deu_Latn"}
LANG_NAME = {"ar": "Levantine Arabic", "de": "German"}
DENSE_LENGTH, RANK_LENGTH, NLI_LENGTH, QWEN_LENGTH = 320, 512, 512, 768
DENSE_BATCH, RANK_BATCH, MINI_BATCH, NLI_BATCH, QWEN_BATCH, LLM_BATCH = 24, 8, 32, 8, 2, 8
BLOCK_SIZE = 4096
RRF_K, TOP_K = 40, 10
POOL_WEIGHTS = {"bm25": .30, "bm25rare": .10, "dense_orig": .33, "dense": .27}  # = v2 với sparse weight .40
QWEN_INSTRUCTION = ("Find scientific evidence that can verify the climate claim. "
                    "Relevant evidence may support or contradict the claim; "
                    "exclude merely topical material without bearing on the claim.")
