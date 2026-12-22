%%cc_stage 01_config
from datetime import datetime, timezone
from pathlib import Path
import os
import re
import time

RUN_START = time.time()
VERSION = "4.4.1"
SEED = 27

# ============ A. TẦNG GPU: những gì được tính (mỗi thứ tính một lần, cache theo shard) ============
# View tiếng Anh của claim. View đầu tiên là view chính (cross-encoder "_en", NLI, evidence window).
#   nllb600: NLLB-200-distilled-600M (giống v2.1.0) · nllb13: NLLB-200-distilled-1.3B
#   llm_tr: LLM dịch · llm_kw: LLM viết lại thành truy vấn khoa học (chỉ diễn đạt lại claim, không thêm dữ kiện)
VIEWS = ["nllb13"]  # trùng cache v3 phiên 3 (RUN_ID ...20261215T114613Z); đổi view là chấm lại mọi scorer
BRANCH_K = 600       # độ sâu mỗi nhánh truy hồi
POOL_K = 280         # pool gốc (giữ 280 để dùng lại cache v3); mở rộng thêm bằng POOL_EXT_K / NN_POOL_CLAIMS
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

# ---- v4: tăng recall của pool và độ phủ của scorer đắt ----
# Mặc định v4.4 = pool jina: JINA_POOL=120 thay cho hai phần mở rộng của phiên B.
# Quay về phiên B (RUN_ID ...20261217T191701Z): JINA_POOL=0, POOL_EXT_K=400, NN_POOL_CLAIMS=20, STAGE1=True, QWEN_EN_POOL=0.
# Phiên A: mọi cờ 0 / False.
# Mọi điểm đã có trong cache được giữ; chỉ các cặp MỚI được chấm (delta), nên phiên bật các cờ này không chấm lại từ đầu.
POOL_EXT_K = 0        # > POOL_K: thêm ứng viên hạng POOL_K..POOL_EXT_K của fusion. 0 = tắt
NN_POOL_CLAIMS = 0    # > 0: thêm abstract có annotation của N claim train gần nhất (TF-IDF, ngoài fold). 0 = tắt
STAGE1 = True         # True: cascade học được (LightGBM OOF trên feature rẻ) chọn thêm ứng viên cho Qwen/BGE-ft/NLI
QWEN_EN_POOL = 0      # > 0: Qwen chấm thêm claim bản dịch (view chính) trên top-N của cascade. 0 = tắt
# ---- v4.4: ứng viên từ nhánh dense mạnh hơn (jina-embeddings-v5-text-small) ----
# Vector đã tính local (scripts/dense_trial/), đóng gói thành cc27-jina5s-branches.npz và gắn làm Input (Kaggle Dataset riêng tư).
# Logistic regression ngoài fold trên 4 nhánh cũ + 2 nhánh jina chọn JINA_POOL ứng viên ngoài pool gốc. jina chỉ dùng để
# tạo pool, không làm feature xếp hạng (đo offline: không giúp).
JINA_POOL = 120       # số ứng viên thêm cho mỗi claim. 0 = tắt
JINA_DEPTH = 600      # độ sâu mỗi nhánh jina
JINA_FILE = None      # None: tự tìm cc27-jina5s-branches.npz trong INPUT_ROOT; hoặc ghi đường dẫn
# Pool (POOL_EXT_K, NN_POOL_CLAIMS) của các phiên trước: cặp trùng với pool mới lấy lại điểm từ shard cũ, khỏi chấm lại.
REUSE_POOLS = [(400, 20), (600, 20)]
# Feature "prior" (CPU): abstract từng có annotation với claim train khác và với claim train láng giềng.
# Tính lồng theo fold (không dùng nhãn của fold đang dự đoán), nên không rò nhãn.
PRIOR_KNN = 20        # số claim train láng giềng (TF-IDF trên view chính) cho feature nn_*

# ---- v4.1: LLM gán nhãn Task 2 (G3) ----
# Một LLM instruct đọc claim (gốc + bản dịch view chính) và abstract, trả lời A/B/C (Supports / Refutes / NEI).
# Lấy logit của 3 token đáp án ở vị trí sinh đầu tiên (một lượt forward, không generate) -> xác suất llm_S/R/N.
# Chỉ chấm các cặp Task 2 cần: mọi cặp train có annotation (để học stack) + top 10 test của thí nghiệm t2="stack_llm".
# Zero-shot, không học gì trên dữ liệu, nên điểm của cặp train không phụ thuộc fold. Cache theo shard như scorer khác.
LLM_T2_LENGTH = 1024  # tối đa token mỗi prompt; abstract bị cắt cho vừa
LLM_T2_BATCH = 4
LLM_T2_ANSWERS = ("A", "B", "C")  # token đáp án, cùng thứ tự với LABELS (Supports, Refutes, NEI)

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
# features: nhóm "retrieval", "ret:<view>", "meta", "prior", "bge0", "minilm", "qwen", "nli", "nliFT", "bgeft", "qwenft" hoặc tên cột
# label: "A" (S/R=2, NEI=1, chưa annotation=0) · "SR" (S/R=1, còn lại 0) · "B" (mọi cặp có annotation=1)
# seeds: số seed LightGBM (trung bình hạng trong claim); mặc định 1 = giống v3
# base: thí nghiệm đứng trước để so T1 ghép cặp (in thêm dòng so sánh, ngoài REFERENCE)
# t2: bộ phân loại Task 2 trên top 10: "nli0" (DeBERTa zero-shot) · "nliFT" (DeBERTa fine-tune OOF)
#     · "stack" (logistic regression OOF trên xác suất nli0 + nliFT, điểm reranker và hạng; cần cả nli0 lẫn nliFT)
#     · "stack_llm" (v4.1: như "stack", thêm xác suất A/B/C của LLM gán nhãn; cần thêm model llm_t2)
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
    # v4.3 (số liệu cho paper): bỏ đúng nhóm "prior", mọi thứ khác giữ nguyên. Δ in ra = bản bỏ prior − bản đủ.
    "ltr_v4_np":    dict(ranker="lgbm", features=ALL + ["bgeft", "nliFT"], label="A", seeds=5, t2="nliFT", base="ltr_v4"),
    "logreg_v4_np": dict(ranker="logreg", features=ALL + ["bgeft", "nliFT"], label="A", t2="nliFT", base="logreg_v4"),
    "v4_ens_np":    dict(ranker="ens", members=["ltr_v4_np", "logreg_v4_np"], t2="stack", base="v4_ens"),
}
# v4.4: chỉ đổi pool so với phiên B, nên mặc định chỉ chạy các thí nghiệm của phiên B. Có thể nối thêm:
#   "v4_ens_llm" (v4.1) · "ltr_v4_np", "logreg_v4_np", "v4_ens_np" (v4.3) · "ltr_v4_qft", "logreg_v4_qft", "v4_ens_qft" (v4.2).
# Với v4.1 / v4.2, thêm output phiên đó vào CACHE_IMPORT để dùng lại điểm và LoRA đã học.
RUN_EXPERIMENTS = ["rrf_v2_qwen", "ltr_ft_nliFT", "ltr_v4", "logreg_v4", "v4_ens", "v4_ens_nliFT", "v4_ens_llm", "ltr_v4_qft", "logreg_v4_qft", "v4_ens_qft", "v4_ens_qft_llm"]
REFERENCE = "ltr_ft_nliFT"  # mốc cho paired bootstrap: cấu hình tốt nhất của v3 (Codabench T1 AR 0.4278)
EXPORT_EXPERIMENTS = "all"  # "all" hoặc danh sách tên: mỗi thí nghiệm một ZIP
BOOTSTRAP_SAMPLES = 2000
LGBM_PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], learning_rate=0.05,
                   num_leaves=15, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                   bagging_freq=1, lambda_l2=1.0, lambdarank_truncation_level=20, verbose=-1)
LGBM_ROUNDS, LGBM_EARLY_STOP = 1000, 50

# ============ C. Đường dẫn, dữ liệu, model ============
INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
OUTPUT_DIR = WORK_DIR / "submissions"
# Cache nằm trong /kaggle/working để còn lại sau phiên (kể cả khi dừng vì hết ngân sách thời gian).
CACHE_DIR = WORK_DIR / "cc27-cache"
# Gắn output của phiên trước (v3 hoặc v2.2 ablation) làm Input rồi điền thư mục cc27-cache của nó.
# v4.4: điền output phiên D (RUN_ID ...20261218T103223Z, có đủ shard của phiên A-D). Chạy tiếp phiên bị dừng: điền output phiên đó.
# Bỏ trống mà bật cờ GPU v4 sẽ báo lỗi ngay.
CACHE_IMPORT = []  # ví dụ ["/kaggle/input/notebooks/<user>/<notebook-phien-truoc>"] (thư mục gốc hoặc .../cc27-cache đều được)
CORPUS_FILES = []
TEST_FILES = {}
TRAIN_FILES = {}
LANGUAGES = ("ar", "de")
EXPECTED_CORPUS = 394269
EXPECTED_TEST_PER_LANGUAGE = 176
LABELS = ("Supports", "Refutes", "Not Enough Information")

CATALOG = {
    "mt_nllb600": ("facebook/nllb-200-distilled-600M", "f8d333a098d19b4fd9a8b18f94170487ad3f821d"),
    "mt_nllb13": ("facebook/nllb-200-distilled-1.3B", "main"),
    "llm": ("Qwen/Qwen2.5-3B-Instruct", "main"),
    "dense": ("intfloat/multilingual-e5-base", "ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610"),
    "rank": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
    "rank_en": ("cross-encoder/ms-marco-MiniLM-L12-v2", "d1ad1e3531cbdbea05902537c4c01e107f99e3d1"),
    "qwen": ("Qwen/Qwen3-Reranker-4B", "f16fc5d5d2b9b1d0db8280929242745d79794ef5"),
    "qwen_ft": ("Qwen/Qwen3-Reranker-4B", "f16fc5d5d2b9b1d0db8280929242745d79794ef5"),  # nền cho LoRA, cùng checkpoint với "qwen"
    "nli": ("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"),
    "llm_t2": ("Qwen/Qwen3-4B-Instruct-2507", "main"),  # fp16 ≈ 8 GB: mỗi T4 một bản, không cần lượng tử hóa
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


class BudgetExceeded(RuntimeError):
    """Hết TIME_BUDGET_HOURS: dừng sạch, cache đã ghi vẫn dùng lại được ở phiên sau."""


# CACHE_IMPORT trỏ vào thư mục output gốc của phiên trước (chứa cc27-cache/) thì tự dùng thư mục cc27-cache
# bên trong. Nếu không, cache bị chép lồng thành cc27-cache/cc27-cache và mọi scorer bị chấm lại từ đầu.
def resolve_cache_import(path):
    path = Path(path)
    inner = path / CACHE_DIR.name
    if path.name != CACHE_DIR.name and inner.is_dir():
        print(f"CACHE_IMPORT: {path} là thư mục output gốc, dùng {inner}")
        return inner
    return path


CACHE_IMPORT = [resolve_cache_import(p) for p in CACHE_IMPORT]
if (POOL_EXT_K or NN_POOL_CLAIMS or JINA_POOL or STAGE1 or QWEN_EN_POOL) and not CACHE_IMPORT:
    raise ValueError("Cờ GPU v4 (POOL_EXT_K / NN_POOL_CLAIMS / JINA_POOL / STAGE1 / QWEN_EN_POOL) đang bật nhưng CACHE_IMPORT trống: "
                     "cần output của phiên trước làm Input, nếu không mọi scorer bị chấm lại từ đầu. "
                     "Chạy phiên A thì đặt các cờ này về 0 / False.")
if JINA_POOL:  # kiểm tra ngay ở đầu phiên, trước khi tốn thời gian truy hồi
    found = [Path(JINA_FILE)] if JINA_FILE else sorted(INPUT_ROOT.rglob("cc27-jina5s-branches.npz"))
    if len(found) != 1 or not found[0].is_file():
        raise FileNotFoundError(f"JINA_POOL > 0 cần đúng một tệp cc27-jina5s-branches.npz trong {INPUT_ROOT}; tìm thấy: {found}")
    JINA_FILE = found[0]
    print("Ứng viên jina:", JINA_FILE)


# ---------- Suy ra scorer và model cần tính từ các thí nghiệm được chạy ----------
SCORER_NAMES = ("bge0", "minilm", "qwen4", "nli0", "bgeft", "nliFT", "qwenft")
GROUP_SCORER = {"bge0": "bge0", "minilm": "minilm", "qwen": "qwen4", "nli": "nli0", "nliFT": "nliFT", "bgeft": "bgeft",
                "qwenft": "qwenft"}
BASE_GROUPS = {"retrieval", "meta", "prior"}


def scorer_of(column):
    head = column.split("_")[0]
    return head if head in SCORER_NAMES else None


unknown = [n for n in RUN_EXPERIMENTS + [REFERENCE] if n not in EXPERIMENTS]
if unknown:
    raise ValueError(f"Thí nghiệm không có trong EXPERIMENTS: {unknown}")
if REFERENCE not in RUN_EXPERIMENTS:
    raise ValueError("REFERENCE phải nằm trong RUN_EXPERIMENTS.")
NEEDED_SCORERS = {"bge0", "minilm", "nli0"}  # bge0 + minilm dựng cascade; nli0 cho Task 2 mặc định
for position, name in enumerate(RUN_EXPERIMENTS):
    spec = EXPERIMENTS[name]
    if spec.get("ranker") not in {"rrf", "lgbm", "logreg", "ens"}:
        raise ValueError(f"{name}: ranker không hợp lệ")
    if spec.get("ranker") == "rrf" and not spec.get("rrf"):
        raise ValueError(f"{name}: ranker rrf cần danh sách rrf")
    if spec.get("ranker") == "ens":
        members = spec.get("members", [])
        if len(members) < 2 or any(m not in RUN_EXPERIMENTS[:position] or EXPERIMENTS[m]["ranker"] not in {"lgbm", "logreg"} for m in members):
            raise ValueError(f"{name}: members phải là >= 2 thí nghiệm lgbm/logreg đứng trước {name} trong RUN_EXPERIMENTS")
    elif spec.get("ranker") != "rrf" and not spec.get("features"):
        raise ValueError(f"{name}: cần features")
    if (spec.get("label", "A") not in {"A", "SR", "B"} or spec.get("t2", "nli0") not in {"nli0", "nliFT", "stack", "stack_llm"}
            or int(spec.get("seeds", 1)) < 1):
        raise ValueError(f"{name}: label/t2/seeds không hợp lệ")
    if spec.get("base") and spec["base"] not in RUN_EXPERIMENTS[:position]:
        raise ValueError(f"{name}: base={spec['base']} phải đứng trước {name} trong RUN_EXPERIMENTS")
    for item in spec.get("features", []):
        if item in GROUP_SCORER:
            NEEDED_SCORERS.add(GROUP_SCORER[item])
        elif item.startswith("ret:"):
            if item[4:] not in VIEWS:
                raise ValueError(f"{name}: {item} cần view {item[4:]} trong VIEWS")
        elif item not in BASE_GROUPS and scorer_of(item):
            NEEDED_SCORERS.add(scorer_of(item))
    for column, _ in spec.get("rrf", []):
        if scorer_of(column):
            NEEDED_SCORERS.add(scorer_of(column))
    if spec.get("qwen_weight"):
        NEEDED_SCORERS.add("qwen4")
    t2 = spec.get("t2", "nli0")
    NEEDED_SCORERS.update({"nli0", "nliFT"} if t2.startswith("stack") else {t2})
    if t2 == "stack_llm":
        NEEDED_SCORERS.add("llm_t2")
if QWEN_EN_POOL and "qwen4" not in NEEDED_SCORERS:
    raise ValueError("QWEN_EN_POOL > 0 cần một thí nghiệm dùng nhóm feature 'qwen'.")

if not VIEWS or len(set(VIEWS)) != len(VIEWS) or set(VIEWS) - set(VIEW_ROLE):
    raise ValueError(f"VIEWS không hợp lệ: {VIEWS}")
roles = {VIEW_ROLE[v] for v in VIEWS} | {"dense", "rank", "rank_en"}
if "qwen4" in NEEDED_SCORERS:
    roles.add("qwen")
if NEEDED_SCORERS & {"nli0", "nliFT"}:
    roles.add("nli")
if "qwenft" in NEEDED_SCORERS:
    roles.add("qwen_ft")
    NEEDED_SCORERS.add("qwen4")  # cổng dừng sớm so với Qwen zero-shot trên cùng top 30
    roles.add("qwen")
    if not (TOP_K <= QFT_POOL <= QWEN_POOL and 0 <= QFT_NEG_RANKS[0] < QFT_NEG_RANKS[1] <= POOL_K and QFT_GROUP >= 2
            and min(QFT_MAX_POS, QFT_LAYERS, QFT_RANK, QFT_EPOCHS, QFT_ACCUM) >= 1 and 0 <= QFT_WARMUP < 1):
        raise ValueError("Kiểm tra các tham số QFT_*.")
    if not QFT_GATE_FOLDS or len(set(QFT_GATE_FOLDS)) != len(QFT_GATE_FOLDS) or set(QFT_GATE_FOLDS) - set(range(N_FOLDS)):
        raise ValueError("QFT_GATE_FOLDS phải là các fold khác nhau trong 0..N_FOLDS-1.")
if "llm_t2" in NEEDED_SCORERS:
    roles.add("llm_t2")
MODELS = {role: CATALOG[role] for role in CATALOG if role in roles}
if not (BRANCH_K >= POOL_K >= max(QWEN_POOL, NLI_POOL, FT_POOL) >= TOP_K == 10):
    raise ValueError("Cần BRANCH_K >= POOL_K >= QWEN/NLI/FT_POOL >= TOP_K = 10.")
if not (FT_NEG_RANKS[0] < FT_NEG_RANKS[1] <= POOL_K and N_FOLDS >= 3 and FT_GROUP >= 2):
    raise ValueError("Kiểm tra FT_NEG_RANKS / N_FOLDS / FT_GROUP.")
if POOL_EXT_K and not POOL_K < POOL_EXT_K <= BRANCH_K:
    raise ValueError("Cần POOL_K < POOL_EXT_K <= BRANCH_K (hoặc POOL_EXT_K = 0).")
if not 0 <= JINA_POOL <= JINA_DEPTH or any(not POOL_K < ext <= BRANCH_K or nn < 0 for ext, nn in REUSE_POOLS):
    raise ValueError("Kiểm tra JINA_POOL / JINA_DEPTH / REUSE_POOLS.")
if LLM_T2_LENGTH < 256 or LLM_T2_BATCH < 1:
    raise ValueError("Kiểm tra LLM_T2_LENGTH / LLM_T2_BATCH.")
if NN_POOL_CLAIMS < 0 or QWEN_EN_POOL < 0 or QWEN_EN_POOL > POOL_K or PRIOR_KNN < 1:
    raise ValueError("Kiểm tra NN_POOL_CLAIMS / QWEN_EN_POOL / PRIOR_KNN.")
if not LANGUAGES or len(set(LANGUAGES)) != len(LANGUAGES) or set(LANGUAGES) - {"ar", "de"}:
    raise ValueError("Kiểm tra LANGUAGES.")
VERSION_ID = f"cc27-v{VERSION}"
RUN_ID = f"{VERSION_ID}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
print("Scorer cần tính:", sorted(NEEDED_SCORERS), "· model:", sorted(MODELS), "· view:", VIEWS)
