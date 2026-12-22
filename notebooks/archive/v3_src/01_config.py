%%cc_stage 01_config
from datetime import datetime, timezone
from pathlib import Path
import os
import re
import time

RUN_START = time.time()
VERSION = "3.0.0"
SEED = 27

# ============ A. TẦNG GPU: những gì được tính (mỗi thứ tính một lần, cache theo shard) ============
# View tiếng Anh của claim. View đầu tiên là view chính (cross-encoder "_en", NLI, evidence window).
#   nllb600: NLLB-200-distilled-600M (giống v2.1.0) · nllb13: NLLB-200-distilled-1.3B
#   llm_tr: LLM dịch · llm_kw: LLM viết lại thành truy vấn khoa học (chỉ diễn đạt lại claim, không thêm dữ kiện)
VIEWS = ["nllb13"]  # phiên 3 (RUN_ID ...20261215T114613Z) chạy nllb13; phiên 1/2 dùng nllb600
BRANCH_K = 600       # độ sâu mỗi nhánh truy hồi
POOL_K = 280         # kích thước pool ứng viên cố định cho mọi claim train + test
QWEN_POOL = 60       # Qwen3-Reranker-4B chấm top-N của cascade zero-shot
NLI_POOL = 30        # NLI zero-shot chấm top-N của cascade (+ mọi cặp train có annotation)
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

# ============ B. TẦNG CPU: các thí nghiệm fusion trên score store ============
# ranker: "rrf" (không học) · "lgbm" (LightGBM LambdaRank) · "logreg" (logistic regression pointwise)
# features: nhóm "retrieval", "ret:<view>", "meta", "bge0", "minilm", "qwen", "nli", "nliFT", "bgeft" hoặc tên cột
# label: "A" (S/R=2, NEI=1, chưa annotation=0) · "SR" (S/R=1, còn lại 0) · "B" (mọi cặp có annotation=1)
# t2: bộ phân loại Task 2 trên top 10: "nli0" (DeBERTa zero-shot) · "nliFT" (DeBERTa fine-tune OOF)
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
}
# Phiên 1 chỉ chạy 9 thí nghiệm đầu (scorer zero-shot). Phiên 3 (nllb13) chạy đủ 12 thí nghiệm.
RUN_EXPERIMENTS = ["rrf_v2", "rrf_v2_qwen", "ltr_base", "ltr_qwen", "ltr_all", "ltr_all_SR", "ltr_all_B",
                   "ltr_no_ret", "logreg_all", "rrf_ft_qwen", "ltr_ft", "ltr_ft_nliFT"]
REFERENCE = "rrf_v2_qwen"   # mốc cho paired bootstrap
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
    "nli": ("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"),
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


# ---------- Suy ra scorer và model cần tính từ các thí nghiệm được chạy ----------
SCORER_NAMES = ("bge0", "minilm", "qwen4", "nli0", "bgeft", "nliFT")
GROUP_SCORER = {"bge0": "bge0", "minilm": "minilm", "qwen": "qwen4", "nli": "nli0", "nliFT": "nliFT", "bgeft": "bgeft"}
BASE_GROUPS = {"retrieval", "meta"}


def scorer_of(column):
    head = column.split("_")[0]
    return head if head in SCORER_NAMES else None


unknown = [n for n in RUN_EXPERIMENTS + [REFERENCE] if n not in EXPERIMENTS]
if unknown:
    raise ValueError(f"Thí nghiệm không có trong EXPERIMENTS: {unknown}")
if REFERENCE not in RUN_EXPERIMENTS:
    raise ValueError("REFERENCE phải nằm trong RUN_EXPERIMENTS.")
NEEDED_SCORERS = {"bge0", "minilm", "nli0"}  # bge0 + minilm dựng cascade; nli0 cho Task 2 mặc định
for name in RUN_EXPERIMENTS:
    spec = EXPERIMENTS[name]
    if spec.get("ranker") not in {"rrf", "lgbm", "logreg"}:
        raise ValueError(f"{name}: ranker không hợp lệ")
    if spec.get("ranker") == "rrf" and not spec.get("rrf"):
        raise ValueError(f"{name}: ranker rrf cần danh sách rrf")
    if spec.get("ranker") != "rrf" and not spec.get("features"):
        raise ValueError(f"{name}: cần features")
    if spec.get("label", "A") not in {"A", "SR", "B"} or spec.get("t2", "nli0") not in {"nli0", "nliFT"}:
        raise ValueError(f"{name}: label/t2 không hợp lệ")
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
    NEEDED_SCORERS.add(spec.get("t2", "nli0"))

if not VIEWS or len(set(VIEWS)) != len(VIEWS) or set(VIEWS) - set(VIEW_ROLE):
    raise ValueError(f"VIEWS không hợp lệ: {VIEWS}")
roles = {VIEW_ROLE[v] for v in VIEWS} | {"dense", "rank", "rank_en"}
if "qwen4" in NEEDED_SCORERS:
    roles.add("qwen")
if NEEDED_SCORERS & {"nli0", "nliFT"}:
    roles.add("nli")
MODELS = {role: CATALOG[role] for role in CATALOG if role in roles}
if not (BRANCH_K >= POOL_K >= max(QWEN_POOL, NLI_POOL, FT_POOL) >= TOP_K == 10):
    raise ValueError("Cần BRANCH_K >= POOL_K >= QWEN/NLI/FT_POOL >= TOP_K = 10.")
if not (FT_NEG_RANKS[0] < FT_NEG_RANKS[1] <= POOL_K and N_FOLDS >= 3 and FT_GROUP >= 2):
    raise ValueError("Kiểm tra FT_NEG_RANKS / N_FOLDS / FT_GROUP.")
if not LANGUAGES or len(set(LANGUAGES)) != len(LANGUAGES) or set(LANGUAGES) - {"ar", "de"}:
    raise ValueError("Kiểm tra LANGUAGES.")
VERSION_ID = f"cc27-v{VERSION}"
RUN_ID = f"{VERSION_ID}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
print("Scorer cần tính:", sorted(NEEDED_SCORERS), "· model:", sorted(MODELS), "· view:", VIEWS)
