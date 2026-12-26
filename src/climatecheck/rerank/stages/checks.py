"""Suy ra model và scorer cần chạy từ cấu hình, kiểm tra đầu vào trước khi tốn thời gian GPU."""
import base64
import gzip
import json
import os
import time
from datetime import datetime, timezone

import pyarrow.parquet as pq

OUTPUT_DIR = WORK_DIR / "submissions"
CACHE_DIR = WORK_DIR / "cc27-cache"  # còn lại sau phiên, kể cả khi dừng vì hết ngân sách


class BudgetExceeded(RuntimeError):
    """Hết TIME_BUDGET_HOURS: dừng sạch, cache đã ghi vẫn dùng lại được ở phiên sau."""


# ---------- Cache và pool đầu vào: kiểm tra ngay ở đầu phiên ----------
def resolve_cache_import(path):
    """CACHE_IMPORT có thể là thư mục output gốc (chứa cc27-cache/) hoặc chính cc27-cache."""
    path = Path(path)
    inner = path / CACHE_DIR.name
    return inner if path.name != CACHE_DIR.name and inner.is_dir() else path


CACHE_IMPORT = ([resolve_cache_import(p) for p in CACHE_IMPORT] if CACHE_IMPORT
                else sorted(p for p in INPUT_ROOT.rglob(CACHE_DIR.name) if p.is_dir()))
print("Cache của phiên trước:", [str(p) for p in CACHE_IMPORT] or "không có")
if not CACHE_IMPORT and not ALLOW_COLD_START and not CACHE_DIR.is_dir():
    raise ValueError("Không thấy thư mục cc27-cache nào trong Input. Gắn output của notebook V4.4 (hoặc của chính notebook này ở phiên trước); "
                     "nếu không, mọi scorer bị chấm lại từ đầu. Vẫn muốn chạy thì đặt ALLOW_COLD_START = True.")


def one_file(pattern, source):
    found = sorted(INPUT_ROOT.rglob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(f"Cần đúng một tệp {pattern} (output {source}) trong {INPUT_ROOT}; tìm thấy: {[str(p) for p in found]}")
    return found[0]


SHARED_MANIFEST = one_file("shared_manifest.json", "notebook 00")
SHARED = json.loads(SHARED_MANIFEST.read_text(encoding="utf-8"))
SHARED_DIR = SHARED_MANIFEST.parent
missing = [n for n in ("corpus.parquet", "claims.parquet", "judgments.parquet", SHARED["translation_file"]) if not (SHARED_DIR / n).is_file()]
if missing:
    raise FileNotFoundError(f"Output notebook 00 thiếu tệp {missing} trong {SHARED_DIR}. Gắn nguyên thư mục shared/.")
POOL_FILE = one_file(f"pools/{POOL_EXPERIMENT}.parquet", "notebook 06 hoặc 07")
POOL_META = json.loads(pq.read_schema(POOL_FILE).metadata[b"cc27_pool"])
if POOL_META["shared_key"] != SHARED["shared_key"]:
    raise ValueError(f"{POOL_FILE} được tạo từ output notebook 00 khác với bản đang gắn.")
print(f"Pool {POOL_EXPERIMENT}: {POOL_FILE} · nhánh {POOL_META['branches']}")


# ---------- Suy ra scorer và model cần tính từ các thí nghiệm được chạy ----------
SCORER_NAMES = ("bge0", "minilm", "qwen4", "nli0", "bgeft", "nliFT", "qwenft", "mlft")
GROUP_SCORER = {"bge0": "bge0", "minilm": "minilm", "qwen": "qwen4", "nli": "nli0", "nliFT": "nliFT", "bgeft": "bgeft",
                "qwenft": "qwenft", "mlft": "mlft"}
BASE_GROUPS = {"retrieval", "meta", "prior", "branches", "mt2", "prior_mt2", "mt2_full", "mt2de", "prior_mt2de"}


def scorer_of(column):
    head = column.split("_")[0]
    return head if head in SCORER_NAMES else None


if COMBO_BASE:
    if COMBO_BASE not in COMBO_RUN or COMBO_BASE == "mlft":
        raise ValueError(f"COMBO_BASE={COMBO_BASE!r} không hợp lệ; dùng một trong {sorted(set(COMBO_RUN) - {'mlft'})} hoặc để trống.")
    if not {COMBO_BASE, "mt2", "mt2_late"} <= set(RUN_EXPERIMENTS):  # cần để kiểm tra nền có đúng là cấu hình do quy tắc mt2 chọn
        raise ValueError("COMBO_BASE cần br_s10, mt2 và mt2_late trong RUN_EXPERIMENTS.")
    RUN_EXPERIMENTS = RUN_EXPERIMENTS + [n for n in COMBO_RUN[COMBO_BASE] if n not in RUN_EXPERIMENTS]
    if EXPORT_EXPERIMENTS != "all":
        EXPORT_EXPERIMENTS = list(dict.fromkeys([*EXPORT_EXPERIMENTS, COMBO_BASE, f"{COMBO_BASE}_combo"]))
if RUN_MT2_FULL:
    if "mt2" not in RUN_EXPERIMENTS:
        raise ValueError("RUN_MT2_FULL cần ltr_mt2, logreg_mt2 và mt2 trong RUN_EXPERIMENTS để làm mốc.")
    RUN_EXPERIMENTS = RUN_EXPERIMENTS + [n for n in MT2_FULL_RUN if n not in RUN_EXPERIMENTS]
    if EXPORT_EXPERIMENTS != "all":
        EXPORT_EXPERIMENTS = list(dict.fromkeys([*EXPORT_EXPERIMENTS, "mt2", "mt2_full"]))
if RUN_MT2_DE:
    if "mt2" not in RUN_EXPERIMENTS:
        raise ValueError("RUN_MT2_DE cần ltr_mt2, logreg_mt2 và mt2 trong RUN_EXPERIMENTS để làm mốc.")
    RUN_EXPERIMENTS = RUN_EXPERIMENTS + [n for n in MT2_DE_RUN if n not in RUN_EXPERIMENTS]
    if EXPORT_EXPERIMENTS != "all":
        EXPORT_EXPERIMENTS = list(dict.fromkeys([*EXPORT_EXPERIMENTS, "mt2", "mt2_de"]))
if RUN_T2_STRONG:
    if "mt2" not in RUN_EXPERIMENTS:
        raise ValueError("RUN_T2_STRONG cần ltr_mt2, logreg_mt2 và mt2 trong RUN_EXPERIMENTS để làm mốc.")
    RUN_EXPERIMENTS = RUN_EXPERIMENTS + [n for n in ["t2_strong"] if n not in RUN_EXPERIMENTS]
    if EXPORT_EXPERIMENTS != "all":
        EXPORT_EXPERIMENTS = list(dict.fromkeys([*EXPORT_EXPERIMENTS, "mt2", "t2_strong"]))
if RUN_MLFT:  # khối mới luôn thêm vào cuối danh sách: thứ tự bootstrap của các thí nghiệm trước không đổi
    if "mt2" not in RUN_EXPERIMENTS:
        raise ValueError("RUN_MLFT cần ltr_mt2, logreg_mt2 và mt2 trong RUN_EXPERIMENTS để làm mốc.")
    RUN_EXPERIMENTS = RUN_EXPERIMENTS + [n for n in MT2_DE_RUN + MLFT_RUN if n not in RUN_EXPERIMENTS]
    if EXPORT_EXPERIMENTS != "all":
        EXPORT_EXPERIMENTS = list(dict.fromkeys([*EXPORT_EXPERIMENTS, "mt2", "mt2_de", "mlft"]))
if RUN_T2_Q9:
    if "mt2" not in RUN_EXPERIMENTS:
        raise ValueError("RUN_T2_Q9 cần ltr_mt2, logreg_mt2 và mt2 trong RUN_EXPERIMENTS để làm mốc.")
    RUN_EXPERIMENTS = RUN_EXPERIMENTS + [n for n in ["t2_q9"] if n not in RUN_EXPERIMENTS]
    if EXPORT_EXPERIMENTS != "all":
        EXPORT_EXPERIMENTS = list(dict.fromkeys([*EXPORT_EXPERIMENTS, "mt2", "t2_q9"]))
if RUN_FINAL:
    if RUN_FINAL not in FINAL_RUN:
        raise ValueError(f"RUN_FINAL={RUN_FINAL!r} không hợp lệ; dùng một trong {sorted(FINAL_RUN)} hoặc để trống.")
    if "mt2" not in RUN_EXPERIMENTS:
        raise ValueError("RUN_FINAL cần ltr_mt2, logreg_mt2 và mt2 trong RUN_EXPERIMENTS để làm mốc.")
    # Định nghĩa ở đây, không ở config: CONFIG của notebook được áp sau stage config.
    EXPERIMENTS |= {name: EXPERIMENTS[source] | {"t2": "stack_llm3", "base": "mt2"} for name, source in (("final", RUN_FINAL), ("final_mlft", "mlft"))}
    RUN_EXPERIMENTS = RUN_EXPERIMENTS + [n for n in FINAL_RUN[RUN_FINAL] if n not in RUN_EXPERIMENTS]
    if EXPORT_EXPERIMENTS != "all":
        EXPORT_EXPERIMENTS = list(dict.fromkeys([*EXPORT_EXPERIMENTS, "mt2", "mlft", *(n for n in ("final", "final_mlft") if n in RUN_EXPERIMENTS)]))
if RUN_MLFT_FULL:
    if "mlft" not in RUN_EXPERIMENTS:
        raise ValueError("RUN_MLFT_FULL cần mlft làm mốc: bật RUN_MLFT hoặc RUN_FINAL.")
    RUN_EXPERIMENTS = RUN_EXPERIMENTS + [n for n in MLFT_FULL_RUN if n not in RUN_EXPERIMENTS]
    if EXPORT_EXPERIMENTS != "all":
        EXPORT_EXPERIMENTS = list(dict.fromkeys([*EXPORT_EXPERIMENTS, "mlft", "mlft_full"]))
if RUN_FINAL_FULL:
    if not {"final", "mlft_full"} <= set(RUN_EXPERIMENTS):
        raise ValueError("RUN_FINAL_FULL cần RUN_FINAL và RUN_MLFT_FULL.")
    EXPERIMENTS["final_full"] = EXPERIMENTS["mlft_full"] | {"t2": "stack_llm3", "base": "final"}
    RUN_EXPERIMENTS = RUN_EXPERIMENTS + ["final_full"]
    if EXPORT_EXPERIMENTS != "all":
        EXPORT_EXPERIMENTS = [*EXPORT_EXPERIMENTS, "final_full"]
unknown = [n for n in RUN_EXPERIMENTS + [REFERENCE] if n not in EXPERIMENTS]
if unknown:
    raise ValueError(f"Thí nghiệm không có trong EXPERIMENTS: {unknown}")
if REFERENCE not in RUN_EXPERIMENTS:
    raise ValueError("REFERENCE phải nằm trong RUN_EXPERIMENTS.")
if EXPORT_EXPERIMENTS != "all" and (not EXPORT_EXPERIMENTS or set(EXPORT_EXPERIMENTS) - set(RUN_EXPERIMENTS)):
    raise ValueError("EXPORT_EXPERIMENTS phải là 'all' hoặc danh sách tên có trong RUN_EXPERIMENTS; "
                     f"không chạy nên không xuất được: {sorted(set(EXPORT_EXPERIMENTS) - set(RUN_EXPERIMENTS))}")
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
    if (spec.get("label", "A") not in {"A", "SR", "B"} or spec.get("t2", "nli0") not in {"nli0", "nliFT", "stack", "stack_llm", "stack_llm2", "stack_llm3"}
            or int(spec.get("seeds", 1)) < 1):
        raise ValueError(f"{name}: label/t2/seeds không hợp lệ")
    if spec.get("base") and spec["base"] not in RUN_EXPERIMENTS[:position]:
        raise ValueError(f"{name}: base={spec['base']} phải đứng trước {name} trong RUN_EXPERIMENTS")
    if spec.get("pass1") and (spec["pass1"] not in RUN_EXPERIMENTS[:position] or EXPERIMENTS[spec["pass1"]]["ranker"] != "ens"):
        raise ValueError(f"{name}: pass1={spec['pass1']} phải là thí nghiệm ens đứng trước {name} trong RUN_EXPERIMENTS")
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
    if t2 == "stack_llm2":
        NEEDED_SCORERS.add("llm_t2s")

# ---------- Nhánh mới làm feature (nhóm "branches"): kiểm tra đủ tệp ngay ở đầu phiên ----------
OLD_BRANCHES = {"bm25", "bm25_rare", "e5_en", "e5_orig"}  # notebook này tự tính lại, đã nằm trong nhóm "retrieval"
BRANCH_FILES = {}  # nhánh -> branches/<nhánh>.parquet, đúng danh sách nhánh của pool
BRANCH_FAMILY = {}  # nhánh -> họ (sparse, dense, graph, colbert, generative, agent)
BRANCH_DROPS = {x: x.split("-", 1)[1] for n in RUN_EXPERIMENTS for x in EXPERIMENTS[n].get("features", []) if x.startswith("branches-")}
if BRANCH_DROPS or any("branches" in EXPERIMENTS[n].get("features", []) for n in RUN_EXPERIMENTS):
    names = [b for b in POOL_META["branches"] if b not in OLD_BRANCHES]
    absent = [b for b in names if not any(INPUT_ROOT.rglob(f"branches/{b}.parquet"))]
    if absent or not names:
        raise FileNotFoundError(f"Thí nghiệm '_br' và 'no_*' cần hạng và điểm của các nhánh trong pool {POOL_EXPERIMENT}; thiếu {absent or 'mọi nhánh mới'}. "
                                "Gắn output của notebook 01, 02, 03, 04, 05 (thêm 07 với pool E5), hoặc bỏ các tên có '_br' và 'no_' khỏi RUN_EXPERIMENTS.")
    for b in names:
        BRANCH_FILES[b] = one_file(f"branches/{b}.parquet", "notebook 01-05 hoặc 07")
        meta = json.loads((pq.read_schema(BRANCH_FILES[b]).metadata or {}).get(b"cc27", b"{}"))
        if meta.get("shared_key") != SHARED["shared_key"] or meta.get("retriever") != b:
            raise ValueError(f"{BRANCH_FILES[b]} không phải nhánh {b} được tính từ output notebook 00 đang gắn.")
        if meta["uses_train_labels"] and not meta["oof"]:
            raise ValueError(f"{BRANCH_FILES[b]} học từ nhãn train nhưng không phải OOF.")
        BRANCH_FAMILY[b] = meta["family"]
    print(f"Feature nhánh mới: {BRANCH_FAMILY}")
    useless = sorted(g for g, family in BRANCH_DROPS.items() if family not in BRANCH_FAMILY.values() or set(BRANCH_FAMILY.values()) == {family})
    if useless:
        raise ValueError(f"Pool {POOL_EXPERIMENT} không có họ nhánh cần bỏ, hoặc chỉ có đúng họ đó: {useless}. "
                         "Bỏ các thí nghiệm 'no_*' tương ứng khỏi RUN_EXPERIMENTS và EXPORT_EXPERIMENTS.")

# ---------- Bản dịch AR thứ hai: đọc và kiểm tra ngay ở đầu phiên (stage views kiểm tiếp nó có khớp claim gốc không) ----------
MT2_FULL_NEEDED = any("mt2_full" in EXPERIMENTS[n].get("features", []) for n in RUN_EXPERIMENTS)
if MT2_FULL_NEEDED:
    NEEDED_SCORERS |= {"bgeft", "nliFT", "qwen4"}  # dòng DE của nhóm mt2_full lặp lại điểm cũ của các scorer này
MT2_DE_NEEDED = any({"mt2de", "prior_mt2de"} & set(EXPERIMENTS[n].get("features", [])) for n in RUN_EXPERIMENTS)
MT2_NEEDED = MT2_FULL_NEEDED or MT2_DE_NEEDED or any({"mt2", "prior_mt2"} & set(EXPERIMENTS[n].get("features", [])) for n in RUN_EXPERIMENTS)
if MT2_NEEDED:
    MT2 = json.loads(Path(MT2_FILE or DATA_DIR / "claims_ar_mt2.json").read_text(encoding="utf-8"))
    print(f"Bản dịch AR thứ hai: {len(MT2['texts'])} claim · {MT2['translator']}")
if MT2_DE_NEEDED:
    MT2_DE = json.loads(Path(MT2_DE_FILE or DATA_DIR / "claims_de_mt2.json").read_text(encoding="utf-8"))
    print(f"Bản dịch DE thứ hai: {len(MT2_DE['texts'])} claim · {MT2_DE['translator']}")

T2_Q9 = None
if any(EXPERIMENTS[n].get("t2") == "stack_llm3" for n in RUN_EXPERIMENTS):
    T2_Q9 = json.loads(Path(T2_Q9_FILE or DATA_DIR / "t2_q9.json").read_text(encoding="utf-8"))
    T2_Q9["scores"] = json.loads(gzip.decompress(base64.b64decode(T2_Q9.pop("scores_gz"))))  # nén để notebook không vượt giới hạn 1 MB của Kaggle
    print(f"Điểm Task 2 chấm sẵn: {sum(len(v) for by_claim in T2_Q9['scores'].values() for v in by_claim.values()):,} cặp · {T2_Q9['model']}")

# ---------- Rerank hai lượt: cần vector corpus, tìm ngay ở đầu phiên ----------
PASS2_DIR = None
if any(EXPERIMENTS[n].get("pass1") for n in RUN_EXPERIMENTS):
    for path in sorted(INPUT_ROOT.rglob(f"{PASS2_ENCODER}/vectors.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if (meta["encoder"] == PASS2_ENCODER and meta["corpus_key"] == SHARED["corpus_key"] and meta["n"] == EXPECTED_CORPUS
                and all((path.parent / f"{s}.npy").is_file() for s in range(0, meta["n"], meta["block"]))):
            PASS2_DIR, PASS2_META = path.parent, meta
            break
    if PASS2_DIR is None:
        raise FileNotFoundError(f"Rerank hai lượt cần đủ vector corpus {PASS2_ENCODER} khớp output notebook 00. Gắn Dataset vector đã dùng cho notebook 02 "
                                "(output notebook 02 không chứa vector nếu nó lấy từ Dataset đó).")
    print(f"Vector cho rerank hai lượt: {PASS2_DIR}")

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
if "llm_t2s" in NEEDED_SCORERS:
    roles.add("llm_t2s")
    if T2S_QUANT not in {"", "nf4"} or T2S_BATCH < 1:
        raise ValueError("Kiểm tra T2S_QUANT / T2S_BATCH.")
MODELS = {role: CATALOG[role] for role in CATALOG if role in roles}
if not (BRANCH_K >= POOL_K >= max(QWEN_POOL, NLI_POOL, FT_POOL) >= TOP_K == 10):
    raise ValueError("Cần BRANCH_K >= POOL_K >= QWEN/NLI/FT_POOL >= TOP_K = 10.")
if MT2_FULL_NEEDED and not (TOP_K <= MT2_BGE_POOL <= FT_POOL and TOP_K <= MT2_NLI_POOL <= NLI_POOL and TOP_K <= MT2_QWEN_POOL <= QWEN_POOL):
    raise ValueError("MT2_BGE_POOL / MT2_NLI_POOL / MT2_QWEN_POOL phải từ TOP_K đến FT_POOL / NLI_POOL / QWEN_POOL (claim DE lấy lại điểm cũ ở đó).")
if not (FT_NEG_RANKS[0] < FT_NEG_RANKS[1] <= POOL_K and N_FOLDS >= 3 and FT_GROUP >= 2):
    raise ValueError("Kiểm tra FT_NEG_RANKS / N_FOLDS / FT_GROUP.")
if any(not POOL_K < ext <= BRANCH_K or nn < 0 for ext, nn in REUSE_POOLS):
    raise ValueError("Kiểm tra REUSE_POOLS.")
if LLM_T2_LENGTH < 256 or LLM_T2_BATCH < 1:
    raise ValueError("Kiểm tra LLM_T2_LENGTH / LLM_T2_BATCH.")
if QWEN_EN_POOL < 0 or QWEN_EN_POOL > POOL_K or PRIOR_KNN < 1:
    raise ValueError("Kiểm tra QWEN_EN_POOL / PRIOR_KNN.")
if not LANGUAGES or len(set(LANGUAGES)) != len(LANGUAGES) or set(LANGUAGES) - {"ar", "de"}:
    raise ValueError("Kiểm tra LANGUAGES.")
VERSION_ID = f"cc27-v{VERSION}-{POOL_EXPERIMENT}"
RUN_ID = f"{VERSION_ID}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
MAX_ZIP_NAME = 64  # Codabench không nhận tên tệp dài hơn


def submission_name(name):
    """Tên ZIP nộp bài: exp_<pool>_<thí nghiệm>.zip. Không có thời điểm chạy: manifest ghi tên và SHA-256 của từng ZIP theo RUN_ID."""
    return f"exp_{POOL_EXPERIMENT}_{name}.zip"


too_long = [submission_name(n) for n in RUN_EXPERIMENTS if len(submission_name(n)) > MAX_ZIP_NAME]
if too_long:
    raise ValueError(f"Tên ZIP nộp bài dài quá {MAX_ZIP_NAME} ký tự, hãy đặt tên thí nghiệm ngắn hơn: {too_long}")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
print("Scorer cần tính:", sorted(NEEDED_SCORERS), "· model:", sorted(MODELS), "· view:", VIEWS)
