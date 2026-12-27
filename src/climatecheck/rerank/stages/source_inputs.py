"""Lượt chỉ dùng CPU: nạp thư viện, mượn hàm của các stage khác, tìm bảng feature của notebook 08 và dữ liệu dùng chung của notebook 00."""
import ast
import hashlib
import importlib.metadata as metadata
import json
import random
import re
import time
import unicodedata
import zipfile
from collections import defaultdict
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def borrow(stage, *names):
    """Nạp nguyên văn vài hàm hoặc lớp của một stage khác mà không chạy phần thân của nó (phần thân cần GPU, model và cache)."""
    path = DATA_DIR.parent / "stages" / f"{stage}.py"
    nodes = [n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ValueError(f"Stage {stage} không còn định nghĩa {sorted(set(names) - {n.name for n in nodes})}")
    exec(compile(ast.Module(nodes, []), str(path), "exec"), globals())


borrow("checks", "BudgetExceeded", "one_file")
borrow("imports", "fingerprint", "file_hash")
OUTPUT_DIR = WORK_DIR / "submissions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VERSION_ID = f"cc27-v{VERSION}-{POOL_EXPERIMENT}"
RUN_ID = f"{VERSION_ID}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
random.seed(SEED)
np.random.seed(SEED)

SHARED_MANIFEST = one_file("shared_manifest.json", "notebook 00")
SHARED = json.loads(SHARED_MANIFEST.read_text(encoding="utf-8"))
SHARED_DIR = SHARED_MANIFEST.parent
FEATURE_FILE = one_file("v5_store/features.parquet", "notebook 08 phiên D")
SOURCE_MANIFEST, = (FEATURE_FILE.parents[1] / "submissions").glob("manifest-*.json")
SOURCE = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
if SOURCE_RUN_ID and SOURCE["run_id"] != SOURCE_RUN_ID:
    raise ValueError(f"Bảng feature thuộc lượt {SOURCE['run_id']}, cần {SOURCE_RUN_ID}. Gắn đúng output notebook 08 của phiên D.")
settings, same = SOURCE["settings"], {}
MT2 = json.loads(Path(MT2_FILE or DATA_DIR / "claims_ar_mt2.json").read_text(encoding="utf-8"))
MT2_DE = json.loads(Path(MT2_DE_FILE or DATA_DIR / "claims_de_mt2.json").read_text(encoding="utf-8"))
# Mọi thứ quyết định kết quả của mlft_full phải giống lượt đã ghi bảng.
for name, now, then in (("pool", POOL_EXPERIMENT, settings["pool"]["experiment"]), ("shared_key", SHARED["shared_key"], settings["pool"]["shared_key"]),
                        ("seed", SEED, settings["seed"]), ("số fold", N_FOLDS, settings["n_folds"]), ("prior_knn", PRIOR_KNN, settings["pool"]["prior_knn"]),
                        ("lgbm", LGBM_PARAMS, settings["lgbm"]), ("số vòng", LGBM_ROUNDS, settings["lgbm_rounds"]), ("dừng sớm", LGBM_EARLY_STOP, settings["lgbm_early_stop"]),
                        ("trọng số pool", POOL_WEIGHTS, settings["pool_weights"]), ("rrf_k", RRF_K, settings["rrf_k"]),
                        ("bản dịch AR", MT2["texts_key"], settings["mt2"]["texts_key"]), ("bản dịch DE", MT2_DE["texts_key"], settings["mt2_de"]["texts_key"])):
    if json.dumps(now, sort_keys=True) != json.dumps(then, sort_keys=True):
        raise ValueError(f"{name} khác lượt đã ghi bảng feature: {now} so với {then}")
PACKAGES = {p: metadata.version(p) for p in ("numpy", "pandas", "pyarrow", "lightgbm", "scikit-learn")}
print(RUN_ID, "· bảng feature của", SOURCE["run_id"], "·", FEATURE_FILE)
print("Thư viện:", PACKAGES, "· lượt gốc:", {p: SOURCE["packages"][p] for p in PACKAGES})
