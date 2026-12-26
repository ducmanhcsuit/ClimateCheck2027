from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from tempfile import TemporaryDirectory
from itertools import chain
import csv
import gc
import hashlib
import importlib.metadata as metadata
import json
import random
import re
import shutil
import sqlite3
import threading
import unicodedata
import zipfile

import faiss
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm
from transformers import (AutoModel, AutoModelForSequenceClassification,
                          AutoModelForSeq2SeqLM, AutoModelForCausalLM, AutoTokenizer)

DEVICES = [f"cuda:{i}" for i in range(min(MAX_DEVICES, torch.cuda.device_count()))] or ["cpu"]
if "cpu" in DEVICES:
    print("Đang dùng CPU: chỉ hợp lý khi mọi scorer đã có trong cache (phiên chỉ chạy tầng CPU).")
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SKIP_IMPORT = {CACHE_DIR.name, OUTPUT_DIR.name, "v3_logs", "v3_store", "v4_logs", "v4_store", "v5_store"}
for cache_source in map(Path, CACHE_IMPORT):
    if not cache_source.is_dir():
        raise FileNotFoundError(f"Không thấy thư mục cache: {cache_source}")
    copied = 0
    for cached in cache_source.rglob("*"):
        relative = cached.relative_to(cache_source)
        # Bỏ qua cache lồng do lần import sai trước đó và output (ZIP, manifest, log) của run cũ đã lẫn vào cache.
        if relative.parts[0] in SKIP_IMPORT:
            continue
        target = CACHE_DIR / relative
        if cached.is_file() and ".tmp" not in cached.name and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached, target)
            copied += 1
    print("Đã nạp cache", cache_source, copied, "tệp")
print(RUN_ID, [torch.cuda.get_device_name(d) if d != "cpu" else d for d in DEVICES])


# v5.7: thử lượng tử hóa 4-bit và đĩa trống ngay ở đầu phiên, vì model này chỉ được nạp ở stage task2, sau hơn một giờ chạy.
if "llm_t2s" in MODELS and T2S_QUANT:
    if DEVICES == ["cpu"]:
        raise RuntimeError("T2S_QUANT cần GPU.")
    import bitsandbytes as bnb
    for device in DEVICES:
        probe = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=torch.float16, quant_type=T2S_QUANT).to(device)
        if not torch.isfinite(probe(torch.ones(1, 64, dtype=torch.float16, device=device))).all():
            raise RuntimeError(f"bitsandbytes cho kết quả không hữu hạn trên {device}")
    if "llm_t2s" not in LOCAL_MODELS:
        from huggingface_hub import constants, try_to_load_from_cache
        folder = Path(constants.HF_HUB_CACHE)
        folder.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(folder).free / 1e9
        cached = isinstance(try_to_load_from_cache(MODELS["llm_t2s"][0], "model.safetensors.index.json", revision=MODELS["llm_t2s"][1]), str)
        if free < T2S_MIN_DISK_GB and not cached:
            raise RuntimeError(f"Chỉ còn {free:.0f} GB trống ở {folder}, cần {T2S_MIN_DISK_GB} GB để tải {MODELS['llm_t2s'][0]}. "
                               "Gắn model đó từ Kaggle Models và điền LOCAL_MODELS={'llm_t2s': '<đường dẫn>'}.")
        print(f"Đĩa trống cho {MODELS['llm_t2s'][0]}: {free:.0f} GB")
    print("bitsandbytes", metadata.version("bitsandbytes"), "OK trên", DEVICES)
    del probe


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def check_budget(what):
    if time.time() > RUN_START + TIME_BUDGET_HOURS * 3600:
        raise BudgetExceeded(f"Hết TIME_BUDGET_HOURS={TIME_BUDGET_HOURS} trước khi {what}.")


# Resolve revision "main" sang SHA một lần, trước khi nạp model hay tính chữ ký cache.
from huggingface_hub import HfApi
for role, (repo, rev) in list(MODELS.items()):
    if role not in LOCAL_MODELS and rev == "main":
        sha = HfApi().model_info(repo, revision=rev).sha
        if not sha:
            raise RuntimeError(f"Không resolve được revision: {repo}")
        MODELS[role] = (repo, sha)
        print("Resolved checkpoint", role, MODELS[role])

# Smoke test tokenizer NLLB trước khi đọc 394k abstract.
for role in [r for r in MODELS if r.startswith("mt_")]:
    name, revision = MODELS[role]
    local = LOCAL_MODELS.get(role)
    probe = AutoTokenizer.from_pretrained(local or name, **({"local_files_only": True} if local else {"revision": revision}))
    for lang in LANGUAGES:
        probe.src_lang = MT_LANG[lang]
        if probe.convert_tokens_to_ids(probe.src_lang) == probe.unk_token_id:
            raise ValueError(f"{role} thiếu mã nguồn {probe.src_lang}")
    if probe.convert_tokens_to_ids("eng_Latn") == probe.unk_token_id:
        raise ValueError(f"{role} thiếu mã đích eng_Latn")
    print("NLLB tokenizer OK:", role)
    del probe
