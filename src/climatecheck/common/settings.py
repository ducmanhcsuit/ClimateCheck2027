"""Cấu hình của một lần chạy. Ô CONFIG của notebook được ghi ra JSON; module đọc lại và gộp với giá trị mặc định."""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

CONTRACT = "cc27-v5"  # phiên bản hợp đồng dữ liệu giữa các notebook
START = time.time()
EXIT_BUDGET = 3  # mã thoát khi hết ngân sách thời gian: không phải lỗi, chạy lại sẽ làm tiếp

COMMON = dict(
    INPUT_ROOT="/kaggle/input",
    WORK_DIR="/kaggle/working",
    SEED=27,
    DEPTH=600,               # số ứng viên tối đa mỗi claim của mỗi retriever (bằng BRANCH_K của V4)
    TIME_BUDGET_HOURS=11.0,  # quá ngân sách: dừng sạch, giữ phần đã tính
    LOCAL_MODELS={},         # {"tên model": "đường dẫn"} nếu không tải từ Hugging Face
    MAX_DEVICES=2,
)


class BudgetExceeded(RuntimeError):
    """Hết TIME_BUDGET_HOURS. Phần đã tính nằm trong WORK_DIR, gắn làm Input ở phiên sau để làm tiếp."""


def load_settings(**defaults):
    """Gộp COMMON + defaults của module + CONFIG của notebook. Khóa lạ là lỗi, để bắt lỗi gõ sai tên."""
    values = COMMON | defaults
    path = os.environ.get("CC27_CONFIG")
    given = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    unknown = sorted(set(given) - set(values))
    if unknown:
        raise KeyError(f"CONFIG có khóa không hợp lệ: {unknown}. Các khóa dùng được: {sorted(values)}")
    cfg = SimpleNamespace(**(values | given))
    cfg.INPUT_ROOT, cfg.WORK_DIR = Path(cfg.INPUT_ROOT), Path(cfg.WORK_DIR)
    cfg.WORK_DIR.mkdir(parents=True, exist_ok=True)
    cfg.RUN_ID = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    return cfg


def check_budget(cfg, what):
    if time.time() > START + cfg.TIME_BUDGET_HOURS * 3600:
        raise BudgetExceeded(f"Hết TIME_BUDGET_HOURS={cfg.TIME_BUDGET_HOURS} trước khi {what}.")


def run_main(main):
    """Điểm vào của mọi module chạy được."""
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    try:
        main()
    except BudgetExceeded as exc:
        print(f"[ngân sách] {exc}", flush=True)
        sys.exit(EXIT_BUDGET)
    print(f"[xong] {(time.time() - START) / 60:.1f} phút", flush=True)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    temp.replace(path)


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def find_inputs(cfg, pattern):
    """Mọi tệp khớp pattern trong INPUT_ROOT và trong WORK_DIR (phần đã tính của chính phiên này)."""
    return sorted({p.resolve() for root in (cfg.INPUT_ROOT, cfg.WORK_DIR) if root.is_dir() for p in root.rglob(pattern)})
