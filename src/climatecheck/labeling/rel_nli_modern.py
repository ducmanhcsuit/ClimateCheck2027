"""Notebook 29 · mbrel: công thức của notebook 25 với ModernBERT-large thay DeBERTa-v3-large. Đăng ký trước: PROGRESS.md, 2026-12-30 (V41)."""
import json

import torch

from ..common.settings import file_hash, load_settings, run_main, write_json
from . import rel_nli_large as rel
from . import t2_nli_large as base

VERSION, score_folds = "v5.32.0", rel.worker


def build(source, options, device):
    """Như base.build, nhưng tắt reference_compile: độ dài batch đổi liên tục nên torch.compile chỉ làm chậm."""
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    config = AutoConfig.from_pretrained(source, **options)
    config.reference_compile = False
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForSequenceClassification.from_pretrained(source, config=config, dtype=torch.float32, **options).to(device)
    official = {base.NAMES[name.lower()]: int(i) for i, name in model.config.id2label.items()}
    return tokenizer, model, [official[label] for label in base.LABELS]


def worker(*args):  # chạy trong process con, nơi base chưa được sửa
    base.build = build
    score_folds(*args)


def main():
    base.MODEL = ("tasksource/ModernBERT-large-nli", "ca476cb923a8637073d4ceb0f19f7fc236e260d4")
    rel.worker = worker
    rel.main()
    folder = load_settings(LIMIT=0, FOLDS=[]).WORK_DIR / "labeling"  # đổi tên để không lẫn với điểm của notebook 25
    manifest = json.loads((folder / "manifest_dlrel.json").read_text(encoding="utf-8"))
    (folder / "dlrel.jsonl").replace(folder / "mbrel.jsonl")
    write_json(folder / "manifest_mbrel.json", manifest | {"version": VERSION, "sha256": {"mbrel.jsonl": file_hash(folder / "mbrel.jsonl")}})
    (folder / "manifest_dlrel.json").unlink()


if __name__ == "__main__":
    run_main(main)
