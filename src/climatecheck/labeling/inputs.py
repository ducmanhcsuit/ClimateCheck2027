"""Dữ liệu chung của notebook 17 và 18: đúng các cặp (claim, abstract) đã chấm cho cấu hình chính, bản dịch Claude, abstract và nhãn train."""
import base64
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common.settings import find_inputs
from ..common.shared import LABELS, LANGUAGES, load_shared

RERANK = Path(__file__).resolve().parents[1] / "rerank"


@dataclass
class Pairs:
    train: list      # (lang, claim_id, abstract_id) có nhãn
    test: list       # cặp test, không có nhãn
    stored: dict     # cặp -> xác suất S/R/NEI của q9c
    claims: dict     # (lang, claim_id) -> claim gốc
    english: dict    # (lang, claim_id) -> bản dịch Claude
    docs: dict       # abstract_id -> "tiêu đề. abstract"
    label: dict      # cặp train -> 0/1/2
    fold: dict       # claim_id -> fold
    shared_key: str


def load_pairs(cfg):
    shared = load_shared(cfg)
    packed = json.loads((RERANK / "data/t2_q9.json").read_text(encoding="utf-8"))
    scores = json.loads(gzip.decompress(base64.b64decode(packed["scores_gz"])))
    stored = {(lang, q, int(d)): p for lang, rows in scores.items() for q, docs in rows.items() for d, p in docs.items()}
    english = {(lang, q): text for lang in LANGUAGES
               for q, text in json.loads((RERANK / f"data/claims_{lang}_mt2.json").read_text(encoding="utf-8"))["texts"]}
    label = {(*k, int(shared.doc_ids[i])): LABELS.index(v) for k, rows in shared.judgments.items() for i, v in rows.items()}
    train, test = sorted(label), sorted(p for p in stored if shared.split[p[:2]] == "test")
    if set(train) | set(test) != set(stored) or any(not english.get(p[:2]) for p in stored):
        raise ValueError("Danh sách cặp trong t2_q9.json không khớp nhãn train hoặc thiếu bản dịch: kiểm tra Input notebook 00.")
    docs = {p[2]: shared.documents[shared.row_of[p[2]]] for p in stored}
    print(f"{len(train):,} cặp train có nhãn, {len(test):,} cặp test, {len(docs):,} abstract", flush=True)
    return Pairs(train, test, stored, shared.claims, english, docs, label, shared.fold, shared.key)


def limited(items, n):
    """LIMIT > 0 chỉ để thử mã: lấy đều n cặp trong danh sách."""
    return items if not n or n >= len(items) else [items[i] for i in np.linspace(0, len(items) - 1, n).astype(int)]


def macro(y, p):
    cm = np.bincount(np.asarray(y) * 3 + np.asarray(p), minlength=9).reshape(3, 3)
    return float(np.mean(2 * np.diag(cm) / np.maximum(1, cm.sum(0) + cm.sum(1))))


def report(name, pairs, scores):
    """Macro-F1 ba lớp khi đứng riêng trên các cặp train đã có điểm. Chỉ mô tả; quyết định dựa vào stack tại máy."""
    out = {}
    for lang in LANGUAGES:
        rows = [p for p in pairs.train if p[0] == lang and p in scores]
        if rows:
            out[lang] = round(macro([pairs.label[p] for p in rows], [int(np.argmax(scores[p])) for p in rows]), 4)
    print(f"MÔ TẢ {name}: macro-F1 khi đứng riêng trên cặp train {out}", flush=True)
    return out


def read_rows(cfg, filename):
    """Các dòng JSONL đã tính ở phiên trước (gắn output cũ làm Input) hoặc trong chính phiên này."""
    rows = {}
    for path in find_inputs(cfg, filename):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rows[tuple(row["pair"])] = row
    return rows


def summary(work):
    for log in sorted((Path(work) / "logs").glob("labeling-*.log")):
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.startswith(("HỢP LỆ", "MÔ TẢ", "XONG")):
                print(line)
