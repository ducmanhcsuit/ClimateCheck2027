"""Đọc dữ liệu dùng chung do notebook 00 xuất. Mọi nhánh dùng đúng cùng corpus, claim, bản dịch và fold."""
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .settings import CONTRACT, find_inputs

LABELS = ("Supports", "Refutes", "Not Enough Information")
LANGUAGES = ("ar", "de")


@dataclass
class Shared:
    root: Path
    manifest: dict
    doc_ids: np.ndarray            # abstract_id theo thứ tự dòng của corpus
    claims: dict                   # (lang, claim_id) -> claim gốc
    english: dict                  # (lang, claim_id) -> bản dịch tiếng Anh thống nhất
    split: dict                    # (lang, claim_id) -> "train" | "test"
    fold: dict                     # claim_id -> fold (chỉ claim train)
    judgments: dict                # (lang, claim_id) -> {dòng corpus: nhãn}
    documents: list = field(default_factory=list)  # "tiêu đề. abstract"
    titles: list = field(default_factory=list)

    def __post_init__(self):
        self.key = self.manifest["shared_key"]
        self.keys = sorted(self.claims)
        self.train = [k for k in self.keys if self.split[k] == "train"]
        self.test = [k for k in self.keys if self.split[k] == "test"]
        self.row_of = {int(d): i for i, d in enumerate(self.doc_ids)}

    def gold(self, key):
        """Abstract liên quan theo Task 1: Supports hoặc Refutes."""
        return {i for i, label in self.judgments.get(key, {}).items() if label in LABELS[:2]}

    def entities(self):
        """Từ khóa, khái niệm và chủ đề OpenAlex của từng abstract (danh sách rỗng nếu corpus không có)."""
        return [v or [] for v in pq.read_table(self.root / "corpus.parquet", columns=["entities"])["entities"].to_pylist()]


def load_shared(cfg, text=True):
    found = find_inputs(cfg, "shared_manifest.json")
    keys = {json.loads(p.read_text(encoding="utf-8"))["shared_key"] for p in found}
    if len(keys) != 1:
        raise FileNotFoundError("Cần gắn output của notebook 00 (thư mục shared/ có shared_manifest.json) làm Input, "
                                f"và chỉ một phiên bản. Tìm thấy: {[str(p) for p in found]}")
    root = found[0].parent
    manifest = json.loads(found[0].read_text(encoding="utf-8"))
    if manifest["contract"] != CONTRACT:
        raise ValueError(f"Dữ liệu dùng chung có hợp đồng {manifest['contract']}, mã này cần {CONTRACT}: chạy lại notebook 00.")
    corpus = pq.read_table(root / "corpus.parquet", columns=["abstract_id"] + (["title", "document"] if text else []))
    doc_ids = corpus["abstract_id"].to_numpy()
    row_of = {int(d): i for i, d in enumerate(doc_ids)}
    claims, english, split, fold = {}, {}, {}, {}
    for r in pq.read_table(root / "claims.parquet").to_pylist():
        key = (r["lang"], r["claim_id"])
        claims[key], english[key], split[key] = r["claim"], r["claim_en"], r["split"]
        if r["split"] == "train":
            fold[r["claim_id"]] = r["fold"]
    judgments = defaultdict(dict)
    for r in pq.read_table(root / "judgments.parquet").to_pylist():
        judgments[r["lang"], r["claim_id"]][row_of[r["abstract_id"]]] = r["label"]
    shared = Shared(root, manifest, doc_ids, claims, english, split, fold, dict(judgments),
                    corpus["document"].to_pylist() if text else [], corpus["title"].to_pylist() if text else [])
    print(f"Dữ liệu dùng chung {shared.key[:12]}: {len(doc_ids):,} abstract · {len(shared.train)} claim train · "
          f"{len(shared.test)} claim test (gộp hai ngôn ngữ)", flush=True)
    return shared
