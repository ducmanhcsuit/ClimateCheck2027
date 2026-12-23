"""Corpus (đúng thứ tự chỉ số của pipeline) và claim/nhãn train."""
import unicodedata
from pathlib import Path
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]


def clean(v):
    return "" if v is None else " ".join(unicodedata.normalize("NFKC", str(v)).split())


def load_documents():
    docs = []
    for part in sorted((ROOT / "data/raw/publications/train").glob("data-*.arrow")):
        with pa.memory_map(str(part)) as src:
            t = pa.ipc.open_stream(src).read_all().select(["title", "abstract"])
            for ti, a in zip(t["title"].to_pylist(), t["abstract"].to_pylist()):
                ti, a = clean(ti), clean(a)
                docs.append(f"{ti}. {a}" if ti else a)
    assert len(docs) == 394269
    return docs
