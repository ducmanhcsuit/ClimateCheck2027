"""Kiểm tra V44 (`arde`): DE giữ nguyên từng byte, AR bằng DE, và từ chối đầu vào hỏng.
    py -3.14 tests/mock/test_arde.py"""
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/rerank_trial"))
import ar_from_de as m  # noqa: E402


def blob(start, claims=("q1", "q2"), n=10, label="Supports"):
    lines = [f"{q},{start + r},{r},{label}" for q in claims for r in range(1, n + 1)]
    return ("claim_id,abstract_id,rank,label\n" + "\n".join(lines) + "\n").encode()


def write(path, ar, de):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("predictions_ar.csv", ar)
        z.writestr("predictions_de.csv", de)


def rejects(f, *args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError(f"{f.__name__} phải từ chối")


with tempfile.TemporaryDirectory() as tmp:
    src, dst = Path(tmp) / "a.zip", Path(tmp) / "b.zip"
    de = blob(105, label="Refutes")
    write(src, blob(100), de)
    info = m.make_zip(src, dst)
    assert info == {"claims": 2, "ar_claims_changed": 2, "ar_new_docs_per_claim": 5.0}
    with zipfile.ZipFile(dst) as z:
        assert z.namelist() == list(m.MEMBERS.values()) and all(z.read(x) == de for x in z.namelist())
    first = dst.read_bytes()
    m.make_zip(src, dst)
    assert dst.read_bytes() == first, "chạy lại phải ra đúng tệp cũ"
    write(src, blob(100, ("q1", "q3")), de)
    rejects(m.make_zip, src, dst)
    assert dst.read_bytes() == first
rejects(m.read_predictions, blob(1, n=9))
rejects(m.read_predictions, blob(1, label="Yes"))
rejects(m.read_predictions, blob(1).replace(b"rank", b"hang"))
assert m.t1_claim([1, 2, 3], {1, 2}, {3}) == 1.0
assert np.isclose(m.t1_claim([9, 1, 2], {1, 2}, {9}), (.5 + 1 + 1 + 0) / 4)
cm = m.t2_tables([("q", 1, "Supports", "Supports"), ("q", 11, "Refutes", "Refutes"), ("q", None, "Refutes", None)], ["q"])
assert cm[0, 0, 0] == 1 and cm[0, 1, 2] == 2 and cm.sum() == 3
print("ĐẠT: test_arde")
