"""V47 `dl4`: thay nhãn Task 2 trong một gói AR = DE đã có bằng logistic q27c + dl4 học trên toàn bộ claim train DE. Thứ hạng giữ nguyên từng dòng.
    python scripts/rerank_trial/t2_dl4_zip.py --source <gói .zip> --gold <thư mục có oof_gold-*.parquet> --q27c <tệp...> --dl4 <seed 27> <seed 127> --name <tên>
Chỉ ghi ZIP và manifest vào outputs/nop; không nộp."""
import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_from_de import FIELDS, LABELS, MEMBERS, read_predictions  # noqa: E402
from t2_dl4 import read  # noqa: E402

VERSION = "5.43.0"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def main():
    ap = argparse.ArgumentParser()
    for name in ("source", "gold", "name"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--q27c", nargs="+", required=True)
    ap.add_argument("--dl4", nargs=2, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/nop"))
    a = ap.parse_args()
    stored, runs = {}, [read(p) for p in a.dl4]
    for p in a.q27c:
        stored = read(p) | stored
    log = lambda v: np.log(np.clip(v / v.sum(), 1e-5, 1))  # noqa: E731
    row = lambda k: np.concatenate([log(stored[k]), log(np.mean([r[k] for r in runs], 0)[:3])])  # noqa: E731  thiếu cặp nào thì KeyError, không đoán
    path, = Path(a.gold).glob("oof_gold-*.parquet")
    gold = {("de", r["claim_id"], int(r["abstract_id"])): LABELS.index(r["gold"]) for r in pq.read_table(path).to_pylist() if r["lang"] == "de"}
    keys = sorted(gold)
    model = LogisticRegression(C=.1, max_iter=2000, class_weight="balanced").fit(np.stack([row(k) for k in keys]), [gold[k] for k in keys])

    with zipfile.ZipFile(a.source) as z:
        if sorted(z.namelist()) != sorted(MEMBERS.values()):
            raise ValueError(f"Thành phần lạ: {z.namelist()}")
        old = {lang: read_predictions(z.read(m)) for lang, m in MEMBERS.items()}
    if old["ar"] != old["de"]:
        raise ValueError("Gói nguồn phải có AR = DE.")
    old = old["de"]
    pairs = [(q, d) for q, docs in old.items() for d, _ in docs]
    if {("de", q, int(d)) for q, d in pairs} & set(gold):
        raise ValueError("Có cặp test trùng cặp train.")
    label = dict(zip(pairs, (LABELS[i] for i in model.predict(np.stack([row(("de", q, int(d))) for q, d in pairs])))))
    text = "\n".join([",".join(FIELDS), *(f"{q},{d},{r},{label[q, d]}" for q, docs in old.items() for r, (d, _) in enumerate(docs, 1))]) + "\n"
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out / f"{a.name}_v{VERSION}.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for m in MEMBERS.values():
            z.writestr(zipfile.ZipInfo(m, (2026, 12, 31, 0, 0, 0)), text.encode(), zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(dest) as z:
        for m in MEMBERS.values():
            new = read_predictions(z.read(m))
            if {q: [d for d, _ in v] for q, v in new.items()} != {q: [d for d, _ in v] for q, v in old.items()} or list(new) != list(old):
                raise ValueError("Thứ hạng bị đổi.")
    before = {(q, d): y for q, docs in old.items() for d, y in docs}
    info = {"version": VERSION, "experiment": a.name, "method": "thứ hạng của gói nguồn, AR = DE; nhãn: logistic q27c + dl4 trên claim DE", "uses_other_language_claim": True,
            "source": [Path(a.source).name, sha(a.source)], "scores": {str(p): sha(p) for p in [*a.q27c, *a.dl4]}, "train_pairs": len(keys), "zip": dest.name, "zip_sha256": sha(dest),
            "claims": len(old), "labels_changed": sum(before[p] != label[p] for p in pairs), "labels_before": Counter(before.values()), "labels_after": Counter(label.values())}
    (a.out / f"manifest_{a.name}_v{VERSION}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("zip", "zip_sha256", "claims", "train_pairs", "labels_changed", "labels_before", "labels_after")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
