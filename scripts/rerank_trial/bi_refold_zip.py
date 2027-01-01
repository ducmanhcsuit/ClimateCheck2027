"""V49: gói nộp thử cho riêng DE. AR giữ nguyên từng byte của gói đang nộp; DE lấy trung bình điểm test của ranker `bi_rows` (dòng DE) qua ba cách chia fold.
    python scripts/rerank_trial/bi_refold_zip.py
Nhãn: logistic q27c + dl4 như V47; bài chỉ có điểm q27c ở claim AR thì dùng điểm đó. Chỉ ghi ZIP và manifest vào outputs/nop; không nộp."""
import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_from_de import FIELDS, LABELS, MEMBERS, TOP_K, read_predictions  # noqa: E402
from bi_refold import HOME, PARTITIONS, ROOT  # noqa: E402
from t2_dl4 import read  # noqa: E402

VERSION, NAME, SOURCE = "5.44.0", "final_dlrel_bide", ROOT / "outputs/nop/final_dlrel_dl4t2_v5.43.0.zip"
SOURCE_SHA = "2824970d97071bc0b452dae5d781e37a2f0d1e11287574ec8526ffd09b8bc2f6"
Q27C = ("outputs/llm_gate/t2/q27c.jsonl", "outputs/rel27/nb23a/labeling/q27c_rel27.jsonl", "outputs/rel27/nb23b/labeling/q27c_rel27.jsonl")
DL4 = ("outputs/dl4/s27/labeling/dl4.jsonl", "outputs/dl4/gop/s127/work/labeling/dl4.jsonl")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def main():
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError("Gói nguồn khác gói đã nộp (1214605).")
    score, parts = defaultdict(lambda: defaultdict(float)), [HOME / f"s{p}.json" for p in PARTITIONS]
    for p in parts:
        for q, docs in json.loads(p.read_text(encoding="utf-8"))["test"]["bi_rows"].items():
            for d, x in docs:
                score[q][d] += x / len(parts)
    stored, runs = {}, [read(ROOT / p) for p in DL4]
    for p in Q27C:
        stored = read(ROOT / p) | stored
    log = lambda v: np.log(np.clip(v / v.sum(), 1e-5, 1))  # noqa: E731
    q27c = lambda q, d: stored[k] if (k := ("de", q, d)) in stored else stored["ar", q, d]  # noqa: E731
    row = lambda q, d: np.concatenate([log(q27c(q, d)), log(np.mean([r["de", q, d] for r in runs], 0)[:3])])  # noqa: E731
    path, = (ROOT / "outputs/dlrel3/nb28/submissions").glob("oof_gold-*.parquet")
    gold = {(r["claim_id"], int(r["abstract_id"])): LABELS.index(r["gold"]) for r in pq.read_table(path).to_pylist() if r["lang"] == "de"}
    keys = sorted(gold)
    model = LogisticRegression(C=.1, max_iter=2000, class_weight="balanced").fit(np.stack([row(*k) for k in keys]), [gold[k] for k in keys])

    with zipfile.ZipFile(SOURCE) as z:
        ar = z.read(MEMBERS["ar"])
        old = read_predictions(z.read(MEMBERS["de"]))
    if set(score) != set(old) or {q for q, _ in gold} & set(old):
        raise ValueError("Claim test không khớp gói nguồn, hoặc trùng claim train.")
    top = {q: sorted(score[q], key=lambda d: (-score[q][d], d))[:TOP_K] for q in old}
    label = {(q, d): LABELS[int(model.predict(row(q, d)[None])[0])] for q, docs in top.items() for d in docs}
    text = "\n".join([",".join(FIELDS), *(f"{q},{d},{r},{label[q, d]}" for q, docs in top.items() for r, d in enumerate(docs, 1))]) + "\n"
    dest = ROOT / f"outputs/nop/{NAME}_v{VERSION}.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for lang, m in MEMBERS.items():
            z.writestr(zipfile.ZipInfo(m, (2027, 1, 1, 0, 0, 0)), ar if lang == "ar" else text.encode(), zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(dest) as z:
        new = read_predictions(z.read(MEMBERS["de"]))
        if z.testzip() is not None or z.read(MEMBERS["ar"]) != ar or {q: [int(d) for d, _ in v] for q, v in new.items()} != top:
            raise ValueError("ZIP ghi ra sai.")
    before = {(q, int(d)): y for q, docs in old.items() for d, y in docs}
    info = {"version": VERSION, "experiment": NAME, "method": "AR: gói nguồn; DE: bi_rows (dòng DE), trung bình ba cách chia fold; nhãn: logistic q27c + dl4", "uses_other_language_claim": True,
            "source": [SOURCE.name, SOURCE_SHA], "scores": {p: sha(ROOT / p) for p in (*Q27C, *DL4)}, "rankings": {p.name: sha(p) for p in parts}, "train_pairs": len(keys),
            "zip": dest.name, "zip_sha256": sha(dest), "claims": len(new), "new_docs_per_claim": round(float(np.mean([len(set(top[q]) - {int(d) for d, _ in old[q]}) for q in old])), 3),
            "q27c_from_ar": sum(("de", *p) not in stored for p in label), "labels_changed_on_shared": sum(before[p] != label[p] for p in label if p in before), "labels": Counter(label.values())}
    (dest.parent / f"manifest_{NAME}_v{VERSION}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k not in ("scores", "rankings")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
