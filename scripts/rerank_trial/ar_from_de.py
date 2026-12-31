"""V44 (`arde`): dự đoán AR lấy nguyên thứ hạng và nhãn mà hệ thống DE cho cùng claim_id. PROGRESS.md, 2026-12-31.

Chạy:  python scripts/rerank_trial/ar_from_de.py --run outputs/dlrel3/nb28/submissions --name final_dlrel3
Đọc `exp_E4_<name>.zip` và `oof_gold-*.parquet`, `oof_top10-*.parquet` trong --run; ghi ZIP nộp và manifest vào --out. Chỉ dùng CPU.
CHỈ NỘP khi ban tổ chức cho phép bằng văn bản dùng claim của ngôn ngữ kia (V7).
"""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

VERSION = "5.38.0"
FIELDS = ["claim_id", "abstract_id", "rank", "label"]
LABELS = ("Supports", "Refutes", "Not Enough Information")
TOP_K, SEED, SAMPLES, MAX_T2_DROP = 10, 27, 10000, .003
MEMBERS = {lang: f"predictions_{lang}.csv" for lang in ("ar", "de")}


def read_predictions(blob):
    """CSV một ngôn ngữ -> {claim_id: [(abstract_id, nhãn)] theo hạng}; sai định dạng thì dừng."""
    reader = csv.DictReader(io.StringIO(blob.decode("utf-8"), newline=""))
    if reader.fieldnames != FIELDS:
        raise ValueError(f"Sai tiêu đề CSV: {reader.fieldnames}")
    out = defaultdict(list)
    for row in reader:
        docs = out[row["claim_id"]]
        if row["rank"] != str(len(docs) + 1) or row["label"] not in LABELS or row["abstract_id"] in {d for d, _ in docs}:
            raise ValueError(f"Dòng hỏng: {row}")
        docs.append((row["abstract_id"], row["label"]))
    if not out or any(len(v) != TOP_K for v in out.values()):
        raise ValueError(f"Có claim không đủ {TOP_K} bài.")
    return dict(out)


def make_zip(source, dest):
    """Ghi ZIP mới: predictions_de.csv giữ nguyên từng byte, predictions_ar.csv là bản DE. Trả về mô tả thay đổi."""
    with zipfile.ZipFile(source) as z:
        if sorted(z.namelist()) != sorted(MEMBERS.values()):
            raise ValueError(f"{source}: thành phần lạ {z.namelist()}")
        blobs = {lang: z.read(m) for lang, m in MEMBERS.items()}
    old = {lang: read_predictions(b) for lang, b in blobs.items()}
    if set(old["ar"]) != set(old["de"]):
        raise ValueError("Claim test AR và DE không trùng claim_id.")
    temp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for member in MEMBERS.values():
            z.writestr(zipfile.ZipInfo(member, (2026, 12, 31, 0, 0, 0)), blobs["de"], zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None or any(read_predictions(z.read(m)) != old["de"] for m in MEMBERS.values()):
            raise ValueError("ZIP ghi ra khác dự đoán DE.")
    temp.replace(dest)
    ids = {lang: {q: [d for d, _ in v] for q, v in p.items()} for lang, p in old.items()}
    return {"claims": len(old["de"]), "ar_claims_changed": sum(old["ar"][q] != old["de"][q] for q in old["de"]),
            "ar_new_docs_per_claim": float(np.mean([len(set(ids["de"][q]) - set(ids["ar"][q])) for q in ids["de"]]))}


def macro_f1(cm):
    hit = np.diagonal(cm, axis1=-2, axis2=-1)
    return (2 * hit / np.maximum(1, cm.sum(-1) + cm.sum(-2))).mean(-1)


def t2_tables(gold, claims):
    """Ma trận nhầm lẫn 3x3 của từng claim; bài có nhãn nằm ngoài top 10 tính là NEI, như stage task2."""
    index, cm = {q: i for i, q in enumerate(claims)}, np.zeros((len(claims), 3, 3))
    for q, rank, y, pred in gold:
        inside = rank is not None and rank <= TOP_K
        cm[index[q], LABELS.index(y), LABELS.index(pred) if inside and pred else 2] += 1
    return cm


def t1_claim(docs, relevant, judged_nei):
    """Trung bình R@2, R@5, R@10 và B-pref của một claim (cùng công thức với t1_report; được đối chiếu với manifest)."""
    recall = [len(relevant & set(docs[:k])) / min(len(relevant), k) for k in (2, 5, 10)]
    bound, seen, total = min(len(relevant), len(judged_nei)), 0, 0.
    for d in docs[:TOP_K]:
        if d in judged_nei:
            seen += 1
        elif d in relevant:
            total += 1 - min(seen, bound) / bound if bound else 1.
    return float(np.mean([*recall, total / len(relevant)]))


def measure(run, name):
    import pyarrow.parquet as pq

    tables = {}
    for stem in ("oof_gold", "oof_top10"):
        (path,) = run.glob(f"{stem}-*.parquet")
        tables[stem] = [r for r in pq.read_table(path).to_pylist() if r["experiment"] == name]
    (manifest_path,) = run.glob("manifest-*.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    saved = manifest["experiments"][name]
    known = {lang: defaultdict(dict) for lang in MEMBERS}
    rows = {lang: [] for lang in MEMBERS}
    for r in tables["oof_gold"]:
        known[r["lang"]][r["claim_id"]][r["abstract_id"]] = r["gold"]
        rows[r["lang"]].append((r["claim_id"], r["rank"], r["gold"], r["label"]))
    if {q: v for q, v in known["ar"].items()} != {q: v for q, v in known["de"].items()}:
        raise ValueError("Gold train AR và DE khác nhau: không được chép dự đoán.")
    docs = {lang: defaultdict(list) for lang in MEMBERS}
    for r in sorted(tables["oof_top10"], key=lambda r: r["rank"]):
        docs[r["lang"]][r["claim_id"]].append(r["abstract_id"])

    gold = known["de"]
    split = {q: ({d for d, y in v.items() if y != LABELS[2]}, {d for d, y in v.items() if y == LABELS[2]}) for q, v in gold.items()}
    t1_claims = sorted(q for q, (rel, _) in split.items() if rel)
    t1 = {lang: np.asarray([t1_claim(docs[lang][q], *split[q]) for q in t1_claims]) for lang in MEMBERS}
    t2_claims = sorted(gold)
    cm = {lang: t2_tables(rows[lang], t2_claims) for lang in MEMBERS}
    t2 = {lang: float(macro_f1(cm[lang].sum(0))) for lang in MEMBERS}
    for lang in MEMBERS:  # tái tạo đúng số của lượt chạy gốc rồi mới so sánh
        want = saved["t1_oof_A"][lang]["mean"], saved["t2_oof_e2e"][lang]["macro_f1"]
        if abs(t1[lang].mean() - want[0]) > 1e-6 or abs(t2[lang] - want[1]) > 1e-9:
            raise ValueError(f"Mốc {lang} không khớp manifest: {t1[lang].mean():.6f} / {t2[lang]:.6f}, cần {want}")

    rng = np.random.default_rng(SEED)
    diff = t1["de"] - t1["ar"]
    boot = rng.multinomial(len(diff), np.full(len(diff), 1 / len(diff)), size=SAMPLES) @ diff / len(diff)
    w = rng.multinomial(len(t2_claims), np.full(len(t2_claims), 1 / len(t2_claims)), size=SAMPLES).astype(float)
    f1 = {lang: macro_f1(np.einsum("bc,cij->bij", w, cm[lang])) for lang in MEMBERS}
    ci = lambda x: np.quantile(x, [.025, .975]).tolist()
    t1_delta, t2_delta = float(diff.mean()), t2["de"] - t2["ar"]
    return {"base_run": manifest["run_id"], "claims_t1": len(t1_claims), "claims_t2": len(t2_claims),
            "t1": {"ar_before": float(t1["ar"].mean()), "ar_after": float(t1["de"].mean()), "de": float(t1["de"].mean()), "ar_delta": t1_delta, "ar_ci95": ci(boot)},
            "t2_e2e": {"ar_before": t2["ar"], "ar_after": t2["de"], "de": t2["de"], "ar_delta": t2_delta, "ar_ci95": ci(f1["de"] - f1["ar"]), "avg_delta": t2_delta / 2},
            "accepted": bool(ci(boot)[0] > 0 and t2_delta / 2 >= -MAX_T2_DROP)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--name", default="final_dlrel3")
    ap.add_argument("--out", type=Path, default=Path("outputs/nop"))
    a = ap.parse_args()
    if not re.fullmatch(r"\w+", a.name):
        raise ValueError("Tên thí nghiệm không hợp lệ.")
    oof = measure(a.run, a.name)
    t1, t2 = oof["t1"], oof["t2_e2e"]
    print(f"Mốc {a.name} ({oof['base_run']}): KHỚP manifest · gold AR và DE trùng nhau")
    print(f"T1 AR {t1['ar_before']:.4f} -> {t1['ar_after']:.4f}, Δ {t1['ar_delta']:+.4f}, CI 95% [{t1['ar_ci95'][0]:+.4f}, {t1['ar_ci95'][1]:+.4f}] ({oof['claims_t1']} claim)")
    print(f"T2 e2e AR {t2['ar_before']:.4f} -> {t2['ar_after']:.4f}, Δ {t2['ar_delta']:+.4f}, CI 95% [{t2['ar_ci95'][0]:+.4f}, {t2['ar_ci95'][1]:+.4f}]; TB {t2['avg_delta']:+.4f}")
    print(f"QUY TẮC ARDE (phần đo được): {'ĐẠT' if oof['accepted'] else 'KHÔNG ĐẠT'}")
    if not oof["accepted"]:
        return
    source = a.run / f"exp_E4_{a.name}.zip"
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out / f"{a.name}_arde_v{VERSION}.zip"
    test = make_zip(source, dest)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    info = {"version": VERSION, "experiment": f"{a.name}_arde", "method": "AR chép top 10 và nhãn của DE theo claim_id", "uses_other_language_claim": True,
            "source_zip_sha256": sha(source), "zip": dest.name, "zip_sha256": sha(dest), "test": test, "oof": oof}
    path = a.out / f"manifest_{a.name}_arde_v{VERSION}.json"
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Test: {test['claims']} claim, {test['ar_claims_changed']} claim AR đổi dự đoán, trung bình {test['ar_new_docs_per_claim']:.2f} bài mới trong top 10")
    print(f"Đã ghi {dest} (sha256 {info['zip_sha256'][:8]}…) và {path.name}. Chỉ nộp khi có văn bản cho phép (V7).")


if __name__ == "__main__":
    main()
