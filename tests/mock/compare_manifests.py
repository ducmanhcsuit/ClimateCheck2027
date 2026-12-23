"""So manifest và CSV nộp bài của hai lượt mock notebook 08: mọi thí nghiệm có ở cả hai lượt phải cho kết quả trùng.
Hai lượt phải chạy cùng phiên bản thư viện và cùng số luồng: logreg và numpy khác phiên bản có thể lệch nhẹ.

    py -3.14 tests/mock/compare_manifests.py <output/08 lượt cũ> <output/08 lượt mới>"""
import json
import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
old, new = (Path(p) / "submissions" for p in sys.argv[1:3])
a, b = (json.loads(next(p.glob("manifest-*.json")).read_text(encoding="utf-8")) for p in (old, new))
bad = 0
for name, e in a["experiments"].items():
    if name not in b["experiments"]:
        print("chỉ có ở lượt cũ:", name)
        continue
    f = b["experiments"][name]
    for key in ("per_claim_t1_A", "t2_oof_e2e", "vs_base", "vs_reference"):
        if e[key] != f[key]:
            bad += 1
            print("KHÁC", name, key)
    if e["archive"] and f["archive"]:
        x, y = (zipfile.ZipFile(p / e["archive"]["archive"]) for p in (old, new))
        if any(x.read(n) != y.read(n) for n in x.namelist()):
            bad += 1
            print("KHÁC CSV", name)
for key in ("mt2_rule", "mt2_late_rule"):
    if a["validation"][key] != b["validation"][key]:
        bad += 1
        print("KHÁC", key)
print(f"{len(a['experiments'])} thí nghiệm, {bad} chỗ khác; thí nghiệm mới: {[n for n in b['experiments'] if n not in a['experiments']]}")
sys.exit(bool(bad))
