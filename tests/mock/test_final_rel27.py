"""Kiểm tra notebook 24 trên output mock của run_extra.py (chế độ final27), so với một lượt notebook 21 cùng dữ liệu, cùng loại máy (cùng CPU hoặc cùng GPU).
    py -3.14 tests/mock/test_final_rel27.py <root mock> <lượt final27> <lượt t2>"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from climatecheck.labeling.rel_blend import read_pairs, t1  # noqa: E402

root = Path(sys.argv[1]).resolve()
new, old = (root / n / "output/submissions" for n in sys.argv[2:4])
manifest = lambda p: json.loads(next(p.glob("manifest-*.json")).read_text(encoding="utf-8"))  # noqa: E731
E, O = manifest(new), manifest(old)
LABELS = ["Supports", "Refutes", "Not Enough Information"]


def csv(folder, name):
    """Nội dung hai CSV; không so sha256 của ZIP vì ZIP ghi cả giờ tạo."""
    with zipfile.ZipFile(folder / f"exp_E4_{name}.zip") as z:
        return {m: z.read(m) for m in sorted(z.namelist())}


# 1. Các thí nghiệm của notebook 21 không đổi.
shared = [n for n in O["experiments"] if n in E["experiments"]]  # notebook 28 chỉ đọc lại một phần
assert len(shared) >= 7
for n in shared:
    assert E["experiments"][n]["per_claim_t1_A"] == O["experiments"][n]["per_claim_t1_A"] and E["experiments"][n]["t2_oof_e2e"] == O["experiments"][n]["t2_oof_e2e"], n
    if O["experiments"][n]["archive"]:
        assert csv(new, n) == csv(old, n), n

# 2. ZIP đúng thứ hạng đã chọn, nhãn hợp lệ, có dùng điểm bổ sung.
_, ranking = read_pairs(next((root / sys.argv[2] / "input").rglob("rel27_ranking.json")))
extra = {tuple(json.loads(x)["pair"]) for x in next((root / sys.argv[2] / "input").rglob("q27c_rel27.jsonl")).read_text(encoding="utf-8").splitlines()}
used = 0
with zipfile.ZipFile(new / "exp_E4_final_rel27.zip") as z:
    for lang in ("ar", "de"):
        sheet = pd.read_csv(z.open(f"predictions_{lang}.csv"))
        assert set(sheet["label"]) <= set(LABELS)
        for q, g in sheet.groupby("claim_id"):
            assert g["rank"].tolist() == list(range(1, 11)) and g["abstract_id"].tolist() == ranking[lang, q][:10]
            used += sum((lang, q, d) in extra for d in g["abstract_id"])
assert used > 0

# 3. T1, T2 và quy tắc khớp phép tính lại từ dự đoán OOF.
gold = pd.read_parquet(next(new.glob("oof_gold-*.parquet")))
f1, mean = {}, {}
for n in ("final_t2", "final_rel27"):
    g = gold[gold["experiment"] == n]
    pred = g["label"].where(g["rank"].fillna(999).astype(int) <= 10, LABELS[2])
    for lang in ("ar", "de"):
        use = g["lang"] == lang
        f1[n, lang] = f1_score(g["gold"][use], pred[use], average="macro", labels=LABELS)
        assert abs(f1[n, lang] - E["experiments"][n]["t2_oof_e2e"][lang]["macro_f1"]) < 1e-9
g = gold[gold["experiment"] == "final_rel27"]
for lang in ("ar", "de"):
    values = [t1(ranking[lang, q], set(d["abstract_id"][d["gold"] != LABELS[2]]), set(d["abstract_id"][d["gold"] == LABELS[2]]))
              for q, d in g[g["lang"] == lang].groupby("claim_id") if (d["gold"] != LABELS[2]).any()]
    assert abs(np.mean(values) - E["experiments"]["final_rel27"]["t1_oof_A"][lang]["mean"]) < 1e-9
r = E["validation"]["final_rel27_rule"]
avg = np.mean([f1["final_rel27", lang] - f1["final_t2", lang] for lang in ("ar", "de")])
assert abs(avg - r["t2_avg_delta"]) < 1e-9 and r["accepted"] == (avg >= -.003)
print(f"{len(shared)} thí nghiệm của notebook 21 không đổi; ZIP đúng thứ hạng, {used} nhãn dùng điểm bổ sung; T1, T2 và quy tắc khớp\nĐẠT")
