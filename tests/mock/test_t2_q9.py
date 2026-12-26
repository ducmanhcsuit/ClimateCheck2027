"""Kiểm tra thí nghiệm t2_q9 trên output của hai lượt mock notebook 08 (dưới một phút):
  <đủ>:   RUN_T2_Q9=true, tệp chấm sẵn có đủ cặp;
  <thiếu>: thêm 08.T2_Q9_MOCK_DOCS nhỏ, để tệp thiếu cặp test: notebook phải bỏ t2_q9, ghi danh sách thiếu và vẫn xuất các ZIP khác;
  1. cùng thứ hạng với mt2, ZIP khác nhau chỉ ở nhãn; 2. xác suất đọc từ tệp thật sự tới được stack (nhãn OOF khớp stack tính lại);
  3. quy tắc khớp phép tính lại; 4. lượt thiếu cặp; 5. tệp thật đi kèm notebook: đủ cặp train, không chứa nhãn.
    py -3.14 tests/mock/test_t2_q9.py <root mock> <đủ> <thiếu>"""
import base64
import gzip
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1]).resolve()
REPO = Path(__file__).resolve().parents[2]
LABELS = ["Supports", "Refutes", "Not Enough Information"]


def load(run):
    out = root / run / "output/08/submissions"
    m = json.loads(sorted(out.glob("manifest-*.json"))[-1].read_text(encoding="utf-8"))
    return out, m, pd.read_parquet(out / f"oof_gold-{m['run_id']}.parquet")


def macro(y, p):
    return float(np.mean([2 * ((y == c) & (p == c)).sum() / max(1, (y == c).sum() + (p == c).sum()) for c in range(3)]))


out, m, gold = load(sys.argv[2])
new, base, rule = m["experiments"]["t2_q9"], m["experiments"]["mt2"], m["validation"]["t2_q9_rule"]
assert new["per_claim_t1_A"] == base["per_claim_t1_A"] and new["archive"] and base["archive"]
csv = {n: pd.concat([pd.read_csv(zipfile.ZipFile(out / m["experiments"][n]["archive"]["archive"]).open(f"predictions_{l}.csv")).assign(lang=l) for l in ("ar", "de")])
       for n in ("t2_q9", "mt2")}
keys = ["lang", "claim_id", "abstract_id", "rank"]
assert csv["t2_q9"][keys].equals(csv["mt2"][keys]) and (csv["t2_q9"]["label"].to_numpy() != csv["mt2"]["label"].to_numpy()).any()
print("1. Cùng thứ hạng với mt2, chỉ khác nhãn")

g, h = (gold[gold["experiment"] == n].sort_values(["lang", "claim_id", "abstract_id"]).reset_index(drop=True) for n in ("t2_q9", "mt2"))
unpack = lambda path: (d := json.loads(path.read_text(encoding="utf-8"))) | {"scores": json.loads(gzip.decompress(base64.b64decode(d.pop("scores_gz"))))}  # noqa: E731
ready = unpack(root / sys.argv[2] / "t2_q9.json")["scores"]
own = np.asarray([np.argmax(ready[l][q][str(d)]) for l, q, d in zip(g["lang"], g["claim_id"], g["abstract_id"])])
agree = {n: float((x["label"].map(LABELS.index).to_numpy() == own).mean()) for n, x in (("t2_q9", g), ("mt2", h))}
assert agree["t2_q9"] > agree["mt2"] + .15, agree  # điểm mock nghiêng về nhãn thật, nên stack phải theo nó
print(f"2. Nhãn OOF trùng đáp án trong tệp: t2_q9 {agree['t2_q9']:.2f}, mt2 {agree['mt2']:.2f}")

y = g["gold"].map(LABELS.index).to_numpy()
pred = {n: np.where(x["rank"].fillna(999).astype(int) <= 10, x["label"].map(LABELS.index), 2).astype(int) for n, x in (("t2_q9", g), ("mt2", h))}
delta = np.mean([macro(y[g["lang"] == l], pred["t2_q9"][g["lang"] == l]) - macro(y[g["lang"] == l], pred["mt2"][g["lang"] == l]) for l in ("ar", "de")])
assert abs(delta - rule["avg_delta"]) < 1e-9 and rule["accepted"] == (rule["avg_ci95"][0] > 0) and rule["base"] == "mt2"
print(f"3. Quy tắc khớp: Δ {delta:+.4f}, CI 95% {np.round(rule['avg_ci95'], 4)}, {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'}")

out2, m2, _ = load(sys.argv[3])
missing = json.loads((out2 / f"t2_q9_missing-{m2['run_id']}.json").read_text(encoding="utf-8"))
assert "t2_q9" not in m2["experiments"] and "t2_q9_rule" not in m2["validation"] and not (out2 / "exp_E4_t2_q9.zip").exists()
assert m2["validation"]["t2_q9"] == {"missing_test_pairs": len(missing), "ran": False} and len(missing) > 0
top = {tuple(r) for r in csv["mt2"][["lang", "claim_id", "abstract_id"]].itertuples(index=False)}
assert {tuple(x) for x in missing} <= top
for n in ("br_s10", "mt2", "mt2_late"):  # so nội dung CSV, không so sha256 của ZIP: ZIP ghi cả giờ tạo tệp
    x, y = ({k: v for k, v in e["experiments"][n].items() if k not in ("seconds", "archive")} for e in (m, m2))
    a, b = (zipfile.ZipFile(o / e["experiments"][n]["archive"]["archive"]) for o, e in ((out, m), (out2, m2)))
    assert x == y and all(a.read(f) == b.read(f) for f in a.namelist()), n
print(f"4. Thiếu {len(missing)} cặp test: bỏ t2_q9, các thí nghiệm khác không đổi")

real = unpack(REPO / "src/climatecheck/rerank/data/t2_q9.json")
assert set(real) == {"model", "model_sha256", "prompt", "scored", "source_key", "scores"}
for l in ("ar", "de"):
    assert real["source_key"][l] == json.loads((REPO / f"src/climatecheck/rerank/data/claims_{l}_mt2.json").read_text(encoding="utf-8"))["source_key"]
rows = [p for by in real["scores"].values() for v in by.values() for p in v.values()]
assert all(len(p) == 3 and abs(sum(p) - 1) < 1e-3 for p in rows)
print(f"5. Tệp thật: {len(rows):,} cặp, đúng câu gốc của bản dịch thứ hai\nĐẠT")
