"""Kiểm tra notebook 21 trên output mock của run_extra.py (chế độ t2), so với phiên D của notebook 08 chạy cùng loại máy.
    py -3.14 tests/mock/test_final_t2.py <root mock> <lượt t2> <lượt phiên D>"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1]).resolve()
LABELS = ["Supports", "Refutes", "Not Enough Information"]


def load(out):
    return json.loads(next((out / "submissions").glob("manifest-*.json")).read_text(encoding="utf-8"))


out, ref = root / sys.argv[2] / "output", root / sys.argv[3] / "output/08"
m, D = load(out), load(ref)
E, new = m["experiments"], m["validation"]["t2new"]

assert new["replay_changed_labels"] == {"train_labels": 0, "test_labels": 0} and (E["final_full"]["t2_oof_e2e"] is not None)

# 1. Mọi thí nghiệm chung trùng phiên D, kể cả từng byte dự đoán trong ZIP.
common = set(E) & set(D["experiments"])
assert set(E) - common == {"final_full", "final_t2", "final_q27"} and {"final", "mlft_full"} <= common


def csv(folder, record):
    z = zipfile.ZipFile(folder / "submissions" / record["archive"]["archive"])
    return pd.concat([pd.read_csv(z.open(f"predictions_{lang}.csv")).assign(lang=lang) for lang in ("ar", "de")], ignore_index=True)


for n in common:
    old = D["experiments"][n]
    assert E[n]["per_claim_t1_A"] == old["per_claim_t1_A"] and E[n]["t2_oof_e2e"] == old["t2_oof_e2e"], n
    if E[n]["archive"] and old["archive"]:
        assert csv(out, E[n]).equals(csv(ref, old)), n

# 2. Cùng thứ hạng và T1 với final_full, chỉ khác nhãn.
sheets, keys = {n: csv(out, E[n]) for n in ("final_full", "final_t2", "final_q27")}, ["lang", "claim_id", "abstract_id", "rank"]
for n in ("final_t2", "final_q27"):
    assert sheets[n][keys].equals(sheets["final_full"][keys]) and E[n]["per_claim_t1_A"] == E["final_full"]["per_claim_t1_A"]
    changed = int((sheets[n]["label"] != sheets["final_full"]["label"]).sum())
    assert changed == new[n]["test_labels_changed"] > 0 and new["missing_test_pairs"][n] == 0
assert not sheets["final_t2"]["label"].equals(sheets["final_q27"]["label"])

# 3. T2 e2e và quy tắc khớp phép tính lại từ dự đoán OOF bằng scikit-learn.
gold = pd.read_parquet(next((out / "submissions").glob("oof_gold-*.parquet")))
f1 = {}
for n in ("final_full", "final_t2", "final_q27"):
    g = gold[gold["experiment"] == n]
    pred = g["label"].where(g["rank"].fillna(999).astype(int) <= 10, LABELS[2])
    for lang in ("ar", "de"):
        use = g["lang"] == lang
        f1[n, lang] = f1_score(g["gold"][use], pred[use], average="macro", labels=LABELS)
        assert abs(f1[n, lang] - E[n]["t2_oof_e2e"][lang]["macro_f1"]) < 1e-9
for n in ("final_t2", "final_q27"):
    delta = {lang: f1[n, lang] - f1["final_full", lang] for lang in ("ar", "de")}
    assert all(abs(delta[x] - new[n]["t2_delta"][x]) < 1e-9 for x in delta) and abs(np.mean(list(delta.values())) - new[n]["avg_delta"]) < 1e-9
r = new["final_t2"]
assert r["accepted"] == (r["avg_ci95"][0] > 0 and min(r["t2_delta"].values()) >= -.003) and "accepted" not in new["final_q27"]
print(f"{len(common)} thí nghiệm chung trùng phiên D; cùng thứ hạng final_full; quy tắc khớp: Δ TB {r['avg_delta']:+.4f} {np.round(r['avg_ci95'], 4)}, accepted={r['accepted']}\nĐẠT")
