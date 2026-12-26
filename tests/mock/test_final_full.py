"""Kiểm tra final_full (v5.12) trên output mock của notebook 08: <F>: --phase F · <D>: --phase D · <A>: --phase A, cùng Input.
    py -3.14 tests/mock/test_final_full.py <root mock> <F> <D> <A>"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1]).resolve()


def load(run):
    out = root / run / "output/08/submissions"
    return out, json.loads(sorted(out.glob("manifest-*.json"), key=lambda p: p.stat().st_mtime)[-1].read_text(encoding="utf-8"))


def csv(out, m, name):
    z = zipfile.ZipFile(out / m["experiments"][name]["archive"]["archive"])
    return pd.concat([pd.read_csv(z.open(f"predictions_{l}.csv")).assign(lang=l) for l in ("ar", "de")])


def t2(m, a, b):
    return {l: m["experiments"][a]["t2_oof_e2e"][l]["macro_f1"] - m["experiments"][b]["t2_oof_e2e"][l]["macro_f1"] for l in ("ar", "de")}


(fo, F), (_, D), (_, A) = map(load, sys.argv[2:5])
for label, m in (("F", F), ("A", A)):  # thí nghiệm chung trùng phiên D
    common = [n for n in m["experiments"] if n in D["experiments"]]
    for n in common:
        for k in ("per_claim_t1_A", "t2_oof_e2e", "vs_base"):
            assert m["experiments"][n][k] == D["experiments"][n][k], (label, n, k)
    print(f"{label}: {len(common)} thí nghiệm chung trùng phiên D")
assert set(F["experiments"]) - set(D["experiments"]) == {"final_full"}
assert all(F["validation"][k] == D["validation"][k] for k in ("final_rule", "mlft_full_rule"))
E, r = F["experiments"], F["validation"]["final_full_rule"]
assert E["final_full"]["per_claim_t1_A"] == E["mlft_full"]["per_claim_t1_A"] and E["final_full"]["spec"]["t2"] == "stack_llm3"
new, twin, keys = csv(fo, F, "final_full"), csv(fo, F, "mlft_full"), ["lang", "claim_id", "abstract_id", "rank"]
assert new[keys].equals(twin[keys]) and (new["label"].to_numpy() != twin["label"].to_numpy()).any()
delta = t2(F, "final_full", "final")
assert all(abs(delta[l] - r["t2_delta"][l]) < 1e-12 for l in delta) and abs(np.mean(list(delta.values())) - r["t2_avg_delta"]) < 1e-9
assert r["t2_avg_ci95"][0] <= r["t2_avg_delta"] <= r["t2_avg_ci95"][1]
assert r["accepted"] == (F["validation"]["mlft_full_rule"]["accepted"] and min(delta.values()) >= -.003)
q = A["validation"]["t2_q9_rule"]  # quy tắc cũ, sau khi tách t2_avg_delta
assert abs(np.mean(list(t2(A, "t2_q9", "mt2").values())) - q["avg_delta"]) < 1e-9 and q["accepted"] == (q["avg_ci95"][0] > 0)
print("final_full: cùng thứ hạng mlft_full, khác nhãn; các quy tắc khớp phép tính lại\nĐẠT")
