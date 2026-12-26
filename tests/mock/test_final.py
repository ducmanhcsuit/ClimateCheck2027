"""Kiểm tra lượt gộp cuối và mlft_full (v5.10) trên output của hai lượt mock notebook 08 (dưới một phút):
  <D>: --phase D (thứ hạng mlft) · <E>: --phase E (mlft + combo)
  1. final cùng thứ hạng với cấu hình nguồn, chỉ khác nhãn; 2. quy tắc final và mlft_full khớp phép tính lại;
  3. thí nghiệm chung của D và E trùng nhau; 4. thứ hạng E dùng qwenft và lượt hai nên khác mlft.
    py -3.14 tests/mock/test_final.py <root mock> <D> <E>"""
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


KEYS = ["lang", "claim_id", "abstract_id", "rank"]
tb = lambda e: np.mean([e["t1_oof_A"][l]["mean"] for l in ("ar", "de")])  # noqa: E731


def paired(a, b):
    """Δ T1 trung bình hai ngôn ngữ trên các claim có nhãn ở cả AR và DE (mock có số claim AR và DE khác nhau)."""
    a, b = a["per_claim_t1_A"], b["per_claim_t1_A"]
    return np.mean([np.mean([a[f"{l}:{q}"] - b[f"{l}:{q}"] for l in ("ar", "de")])
                    for q in {k[3:] for k in a if k[:2] == "ar"} & {k[3:] for k in a if k[:2] == "de"}])


runs = {"mlft": load(sys.argv[2]), "mlft_combo": load(sys.argv[3])}
for source, (out, m) in runs.items():
    E, V = m["experiments"], m["validation"]
    assert E["final"]["per_claim_t1_A"] == E[source]["per_claim_t1_A"] and E["final"]["spec"]["t2"] == "stack_llm3"
    f, g = csv(out, m, "final"), csv(out, m, "mlft")
    assert f[KEYS].equals(g[KEYS]) == (source == "mlft")
    if source == "mlft":
        assert (f["label"].to_numpy() != g["label"].to_numpy()).any()
    else:
        h = csv(out, m, "final_mlft")
        assert h[KEYS].equals(g[KEYS]) and E["final"]["per_claim_t1_A"] != E["mlft"]["per_claim_t1_A"]
    r, names = V["final_rule"], [n for n in ("final_mlft", "final") if n in E]
    chosen = "mt2"
    for n in names:
        d = E[n]["vs_base"]
        assert d["base"] == "mt2" and abs(d["avg"]["delta"] - paired(E[n], E["mt2"])) < 2e-5  # điểm từng claim trong manifest làm tròn 5 chữ số
        if d["avg"]["ci90"][0] > 0 and min(d[l]["delta"] for l in ("ar", "de")) >= -.003 and tb(E[n]) >= tb(E["mlft"]):
            chosen = n
    assert r["chosen"] == chosen and r["accepted"] == (chosen != "mt2") and r["ranking"] == source
    q, d = V["mlft_full_rule"], E["mlft_full"]["vs_base"]
    assert q["base"] == d["base"] == "mlft" and q["accepted"] == (q["ar_ci95"][0] > 0 and d["de"]["delta"] >= -.003) and q["ar_delta"] == d["ar"]["delta"]
    print(f"{source}: final cùng thứ hạng với {source}; quy tắc final → {chosen}, mlft_full {'đạt' if q['accepted'] else 'không đạt'}, khớp phép tính lại")
(_, a), (_, b) = runs.values()
common = [n for n in a["experiments"] if n in b["experiments"] and n != "final"]
for n in common:
    assert a["experiments"][n]["per_claim_t1_A"] == b["experiments"][n]["per_claim_t1_A"] and a["experiments"][n]["t2_oof_e2e"] == b["experiments"][n]["t2_oof_e2e"], n
print(f"{len(common)} thí nghiệm chung trùng nhau\nĐẠT")
