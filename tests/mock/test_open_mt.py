"""Kiểm tra notebook 20 trên output mock của run_extra.py.
    py -3.14 tests/mock/test_open_mt.py <root mock> <lượt open> <lượt làm mốc>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1]).resolve()
out = root / sys.argv[2] / "output"
manifest = lambda p: json.loads(next((p / "submissions").glob("manifest-*.json")).read_text(encoding="utf-8"))  # noqa: E731
ref = root / sys.argv[3] / "output"  # mốc phải chạy cùng loại máy (CPU hoặc GPU) với lượt cần kiểm
m, old = manifest(out), manifest(ref / "08" if (ref / "08").is_dir() else ref)["experiments"]
E = m["experiments"]

# 1. Thí nghiệm chung trùng notebook 08; mỗi cấu hình thêm đúng 4 cột của bản dịch mình.
common = set(E) & set(old)
assert {"br_s10", "mt2", "mt2_de", "mlft"} <= common
for n in common:
    assert E[n]["per_claim_t1_A"] == old[n]["per_claim_t1_A"] and E[n]["t2_oof_e2e"] == old[n]["t2_oof_e2e"], n
features = lambda n: set(E[n]["info"]["features"])  # noqa: E731
for ranker, base in (("ltr", "ltr_br_s10"), ("logreg", "logreg_v4_br")):
    for tag, column in (("open", "minilm_open"), ("only", "minilm_mt2de")):
        assert features(f"{ranker}_ml_{tag}") - features(base) == {f"{column}{p}" for p in ("", "__z", "__rk", "__gap")} and features(base) < features(f"{ranker}_ml_{tag}")
F = pd.read_parquet(out / "v5_store/features.parquet")
assert F[["minilm_en", "minilm_open", "minilm_mt2de"]].notna().all().all()
assert not np.allclose(F["minilm_open"], F["minilm_en"]) and not np.allclose(F["minilm_open"], F["minilm_mt2de"])

# 2. Quy tắc khớp phép tính lại.
rule = m["validation"]["open_mt_rule"]
pairs = {"main": rule["main"], **rule["describe"]}
for label, r in pairs.items():
    if any(n.startswith("alone") for n in r["new"] + r["old"]):
        continue
    (a,), (b,) = r["new"], r["old"]
    a, b = E[a]["per_claim_t1_A"], E[b]["per_claim_t1_A"]
    for lang in ("ar", "de"):
        assert abs(np.mean([a[k] - b[k] for k in a if k.startswith(lang)]) - r["delta"][lang]) < 2e-5, (label, lang)
assert rule["main"]["level"] == 97.5 and (rule["main"]["new"], rule["main"]["old"]) == (["ml_open"], ["br_s10"])
low, high = rule["main"]["ci"]["avg"]
assert ("CŨNG" in rule["reading"]) == (low > 0) and ("CHƯA" in rule["reading"]) == (low <= 0 <= high)
assert not [p.name for p in out.rglob("exp_*.zip") if "ml_o" in p.name]
print(f"{len(common)} thí nghiệm chung trùng notebook 08; đúng 4 cột; quy tắc khớp ({rule['reading']}); {m['validation']['open_mt']['t1_alone']}\nĐẠT")
