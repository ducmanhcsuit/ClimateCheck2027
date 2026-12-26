"""Kiểm tra notebook 12 trên output mock của run_extra.py.
    py -3.14 tests/mock/test_ml_only.py <root mock> <lượt ml> <lượt 08 làm mốc>"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1]).resolve()
out = root / sys.argv[2] / "output"
manifest = lambda p: json.loads(next((p / "submissions").glob("manifest-*.json")).read_text(encoding="utf-8"))  # noqa: E731
m, old = manifest(out), manifest(root / sys.argv[3] / "output/08")["experiments"]
E = m["experiments"]

# 1. Thí nghiệm chung trùng notebook 08.
common = set(E) & set(old)
assert {"br_s10", "mt2", "mt2_de", "mlft"} <= common
for n in common:
    assert E[n]["per_claim_t1_A"] == old[n]["per_claim_t1_A"] and E[n]["t2_oof_e2e"] == old[n]["t2_oof_e2e"], n

# 2. ml_only thêm đúng 4 cột, ml_rest bỏ đúng 4 cột đó; cả hai loại ranker.
four = {f"minilm_mt2de{p}" for p in ("", "__z", "__rk", "__gap")}
features = lambda n: set(E[n]["info"]["features"])  # noqa: E731
for ranker, base in (("ltr", "ltr_br_s10"), ("logreg", "logreg_v4_br")):
    full = features(f"{ranker}_mt2_de")
    assert features(f"{ranker}_ml_only") - features(base) == four and features(base) < features(f"{ranker}_ml_only")
    assert full - features(f"{ranker}_ml_rest") == four and features(f"{ranker}_ml_rest") < full
assert len(E["ltr_ml_only"]["info"]["seeds"]) == len(E["ltr_ml_rest"]["info"]["seeds"]) == len(E["ltr_mt2_de"]["info"]["seeds"]) == 10

# 3. Δ, CI và cách đọc khớp phép tính viết lại độc lập (vòng lặp, trọng số đếm thay cho chỉ số).
rule = m["validation"]["ml_only_rule"]
assert [rule["main"][p]["pair"] for p in ("P1", "P2")] == [["ml_only", "br_s10"], ["mt2_de", "ml_rest"]]
for r in [*rule["main"].values(), *rule["describe"]]:
    a, b = (E[n]["per_claim_t1_A"] for n in r["pair"])
    keys = {(k[:2], k[3:]): k for k in a}
    ids = sorted({q for _, q in keys}, key=lambda q: int(q) if q.isdigit() else q)
    draws = np.random.default_rng(27).integers(0, len(ids), size=(10000, len(ids)))
    counts = np.stack([np.bincount(d, minlength=len(ids)) for d in draws])
    boot = {}
    for lang in ("ar", "de"):
        has = np.asarray([(lang, q) in keys for q in ids])
        diff = np.asarray([a[keys[lang, q]] - b[keys[lang, q]] if h else 0. for q, h in zip(ids, has)])
        assert abs(diff.sum() / has.sum() - r["delta"][lang]) < 2e-5, (r["pair"], lang)
        boot[lang] = counts @ diff / (counts @ has)
    boot["avg"] = (boot["ar"] + boot["de"]) / 2
    tail = (100 - r["level"]) / 2
    for lang, values in boot.items():
        assert np.allclose(np.percentile(values, [tail, 100 - tail]), r["ci"][lang], atol=5e-5), (r["pair"], lang)
assert [r["level"] for r in rule["main"].values()] == [97.5, 97.5] and {r["level"] for r in rule["describe"]} == {95}
p1, p2 = (rule["main"][p]["ci"]["avg"][0] > 0 for p in ("P1", "P2"))
assert rule["reading"].startswith({(1, 1): "LẶP LẠI", (1, 0): "MiniLM ĐỦ", (0, 1): "MiniLM có", (0, 0): "KHÔNG"}[p1, p2])
assert not [p.name for p in out.rglob("exp_*.zip") if "ml_only" in p.name or "ml_rest" in p.name]
print(f"{len(common)} thí nghiệm chung trùng notebook 08; đúng 4 cột; quy tắc khớp phép tính lại ({rule['reading']})\nĐẠT")
