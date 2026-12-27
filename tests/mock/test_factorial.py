"""Kiểm tra notebook 16 trên output mock của run_extra.py.
    py -3.14 tests/mock/test_factorial.py <root mock> <lượt đủ seed> <lượt đủ cấu hình> <lượt 08 làm mốc> [lượt notebook 13]
Lượt đủ seed chạy 10 seed với FAC_ORDER ngắn; lượt đủ cấu hình chạy mọi cấu hình với ít seed cho nhanh."""
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1]).resolve()
manifest = lambda p: json.loads(next((p / "submissions").glob("manifest-*.json")).read_text(encoding="utf-8"))  # noqa: E731
exact, full = (manifest(root / n / "output") for n in sys.argv[2:4])
old = manifest(root / sys.argv[4] / "output/08")["experiments"]

# 1. mlft_full ra đúng T1 từng claim của notebook 08; thiếu cấu hình thì không kết luận.
for n in ("ltr_mlft_full", "logreg_mlft_full", "mlft_full"):
    assert exact["experiments"][n]["per_claim_t1_A"] == old[n]["per_claim_t1_A"], n
rule = exact["validation"]["fac_rule"]
assert rule["reference"]["claims_changed"] == 0 and not rule["main"] and not rule["shapley"]

# 2. Đủ 16 tập con, mỗi cấu hình bỏ đúng cột và giữ thứ tự.
E, base = full["experiments"], old["ltr_mlft_full"]["info"]["features"]
FAMILY = {"minilm": "minilm", "mlft": "minilm", "bge0": "bge", "bgeft": "bge", "nli0": "nli", "nliFT": "nli", "qwen4": "qwen"}
NAMES = ("minilm", "bge", "nli", "qwen")
sets = {"fac_none": set(), "mlft_full": set(NAMES)} | {n: set(n.split("_")[1:]) for n in full["settings"]["drops"] if n != "fac_none"}
assert len(sets) == 16 == len({frozenset(s) for s in sets.values()})
for n, on in sets.items():
    want = [c for c in base if FAMILY.get(c.split("_")[0]) in on or c.split("_")[0] not in FAMILY]
    assert E[f"ltr_{n}"]["info"]["features"] == E[f"logreg_{n}"]["info"]["features"] == want, n
    assert E[n]["info"]["members"] == [f"ltr_{n}", f"logreg_{n}"]
if len(sys.argv) > 5:  # bỏ một họ phải đúng bằng cấu hình ab_* của notebook 13
    ab = manifest(next((root / sys.argv[5]).rglob("submissions")).parent)["experiments"]
    for f in NAMES:
        name = "fac_" + "_".join(g for g in NAMES if g != f)
        assert ab[f"ltr_ab_{f}"]["info"]["features"] == E[f"ltr_{name}"]["info"]["features"], f

# 3. Δ, CI, Shapley khớp phép tính viết lại độc lập.
rule = full["validation"]["fac_rule"]
T1 = {frozenset(on): E[n]["per_claim_t1_A"] for n, on in sets.items()}
ids = sorted({k[3:] for k in T1[frozenset()]})
draws = np.random.default_rng(27).integers(0, len(ids), size=(10000, len(ids)))
counts = np.stack([np.bincount(d, minlength=len(ids)) for d in draws])


def check(r, level, per_claim, tolerance=5e-5):
    boot = {}
    for lang in ("ar", "de"):
        keys = [f"{lang}:{q}" for q in ids]
        has = np.asarray([k in T1[frozenset()] for k in keys])
        diff = np.asarray([per_claim(k) if h else 0. for k, h in zip(keys, has)])
        assert abs(diff.sum() / has.sum() - r["delta"][lang]) < tolerance, (r["weights"], lang)
        boot[lang] = counts @ diff / (counts @ has)
    boot["avg"] = (boot["ar"] + boot["de"]) / 2
    assert r["level"] == level
    for lang, v in boot.items():
        assert np.allclose(np.percentile(v, [(100 - level) / 2, 50 + level / 2]), r["ci"][lang], atol=2e-4), (r["weights"], lang)


ALL = frozenset(NAMES)
assert list(rule["main"]) == list(rule["shapley"]) == list(NAMES) and len(rule["describe"]) == 9 and not rule["skipped"]
for f in NAMES:
    inside = lambda k: T1[frozenset({f})][k] - T1[frozenset()][k]  # noqa: E731
    outside = lambda k: T1[ALL][k] - T1[ALL - {f}][k]  # noqa: E731
    r = rule["main"][f]
    check(r, 98.75, lambda k: inside(k) - outside(k))
    assert ("TRÙNG" in r["reading"]) == (r["ci"]["avg"][0] > 0) and ("CHƯA" in r["reading"]) == (r["ci"]["avg"][0] <= 0 <= r["ci"]["avg"][1])
    check(rule["describe"][f"{f}: Δ_in"], 95, inside)
    check(rule["describe"][f"{f}: Δ_out"], 95, outside)
    check(rule["shapley"][f], 95, lambda k: np.mean([T1[frozenset(o[:o.index(f) + 1])][k] - T1[frozenset(o[:o.index(f)])][k] for o in permutations(NAMES)]))
total = rule["describe"]["mlft_full − fac_none"]
check(total, 95, lambda k: T1[ALL][k] - T1[frozenset()][k])
assert abs(sum(r["delta"]["avg"] for r in rule["shapley"].values()) - total["delta"]["avg"]) < 1e-9
assert rule["top10"]["mlft_full"]["same_as_mlft_full"] == 10
print("mlft_full trùng notebook 08 ở từng claim; đủ 16 tập con, đúng cột; O(X), Δ, Shapley khớp phép tính lại\nĐẠT")
