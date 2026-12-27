"""Kiểm tra notebook 13 hoặc 14 trên output mock của run_extra.py.
    py -3.14 tests/mock/test_ablate_fullseed.py <root mock> <ablate|fullseed> <lượt> <lượt 08 làm mốc>"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
root, mode = Path(sys.argv[1]).resolve(), sys.argv[2]
out = root / sys.argv[3] / "output"
manifest = lambda p: json.loads(next((p / "submissions").glob("manifest-*.json")).read_text(encoding="utf-8"))  # noqa: E731
m, old = manifest(out), manifest(root / sys.argv[4] / "output/08")["experiments"]
E = m["experiments"]
features = lambda n: set(E[n]["info"]["features"])  # noqa: E731

common = set(E) & set(old)
assert {"br_s10", "mt2", "mt2_de", "mlft", "ltr_mlft_full", "logreg_mlft_full", "mlft_full"} <= common
for n in common:
    assert E[n]["per_claim_t1_A"] == old[n]["per_claim_t1_A"] and E[n]["t2_oof_e2e"] == old[n]["t2_oof_e2e"], n


def check(r):
    """Tính lại Δ và CI bằng cách khác: số lần mỗi claim được rút làm trọng số."""
    a, b = ({k: np.mean([E[n]["per_claim_t1_A"][k] for n in r[side]]) for k in E[r[side][0]]["per_claim_t1_A"]} for side in ("new", "old"))
    ids = sorted({k[3:] for k in a}, key=lambda q: int(q) if q.isdigit() else q)
    draws = np.random.default_rng(27).integers(0, len(ids), size=(10000, len(ids)))
    counts, boot, tail = np.stack([np.bincount(d, minlength=len(ids)) for d in draws]), {}, (100 - r["level"]) / 2
    for lang in ("ar", "de"):
        has = np.asarray([f"{lang}:{q}" in a for q in ids])
        diff = np.asarray([a[f"{lang}:{q}"] - b[f"{lang}:{q}"] if h else 0. for q, h in zip(ids, has)])
        assert abs(diff.sum() / has.sum() - r["delta"][lang]) < 2e-5
        boot[lang] = counts @ diff / (counts @ has)
    boot["avg"] = (boot["ar"] + boot["de"]) / 2
    assert all(np.allclose(np.percentile(v, [tail, 100 - tail]), r["ci"][l], atol=5e-5) for l, v in boot.items()), (r["new"], r["old"])


if mode == "ablate":
    heads = {"ab_minilm": ("minilm_", "mlft_"), "ab_bge": ("bge0_", "bgeft_"), "ab_nli": ("nli0_", "nliFT_"), "ab_qwen": ("qwen4_",)}
    for ranker in ("ltr", "logreg"):
        full, gone = features(f"{ranker}_mlft_full"), {}
        for n in ("ab_prior", "ab_branches", *heads):
            assert features(f"{ranker}_{n}") < full
            gone[n] = full - features(f"{ranker}_{n}")
        for n, prefix in heads.items():
            assert gone[n] == {c for c in full if c.startswith(prefix)} and any("mt2" in c for c in gone[n]), n
        assert gone["ab_branches"] == features("ltr_v4_br") - features("ltr_v4")
        assert len(gone["ab_prior"]) == 12 and all("prior" in c or c.startswith("nn_") or c.endswith("_mt2de") for c in gone["ab_prior"]), gone["ab_prior"]
        names = list(gone)
        assert not any(gone[a] & gone[b] for i, a in enumerate(names) for b in names[i + 1:])
        print(ranker, len(full), {n: len(c) for n, c in gone.items()})
    rule = m["validation"]["ablate_rule"]
    assert set(rule["main"]) == set(gone) and all(abs(r["level"] - (100 - 5 / 6)) < 1e-9 and r["new"] == ["mlft_full"] and r["old"] == [n] for n, r in rule["main"].items())
    for r in [*rule["main"].values(), *rule["describe"].values()]:
        check(r)
    assert all(r["reading"].startswith("CÓ" if r["ci"]["avg"][0] > 0 else "bỏ" if r["ci"]["avg"][1] < 0 else "chưa") for r in rule["main"].values())
else:
    extra = features("ltr_mlft_full") - features("ltr_mlft")
    for ranker in ("ltr", "logreg"):
        for s in (127, 227):
            assert features(f"{ranker}_mlft_full_s{s}") - features(f"{ranker}_mlft_s{s}") == extra and features(f"{ranker}_mlft_s{s}") < features(f"{ranker}_mlft_full_s{s}")
    rule = m["validation"]["full_seed_rule"]
    r = rule["main"]
    assert r["new"] == ["mlft_full_s127", "mlft_full_s227"] and r["old"] == ["mlft_s127", "mlft_s227"] and r["level"] == 95
    for found in [r, *rule["describe"].values()]:
        check(found)
    assert rule["accepted"] == (r["ci"]["ar"][0] > 0 and r["delta"]["de"] >= -.003)
assert {p.name for p in out.rglob("exp_*.zip")} == {"exp_E4_mlft_full.zip"}, [p.name for p in out.rglob("exp_*.zip")]
print(f"{len(common)} thí nghiệm chung trùng notebook 08; quy tắc khớp phép tính lại\nĐẠT")
