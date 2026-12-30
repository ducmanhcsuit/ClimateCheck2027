"""Kiểm tra notebook 19 trên output mock của run_extra.py.
    py -3.14 tests/mock/test_mlft_neg.py <root mock> <lượt neg> <lượt làm mốc>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1]).resolve()
out = root / sys.argv[2] / "output"
manifest = lambda p: json.loads(next((p / "submissions").glob("manifest-*.json")).read_text(encoding="utf-8"))  # noqa: E731
ref = root / sys.argv[3] / "output"  # mốc phải chạy cùng loại máy (CPU hoặc GPU) với lượt cần kiểm
m, old = manifest(out), manifest(ref / "08" if (ref / "08").is_dir() else ref)["experiments"]
E, neg = m["experiments"], m["validation"]["mlft_neg"]

# 1. Thí nghiệm chung trùng notebook 08; bản mới thay đúng 4 cột của mlft.
common = set(E) & set(old)
assert {"mt2", "mt2_de", "mlft"} <= common
for n in common:
    assert E[n]["per_claim_t1_A"] == old[n]["per_claim_t1_A"] and E[n]["t2_oof_e2e"] == old[n]["t2_oof_e2e"], n
parts = ("", "__z", "__rk", "__gap")
for ranker in ("ltr", "logreg"):
    full = set(E[f"{ranker}_mlft_full"]["info"]["features"])
    for s in (127, 227):
        got = set(E[f"{ranker}_mlft_full_deep{s}"]["info"]["features"])
        assert full - got == {f"mlft_en{p}" for p in parts} and got - full == {f"mlft_deep{s}_en{p}" for p in parts}, (ranker, s)
assert not [n for n in E if "top" in n]

# 2. Vùng negative đổi thật: hạng trung bình của negative đã rút nằm trong vùng và hai vùng tách nhau.
low, high = neg["windows"]["top"], neg["windows"]["deep"]
for s in (127, 227):
    a, b = (neg["sampled"][f"mlft_{w}{s}"] for w in ("top", "deep"))
    assert low[0] <= a["mean_rank"] < low[1] <= high[0] <= b["mean_rank"] < high[1] and a["n"] > 0 and b["n"] > 0
F = pd.read_parquet(out / "v5_store/features.parquet")
assert F[["mlft_en", "mlft_deep127_en", "mlft_deep227_en"]].notna().all().all()
names = ["mlft", *(f"mlft_{w}{s}" for w in ("deep", "top") for s in (127, 227))]
roots = (out / "cc27-cache/finetune", root / sys.argv[2] / "input/nb-08/cc27-cache/finetune")
states = {n: {p.stem.rsplit("fold", 1)[1]: p for r in roots for p in r.glob(f"{n}-*-fold*.pt")} for n in names}
assert len({frozenset(v) for v in states.values()}) == 1 and states["mlft"], {k: sorted(v) for k, v in states.items()}
for f in states["mlft"]:
    W = [torch.load(states[n][f], map_location="cpu") for n in names]
    for i in range(len(W)):
        for j in range(i):
            assert any(not torch.equal(W[i][k], W[j][k]) for k in W[i]), (f, names[i], names[j])

# 3. Quy tắc khớp phép tính lại từ T1 từng claim.
rule, per = m["validation"]["mlft_neg_rule"], neg["per_claim_alone"]
side = lambda w, k: np.mean([per[f"mlft_{w}{s}_en"][k] for s in (127, 227)])  # noqa: E731
for lang in ("ar", "de"):
    keys = [k for k in per["mlft_en"] if k.startswith(lang)]
    assert abs(np.mean([side("deep", k) - side("top", k) for k in keys]) - rule["main"]["delta"][lang]) < 1e-9
    assert abs(np.mean([per["mlft_en"][k] for k in keys]) - neg["t1_alone"]["mlft_en"][lang]) < 1e-4
lo, hi = rule["main"]["ci"]["avg"]
signs = {rule["describe"][f"đứng riêng, deep − top, seed {s}"]["delta"]["avg"] > 0 for s in (127, 227)}
assert rule["reading"].startswith("CHƯA") == (lo <= 0 <= hi or len(signs) > 1)
assert not [p.name for p in out.rglob("exp_*.zip") if "deep" in p.name]
print(f"{len(common)} thí nghiệm chung trùng notebook 08; {json.dumps(neg['sampled'])}; quy tắc khớp ({rule['reading']})\nĐẠT")
