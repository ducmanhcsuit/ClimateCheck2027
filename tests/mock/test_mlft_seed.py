"""Kiểm tra notebook 11 trên output mock của run_extra.py.
    py -3.14 tests/mock/test_mlft_seed.py <root mock> <lượt seed> <lượt 08 làm mốc>"""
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
m, old = manifest(out), manifest(root / sys.argv[3] / "output/08")["experiments"]
E = m["experiments"]

# 1. Thí nghiệm chung trùng notebook 08; hai bản mới có đúng 4 cột của seed mình thay cho 4 cột của mlft.
common = set(E) & set(old)
assert {"mt2", "mt2_de", "ltr_mlft", "logreg_mlft", "mlft"} <= common
for n in common:
    assert E[n]["per_claim_t1_A"] == old[n]["per_claim_t1_A"] and E[n]["t2_oof_e2e"] == old[n]["t2_oof_e2e"], n
base = set(E["ltr_mt2_de"]["info"]["features"])
parts = ("", "__z", "__rk", "__gap")
assert set(E["ltr_mlft"]["info"]["features"]) - base == {f"mlft_en{p}" for p in parts}
for s in (127, 227):
    got = set(E[f"ltr_mlft_s{s}"]["info"]["features"])
    assert base < got and got - base == {f"mlft{s}_en{p}" for p in parts}, sorted(got - base)

# 2. Điểm phủ như mlft nhưng khác giá trị; trọng số của ba seed khác nhau ở mọi fold.
F = pd.read_parquet(out / "v5_store/features.parquet")
columns = ["mlft_en", "mlft127_en", "mlft227_en"]
assert F[columns].notna().all().all()
assert all(not np.allclose(F[a], F[b]) for a, b in (columns[:2], columns[1:], columns[::2]))
folder = out / "cc27-cache/finetune"
states = {n: {p.stem.rsplit("fold", 1)[1]: p for r in (folder, root / sys.argv[2] / "input/nb-08/cc27-cache/finetune") for p in r.glob(f"{n}-*-fold*.pt")} for n in ("mlft", "mlft127", "mlft227")}
assert len({frozenset(v) for v in states.values()}) == 1 and states["mlft"], {k: sorted(v) for k, v in states.items()}
for f in states["mlft"]:
    a, b, c = (torch.load(states[n][f], map_location="cpu") for n in states)
    assert set(a) == set(b) == set(c) and any(not torch.equal(a[k], b[k]) for k in a) and any(not torch.equal(b[k], c[k]) for k in b), f

# 3. Quy tắc khớp phép tính lại; không có ZIP của hai bản mới.
rule = m["validation"]["mlft_seed_rule"]
for base_name, table in rule["against"].items():
    for n, names in {"mlft": ["mlft"], "mlft_s127": ["mlft_s127"], "TB hai seed mới": ["mlft_s127", "mlft_s227"], "TB ba seed": ["mlft", "mlft_s127", "mlft_s227"]}.items():
        for lang in ("ar", "de"):
            ref = E[base_name]["per_claim_t1_A"]
            want = np.mean([np.mean([E[x]["per_claim_t1_A"][k] for x in names]) - ref[k] for k in ref if k.startswith(lang)])
            assert abs(table[n]["delta"][lang] - want) < 2e-5, (base_name, n, lang)
main = rule["against"]["mt2_de"]["TB hai seed mới"]
assert rule["accepted"] == (main["avg_ci95"][0] > 0 and min(main["delta"]["ar"], main["delta"]["de"]) >= -.003)
assert not [p.name for p in out.rglob("*.zip") if "_s127" in p.name or "_s227" in p.name]
print(f"{len(common)} thí nghiệm chung trùng notebook 08; {len(states['mlft'])} fold mỗi seed, trọng số khác nhau; quy tắc khớp phép tính lại\nĐẠT")
