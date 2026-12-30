"""Kiểm tra độ nhạy của phép so `deep` − `top` (notebook 19) theo fold và seed. Viết sau khi có số, chỉ để mô tả."""
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "outputs/manifests/manifest-cc27-v5.21.0-E4-20261227T212658907935Z.json"
per = json.loads(MANIFEST.read_text(encoding="utf8"))["validation"]["mlft_neg"]["per_claim_alone"]
ids = sorted({k.split("/")[1] for k in per["mlft_en"]})
T1 = {c: np.array([np.mean([p[f"{l}/{q}"] for l in ("ar", "de")]) for q in ids]) for c, p in per.items()}
folds = dict(pl.read_parquet(sorted((ROOT / "outputs").glob("submissions-*/oof_gold-*.parquet"))[0]).select("claim_id", "fold").unique().rows())
fold = np.array([folds[q] for q in ids])

for c, v in T1.items():
    print(f"{c:16} TB {v.mean():.4f} · theo fold", " ".join(f"{v[fold == k].mean():.3f}" for k in range(5)))
D = {s: T1[f"mlft_deep{s}_en"] - T1[f"mlft_top{s}_en"] for s in (127, 227)}
for s, d in D.items():
    print(f"deep − top, seed {s}, theo fold:", " ".join(f"{d[fold == k].mean():+.4f}" for k in range(5)))
both = (D[127] + D[227]) / 2
for k in [None, *range(5)]:
    x = both[fold != k] if k is not None else both
    low, high = np.percentile(x[np.random.default_rng(27).integers(0, len(x), (10_000, len(x)))].mean(axis=1), [2.5, 97.5])
    print("đủ 5 fold" if k is None else f"bỏ fold {k}", f"{x.mean():+.4f} CI 95% [{low:+.4f}, {high:+.4f}]")
runs = np.array([d[fold == k].mean() for d in D.values() for k in range(5)])
print(f"10 cặp lượt học: TB {runs.mean():+.4f}, sai số chuẩn {runs.std(ddof=1) / 10 ** .5:.4f}, âm {(runs < 0).sum()}/10")
