"""Quy tắc nhận `deep` vào cấu hình chính (đăng ký trước `mlft_neg`, PROGRESS.md 2026-12-28). Viết trước khi notebook 19 có số.

    python scripts/paper/mlft_neg_accept.py outputs/manifests/manifest-cc27-v5.21.0-E4-<RUN>.json
    python scripts/paper/mlft_neg_accept.py --check   # tính lại phép so đã báo của notebook 14 (V24)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/manifests/manifest-cc27-v5.16.0-E4-20261227T073807429310Z.json"
SEEDS, SAMPLES, SEED, MAX_DROP = (127, 227), 10_000, 27, .003


def mean_t1(path, names):
    """T1 từng claim (claim × [ar, de]), trung bình các thí nghiệm trong `names`."""
    experiments = json.loads(Path(path).read_text(encoding="utf8"))["experiments"]
    per = [experiments[n]["per_claim_t1_A"] for n in names]
    if any(p.keys() != per[0].keys() for p in per):
        raise SystemExit(f"{names} không cùng tập claim")
    ids = sorted({k.split(":", 1)[1] for k in per[0]})
    return ids, np.array([[np.mean([p[f"{l}:{c}"] for p in per]) for l in ("ar", "de")] for c in ids])


def compare(new, old):
    (ids, a), (other, b) = mean_t1(*new), mean_t1(*old)
    if ids != other:
        raise SystemExit("hai vế không cùng tập claim")
    diff = a - b
    diff = np.column_stack([diff, diff.mean(axis=1)])
    draws = np.random.default_rng(SEED).integers(0, len(diff), (SAMPLES, len(diff)))
    ci = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5], axis=0)
    for i, name in enumerate(("AR", "DE", "TB")):
        print(f"{name}: {a.mean(0)[i] if i < 2 else a.mean():.4f} so với {b.mean(0)[i] if i < 2 else b.mean():.4f}, "
              f"Δ {diff[:, i].mean():+.4f} CI 95% [{ci[0, i]:+.4f}, {ci[1, i]:+.4f}]")
    return diff.mean(axis=0), ci


if sys.argv[1:] == ["--check"]:
    delta, ci = compare((BASE, [f"mlft_full_s{s}" for s in SEEDS]), (BASE, [f"mlft_s{s}" for s in SEEDS]))
    print("V24 đã báo: AR +0.0031 [−0.0023, +0.0086], DE +0.0011")
else:
    delta, ci = compare((sys.argv[1], [f"mlft_full_deep{s}" for s in SEEDS]), (BASE, [f"mlft_full_s{s}" for s in SEEDS]))
    ok = ci[0, 2] > 0 and min(delta[:2]) >= -MAX_DROP
    print(f"QUY TẮC NHẬN deep: {'ĐẠT, dùng mlft_full_deep127' if ok else 'KHÔNG ĐẠT, giữ cấu hình chính'}")
