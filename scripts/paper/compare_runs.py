"""So T1 OOF ghép cặp giữa hai lần chạy, từ manifest (bootstrap theo claim_id, 5,000 mẫu, CI 90% như PROGRESS.md).
    python scripts/paper/compare_runs.py <manifest mới> <manifest mốc> [thí nghiệm ...]      mặc định: v4_ens"""
import json
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
new, base = (json.load(open(p, encoding="utf8"))["experiments"] for p in sys.argv[1:3])
for name in sys.argv[3:] or ["v4_ens"]:
    a, b = new[name]["per_claim_t1_A"], base[name]["per_claim_t1_A"]
    if set(a) != set(b):
        raise SystemExit(f"{name}: hai lần chạy không cùng tập claim")
    claims = sorted({k.split(":", 1)[1] for k in a})
    diff = np.array([[a[f"{lang}:{c}"] - b[f"{lang}:{c}"] for lang in ("ar", "de")] for c in claims])
    diff = np.column_stack([diff, diff.mean(1)])
    boot = diff[np.random.default_rng(27).integers(0, len(diff), (5000, len(diff)))].mean(1)
    low, high = np.percentile(boot, [5, 95], axis=0)
    print(f"{name} ({len(claims)} claim):", " · ".join(
        f"{n} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]{'*' if lo > 0 else ''}" for n, m, lo, hi in zip(("AR", "DE", "TB"), diff.mean(0), low, high)))
