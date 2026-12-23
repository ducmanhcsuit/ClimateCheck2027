"""So Task 2 e2e (macro-F1) OOF ghép cặp giữa hai lần chạy, từ oof_gold-*.parquet (bootstrap theo claim_id, 10,000 mẫu).
    python scripts/paper/compare_runs_t2.py <thư mục mới> <thư mục mốc> <thí nghiệm mới>:<thí nghiệm mốc> [...]
In CI 90% (quy tắc chọn) và CI 95% (paper). AR và DE của cùng claim được lấy mẫu cùng nhau."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
LABELS = ["Supports", "Refutes", "Not Enough Information"]
new, base = (pd.read_parquet(next(Path(p).glob("oof_gold-*.parquet"))) for p in sys.argv[1:3])
claims = sorted(new["claim_id"].unique())
if claims != sorted(base["claim_id"].unique()):
    raise SystemExit("Hai lần chạy không cùng tập claim")
weights = np.random.default_rng(27).multinomial(len(claims), np.full(len(claims), 1 / len(claims)), size=10_000).astype(float)


def confusion(frame, name):
    """claim x ngôn ngữ x 9 (gold*3 + dự đoán; cặp ngoài top 10 tính là NEI)."""
    g = frame[frame["experiment"] == name]
    if g.empty:
        raise SystemExit(f"Không có thí nghiệm {name}")
    y = g["gold"].map(LABELS.index).to_numpy()
    pred = g["label"].map(LABELS.index, na_action="ignore").fillna(2).astype(int).to_numpy()
    pred = np.where(g["rank"].fillna(10**6).to_numpy(dtype="int64") <= 10, pred, 2)
    out = np.zeros((len(claims), 2, 9))
    np.add.at(out, (g["claim_id"].map({c: i for i, c in enumerate(claims)}).to_numpy(), (g["lang"] == "de").to_numpy(int), y * 3 + pred), 1)
    return out


def macro_f1(cm):
    cm = cm.reshape(*cm.shape[:-1], 3, 3)
    return (2 * np.diagonal(cm, axis1=-2, axis2=-1) / np.maximum(1, cm.sum(-1) + cm.sum(-2))).mean(-1)


for item in sys.argv[3:]:
    a, b = (confusion(f, n) for f, n in zip((new, base), item.split(":")))
    if not np.array_equal(a.reshape(*a.shape[:2], 3, 3).sum(-1), b.reshape(*b.shape[:2], 3, 3).sum(-1)):
        raise SystemExit(f"{item}: hai bên không cùng cặp gold")
    fa, fb = macro_f1(a.sum(0)), macro_f1(b.sum(0))
    boot = np.stack([macro_f1(weights @ a[:, l]) - macro_f1(weights @ b[:, l]) for l in (0, 1)], 1)
    boot, delta = np.column_stack([boot, boot.mean(1)]), np.append(fa - fb, (fa - fb).mean())
    print(f"{item}  mới {fa.round(4)}  mốc {fb.round(4)}")
    for name, d, s in zip(("AR", "DE", "TB"), delta, boot.T):
        q = np.percentile(s, [5, 95, 2.5, 97.5])
        print(f"   {name} {d:+.4f}  CI90 [{q[0]:+.4f}, {q[1]:+.4f}]  CI95 [{q[2]:+.4f}, {q[3]:+.4f}]")
