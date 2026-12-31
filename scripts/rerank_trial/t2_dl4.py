"""V47 `dl4`, phần Task 2: logistic trên log xác suất q27c và dl4 so với chỉ q27c, trên claim DE. Đăng ký trước: PROGRESS.md, 2026-12-31.
    python scripts/rerank_trial/t2_dl4.py <thư mục có oof_gold-*.parquet> <thí nghiệm> <q27c.jsonl> <dl4.jsonl seed 27> <dl4.jsonl seed 127> [kết quả.json]"""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["Supports", "Refutes", "Not Enough Information"]
MIN_GAIN, DRAWS, SEED = .003, 5000, 27


def read(path):
    return {tuple(r["pair"]): np.asarray(r["p"], float) for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())}


def f1(y, p):
    m = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
    return float((2 * np.diagonal(m) / np.maximum(1, m.sum(0) + m.sum(1))).mean())


def main(gold_dir, experiment, q27c, *rest):
    out = Path(rest[-1]) if rest[-1].endswith(".json") else None
    runs = [read(p) for p in (rest[:-1] if out else rest)]
    path, = Path(gold_dir).glob("oof_gold-*.parquet")
    rows = [r for r in pq.read_table(path).to_pylist() if r["experiment"] == experiment and r["lang"] == "de"]
    key = [("de", r["claim_id"], int(r["abstract_id"])) for r in rows]
    table = np.load(ROOT / "outputs/stage2/table.npz")
    fold_of = dict(zip(table["claim"].tolist(), table["fold"].tolist()))
    y, claims = np.array([LABELS.index(r["gold"]) for r in rows]), np.array([k[1] for k in key])
    fold = np.array([fold_of[c] for c in claims])
    inside = np.array([r["rank"] is not None and r["rank"] <= 10 for r in rows])
    now = np.array([LABELS.index(r["label"]) if i and r["label"] else 2 for r, i in zip(rows, inside)])  # cặp ngoài top 10 tính là NEI
    stored = read(q27c)
    mean = {k: np.mean([r[k] for r in runs], 0)[:3] for k in key}
    log = lambda s: np.log(np.clip([s[k] / s[k].sum() for k in key], 1e-5, 1))  # noqa: E731
    parts = {"q27c": log(stored), "dl4": log(mean)}

    def predict(names):
        x, p = np.hstack([parts[n] for n in names]), np.zeros((len(y), 3))
        for f in range(5):
            held = fold == f
            p[held] = LogisticRegression(C=.1, max_iter=2000, class_weight="balanced").fit(x[~held], y[~held]).predict_proba(x[held])
        return np.where(inside, p.argmax(1), 2)

    groups = [np.flatnonzero(claims == c) for c in sorted(set(claims))]
    weights = np.random.default_rng(SEED).multinomial(len(groups), np.ones(len(groups)) / len(groups), size=DRAWS).astype(float)

    def drawn(p):
        m = np.einsum("bc,cij->bij", weights, np.stack([np.bincount(y[i] * 3 + p[i], minlength=9).reshape(3, 3) for i in groups]).astype(float))
        return (2 * np.diagonal(m, axis1=1, axis2=2) / np.maximum(1, m.sum(1) + m.sum(2))).mean(1)

    base, new = predict(["q27c"]), predict(["q27c", "dl4"])
    report = {"experiment": experiment, "pairs": len(y), "claims": len(groups), "e2e": {"hiện tại": f1(y, now), "q27c": f1(y, base), "q27c+dl4": f1(y, new), "dl4 riêng": f1(y, predict(["dl4"]))}}
    for name, other in (("q27c", base), ("hiện tại", now)):
        lo, hi = np.quantile(drawn(new) - drawn(other), [.025, .975])
        report[f"so với {name}"] = {"delta": f1(y, new) - f1(y, other), "ci": [float(lo), float(hi)],
                                    "by_fold": [round(f1(y[fold == f], new[fold == f]) - f1(y[fold == f], other[fold == f]), 4) for f in range(5)]}
        print(f"Δ T2 e2e so với {name}: {report[f'so với {name}']['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}], theo fold {report[f'so với {name}']['by_fold']}")
    report["passed"] = all(report[f"so với {n}"]["delta"] >= MIN_GAIN for n in ("q27c", "hiện tại"))
    report["claim"] = report["so với q27c"]["ci"][0] > 0
    print("T2 e2e:", {k: round(v, 4) for k, v in report["e2e"].items()}, f"({len(y)} cặp, {len(groups)} claim)")
    print(f"QUY TẮC DL4 TASK 2, để nộp: {'ĐẠT' if report['passed'] else 'KHÔNG ĐẠT'} (cần Δ ≥ {MIN_GAIN} so với cả hai); để viết là tăng: {'ĐẠT' if report['claim'] else 'KHÔNG ĐẠT'} (cần cận dưới > 0 so với q27c)")
    if out:
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:])
