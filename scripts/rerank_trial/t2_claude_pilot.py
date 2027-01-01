"""V48 `cl_t2`, bước thử: Claude gán nhãn mù các cặp Task 2 mà hệ q27c + dl4 phân vân. Đăng ký trước: PROGRESS.md, 2027-01-01.
    python scripts/rerank_trial/t2_claude_pilot.py make     ghi đề vào outputs/claude_t2 (nhãn thật nằm ở tệp riêng key.json)
    python scripts/rerank_trial/t2_claude_pilot.py score    đọc answers.txt (mỗi dòng: số thứ tự, S/R/N), rồi mới mở key.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t2_dl4 import LABELS, ROOT, read  # noqa: E402

OUT, SEED, N_CAL, N_TEST, PARTS = ROOT / "outputs/claude_t2", 27, 16, 160, 4
RUNS = ("outputs/dl4/s27/labeling/dl4.jsonl", "outputs/dl4/gop/s127/work/labeling/dl4.jsonl")


def stack():
    """Xác suất OOF của hệ q27c + dl4 trên mọi cặp train DE có nhãn, và cặp nào nằm trong top 10 của final_dlrel3."""
    path, = (ROOT / "outputs/dlrel3/nb28/submissions").glob("oof_gold-*.parquet")
    rows = [r for r in pq.read_table(path).to_pylist() if r["experiment"] == "final_dlrel3" and r["lang"] == "de"]
    key = [("de", r["claim_id"], int(r["abstract_id"])) for r in rows]
    t = np.load(ROOT / "outputs/stage2/table.npz")
    fold_of = dict(zip(t["claim"].tolist(), t["fold"].tolist()))
    fold, y = np.array([fold_of[k[1]] for k in key]), np.array([LABELS.index(r["gold"]) for r in rows])
    q, runs = read(ROOT / "outputs/llm_gate/t2/q27c.jsonl"), [read(ROOT / p) for p in RUNS]
    log = lambda v: np.log(np.clip(v / v.sum(), 1e-5, 1))  # noqa: E731
    x = np.stack([np.concatenate([log(q[k]), log(np.mean([r[k] for r in runs], 0)[:3])]) for k in key])
    p = np.zeros((len(y), 3))
    for f in range(5):
        p[fold == f] = LogisticRegression(C=.1, max_iter=2000, class_weight="balanced").fit(x[fold != f], y[fold != f]).predict_proba(x[fold == f])
    inside = np.array([r["rank"] is not None and r["rank"] <= 10 for r in rows])
    return key, y, p, inside, np.stack([q[k] for k in key])


def make():
    key, y, p, inside, q = stack()
    pool = np.flatnonzero(inside)
    unsure = pool[np.argsort(p[pool].max(1))[:len(pool) // 3]]  # một phần ba phân vân nhất
    rng = np.random.default_rng(SEED)
    claims = rng.permutation(sorted({key[i][1] for i in unsure}))
    cal, test = [], []
    for c in claims:  # chia theo claim: ví dụ mẫu và đề không chung claim
        (cal if len(cal) < N_CAL else test).extend(i for i in unsure if key[i][1] == c)
    test = sorted(rng.choice(test, N_TEST, replace=False), key=lambda i: (list(claims).index(key[i][1]), rng.random()))
    shared = next((ROOT / "outputs/bi/input/00").rglob("shared"))
    ids = {key[i][2] for i in [*cal, *test]}
    corpus = pq.read_table(shared / "corpus.parquet", columns=["abstract_id", "document"])
    docs = {r["abstract_id"]: r["document"] for r in corpus.filter(pc.is_in(corpus["abstract_id"], value_set=pa.array(sorted(ids), corpus["abstract_id"].type))).to_pylist()}
    claim = {r["claim_id"]: r["claim"] for r in pq.read_table(shared / "claims.parquet").to_pylist() if r["lang"] == "de"}
    english = dict(json.loads((ROOT / "src/climatecheck/rerank/data/claims_de_mt2.json").read_text(encoding="utf-8"))["texts"])

    def show(items, gold):
        out, last = [], None
        for n, i in items:
            _, c, d = key[i]
            if c != last:
                out.append(f"\n=== CLAIM: {english[c]}\n    [DE] {claim[c]}")
                last = c
            out.append(f"#{n}{' ĐÁP ÁN ' + 'SRN'[y[i]] if gold else ''}: {docs[d]}")
        return "\n".join(out)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mau.txt").write_text(show([(f"m{n}", i) for n, i in enumerate(cal, 1)], True), encoding="utf-8")
    for part in range(PARTS):
        (OUT / f"de{part + 1}.txt").write_text(show([(n, i) for n, i in enumerate(test, 1) if (n - 1) * PARTS // N_TEST == part], False), encoding="utf-8")
    (OUT / "key.json").write_text(json.dumps({"pairs": [key[i] for i in test], "gold": y[test].tolist(), "stack": p[test].tolist(), "q27c": q[test].tolist(), "pool": len(pool), "unsure": len(unsure)}), encoding="utf-8")
    print(f"{len(pool)} cặp trong top 10, {len(unsure)} cặp phân vân, đề {len(test)}, mẫu {len(cal)}")


def score():
    k = json.loads((OUT / "key.json").read_text(encoding="utf-8"))
    given = {int(a): "SRN".index(b) for a, b in (line.split() for line in (OUT / "answers.txt").read_text(encoding="utf-8").splitlines() if line.strip())}
    y = np.array(k["gold"])
    if sorted(given) != list(range(1, len(y) + 1)):
        raise ValueError("Thiếu hoặc thừa câu trả lời.")
    mine, base, q = np.array([given[i + 1] for i in range(len(y))]), np.array(k["stack"]).argmax(1), np.array(k["q27c"]).argmax(1)

    def f1(y, p):
        m = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
        return float((2 * np.diagonal(m) / np.maximum(1, m.sum(0) + m.sum(1))).mean())

    claims = np.array([c for _, c, _ in k["pairs"]])
    groups, rng = [np.flatnonzero(claims == c) for c in sorted(set(claims))], np.random.default_rng(SEED)
    draws = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
    for name, other in (("q27c+dl4", base), ("q27c", q)):
        acc = [np.mean(mine[d] == y[d]) - np.mean(other[d] == y[d]) for d in draws]
        print(f"Claude {np.mean(mine == y):.3f} (macro-F1 {f1(y, mine):.3f}) so với {name} {np.mean(other == y):.3f} ({f1(y, other):.3f}): "
              f"Δ đúng {np.mean(mine == y) - np.mean(other == y):+.3f} {np.quantile(acc, [.025, .975]).round(3)}")
    print("Nhầm lẫn của Claude (hàng = gold S, R, N):\n", np.bincount(y * 3 + mine, minlength=9).reshape(3, 3))
    gain = np.mean(mine == y) - np.mean(base == y)
    print(f"CỔNG V48: {'ĐẠT' if gain >= .05 and f1(y, mine) > f1(y, base) else 'KHÔNG ĐẠT'} (cần Δ đúng ≥ 0.05 so với q27c+dl4 và macro-F1 cao hơn)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"make": make, "score": score}[sys.argv[1]]()
