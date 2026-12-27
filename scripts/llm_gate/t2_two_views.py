"""KC2: stack Task 2 dùng điểm Qwen3.5-9B trên cả hai bản dịch (q9c + q9) so với chỉ q9c. Đăng ký trước: PROGRESS.md, 2026-12-27.
    py -3.14 scripts/llm_gate/t2_two_views.py
Chỉ đọc điểm có sẵn, không chạy LLM."""
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

import t2_local as T
from t2_local import ROOT, json, pl

sys.path.insert(0, str(ROOT / "scripts/pool_a"))
from common import Data  # noqa: E402

ANCHOR = (.5402, .5477)  # stack q9c, thứ hạng mt2 (PROGRESS.md, 2026-12-25)
RANKINGS = {"mt2": "cc27-v5.6.0-E4-20261224T234815170518Z", "final_full": "cc27-v5.12.0-E4-20261226T210230152232Z"}
LEVEL = 97.5

P, y = T.pairs()
y, ar = np.asarray(y), np.asarray([p[0] == "ar" for p in P])
llm = {}
for name in ("q9c", "q9"):
    got = {tuple(r["pair"]): r["p"] for r in map(json.loads, (T.OUT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines())}
    llm[name] = np.asarray([got[p] for p in P])
print(f"q9 và q9c cùng đáp án zero-shot ở {(llm['q9'].argmax(1) == llm['q9c'].argmax(1)).mean():.3f} trong {len(P)} cặp")

# Ma trận feature chép đúng từ t2_local.score; dòng MỐC bên dưới kiểm tra điều đó.
d = Data()
row = {(*d.keys[g], int(a)): i for i, (g, a) in enumerate(zip(d.g, d.docs)) if d.y[i]}
at = np.asarray([row.get(p, -1) for p in P])
get = lambda c: np.where(at >= 0, np.asarray(d.X[:, d.at[c]])[at], np.nan)  # noqa: E731
five = lambda S, R, N: [S, R, N, np.log(S + 1e-6) - np.log(R + 1e-6), 1 - N]  # noqa: E731
base = [c for v in ("nli0", "nliFT") for part in ("full", "win") for c in five(*(get(f"{v}_{part}_{t}") for t in "SRN"))]
base += [get(c) for c in ("qwen4_orig", "bgeft_en", "bgeft_orig", "bge0_en", "minilm_en")]

ids = {c: i for i, c in enumerate(sorted({p[1] for p in P}))}
cid = np.asarray([ids[p[1]] for p in P])
W = np.random.default_rng(27).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 10000)


def stack(names, fold, rank):
    M, out = np.stack([*base, np.log1p(rank), ar.astype(float), *(c for n in names for c in five(*llm[n].T))], 1), np.zeros(len(y), int)
    for f in range(5):
        fit, miss = fold != f, np.isnan(M)
        Z = np.where(miss, np.nan_to_num(np.nanmedian(M[fit], axis=0)), M)
        sd = Z[fit].std(0)
        sd[sd == 0] = 1
        Z = np.hstack([(Z - Z[fit].mean(0)) / sd, miss[:, miss[fit].any(0)].astype(float)])
        model = LogisticRegression(C=.5, max_iter=3000, class_weight="balanced", random_state=27).fit(Z[fit], y[fit])
        out[~fit] = model.predict_proba(Z[~fit]).argmax(1)
    return out


def boot(pred):
    """(10000, 2): macro-F1 của AR và DE ở mỗi mẫu claim."""
    res = []
    for m in (ar, ~ar):
        C = np.zeros((len(ids), 9))
        np.add.at(C, (cid[m], y[m] * 3 + pred[m]), 1)
        cm = (W @ C).reshape(-1, 3, 3)
        res.append((2 * np.einsum("bii->bi", cm) / np.maximum(1, cm.sum(1) + cm.sum(2))).mean(1))
    return np.stack(res, 1)


for ranking, run in RANKINGS.items():
    table = pl.read_parquet(ROOT / f"outputs/submissions-{run}/oof_gold-{run}.parquet").filter(pl.col("experiment") == ranking)
    gold = {(a, b, int(c)): (f, r) for a, b, c, f, r in table.select("lang", "claim_id", "abstract_id", "fold", "rank").rows()}
    fold, rank = np.asarray([gold[p][0] for p in P]), np.asarray([gold[p][1] or 1000 for p in P])
    top, pred, e2e, draws = rank <= 10, {}, {}, {}
    for names in (("q9c",), ("q9",), ("q9c", "q9")):
        n = "+".join(names)
        pred[n] = np.where(top, stack(names, fold, rank), 2)  # cặp ngoài top 10 tính là NEI
        e2e[n], draws[n] = np.asarray([T.macro(y[m], pred[n][m]) for m in (ar, ~ar)]), boot(pred[n])
        print(f"[{ranking}] stack {n:<7} T2 e2e AR {e2e[n][0]:.4f} DE {e2e[n][1]:.4f} TB {e2e[n].mean():.4f}")
    if ranking == "mt2":
        ok = np.abs(e2e["q9c"] - ANCHOR).max() < 6e-5
        print(f"MỐC stack q9c trên mt2: {'KHỚP' if ok else 'LỆCH, dừng'} {ANCHOR}")
        if not ok:
            sys.exit(1)
    delta, diff = e2e["q9c+q9"] - e2e["q9c"], draws["q9c+q9"] - draws["q9c"]
    tail = (100 - LEVEL) / 2
    ci = {n: np.percentile(x, [tail, 100 - tail]) for n, x in (("AR", diff[:, 0]), ("DE", diff[:, 1]), ("TB", diff.mean(1)))}
    text = " · ".join(f"{n} {v:+.4f} [{ci[n][0]:+.4f}, {ci[n][1]:+.4f}]" for n, v in zip(("AR", "DE", "TB"), (*delta, delta.mean())))
    verdict = f"  >>> {'ĐẠT' if ci['TB'][0] > 0 and delta.min() >= -.003 else 'KHÔNG ĐẠT'}" if ranking == "final_full" else "  (mô tả)"
    print(f"[{ranking}] Δ q9c+q9 − q9c, CI {LEVEL}%: {text}{verdict}")
    a, b = pred["q9c+q9"], pred["q9c"]
    print(f"[{ranking}] đổi nhãn {(a != b).sum()} trong {top.sum()} cặp top 10: thành đúng {((a != b) & (a == y)).sum()}, thành sai {((a != b) & (b == y)).sum()}, sai kiểu khác {((a != b) & (a != y) & (b != y)).sum()}")
