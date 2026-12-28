"""V30 và V31: stack Task 2 với điểm của notebook 17 (q27c) và 18 (dlft) so với stack q9c. Đăng ký trước: PROGRESS.md, 2026-12-27.
    py -3.14 scripts/llm_gate/t2_new_scores.py [q27c=<đường dẫn .jsonl>] [dlft=<đường dẫn .jsonl>]
Không có tham số thì tìm outputs/llm_gate/t2/q27c.jsonl và dlft.jsonl. Chỉ đọc điểm có sẵn, chưa tới một phút CPU."""
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

import t2_local as T
from t2_local import ROOT, json, pl

sys.path.insert(0, str(ROOT / "scripts/pool_a"))
from common import Data  # noqa: E402

ANCHOR = (.5402, .5477)  # stack q9c, thứ hạng mt2 (PROGRESS.md, 2026-12-25)
RANKINGS = {"mt2": "cc27-v5.6.0-E4-20261224T234815170518Z", "final_full": "cc27-v5.12.0-E4-20261226T210230152232Z"}
LEVEL, MAX_DROP = 97.5, .003
# (cấu hình mới, là phép so chính hay chỉ mô tả); mốc luôn là stack q9c
COMPARE = [(("q27c",), True), (("q9c", "dlft"), True), (("q9c", "q27c"), False), (("q27c", "dlft"), False), (("dlft",), False)]

P, y = T.pairs()
y, ar = np.asarray(y), np.asarray([p[0] == "ar" for p in P])
paths = {n: T.OUT / f"{n}.jsonl" for n in ("q9c", "q27c", "dlft")} | {n: T.Path(v) for n, v in (a.split("=", 1) for a in sys.argv[1:])}
S = {}
for name, path in paths.items():
    if path.exists():
        got = {tuple(r["pair"]): r["p"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        if set(P) - set(got):
            sys.exit(f"{name}: thiếu {len(set(P) - set(got))} cặp train, không tính")
        S[name] = np.asarray([got[p] for p in P])
print("đã có điểm:", list(S))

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

print("Khi đứng riêng, macro-F1 ba lớp AR / DE (mô tả):")
for n, v in S.items():
    print(f"  {n:<6} {T.macro(y[ar], v[ar].argmax(1)):.4f} / {T.macro(y[~ar], v[~ar].argmax(1)):.4f}")
nli = np.stack([get(f"nliFT_full_{t}") for t in "SRN"], 1)
has = ~np.isnan(nli).any(1)
for n, v in ({"nliFT": nli} | ({"dlft": S["dlft"]} if "dlft" in S else {})).items():
    print(f"  {n:<6} {T.macro(y[ar & has], v[ar & has].argmax(1)):.4f} / {T.macro(y[~ar & has], v[~ar & has].argmax(1)):.4f} trên {has.sum()} cặp có nliFT")


def stack(names, fold, rank):
    M, out = np.stack([*base, np.log1p(rank), ar.astype(float), *(c for n in names for c in five(*S[n].T))], 1), np.zeros(len(y), int)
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
    top = rank <= 10

    def evaluate(names):
        pred = np.where(top, stack(names, fold, rank), 2)  # cặp ngoài top 10 tính là NEI
        e = np.asarray([T.macro(y[m], pred[m]) for m in (ar, ~ar)])
        right = " · ".join(f"{n} " + "/".join(f"{(pred[m & top & (y == k)] == k).mean():.3f}" for k in range(3)) for n, m in (("AR", ar), ("DE", ~ar)))
        print(f"[{ranking}] stack {'+'.join(names):<10} T2 e2e AR {e[0]:.4f} DE {e[1]:.4f} TB {e.mean():.4f} | gán đúng S/R/NEI trong top 10: {right}")
        return pred, e, boot(pred)

    b, e0, d0 = evaluate(("q9c",))
    if ranking == "mt2":
        ok = np.abs(e0 - ANCHOR).max() < 6e-5
        print(f"MỐC stack q9c trên mt2: {'KHỚP' if ok else 'LỆCH, dừng'} {ANCHOR}")
        if not ok:
            sys.exit(1)
        continue
    for names, main in COMPARE:
        if not set(names) <= set(S):
            continue
        a, e, draws = evaluate(names)
        delta, diff, tail = e - e0, draws - d0, (100 - LEVEL) / 2
        ci = {n: np.percentile(x, [tail, 100 - tail]) for n, x in (("AR", diff[:, 0]), ("DE", diff[:, 1]), ("TB", diff.mean(1)))}
        text = " · ".join(f"{n} {v:+.4f} [{ci[n][0]:+.4f}, {ci[n][1]:+.4f}]" for n, v in zip(("AR", "DE", "TB"), (*delta, delta.mean())))
        verdict = f"  >>> {'ĐẠT' if ci['TB'][0] > 0 and delta.min() >= -MAX_DROP else 'KHÔNG ĐẠT'}" if main else "  (mô tả)"
        print(f"    Δ so với q9c, CI {LEVEL}%: {text}{verdict}")
        print(f"    đổi nhãn {(a != b).sum()}/{top.sum()} cặp top 10: thành đúng {((a != b) & (a == y)).sum()}, thành sai {((a != b) & (b == y)).sum()}, sai kiểu khác {((a != b) & (a != y) & (b != y)).sum()}")
