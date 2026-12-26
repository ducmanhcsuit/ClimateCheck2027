"""t2_dec và q9p: stack Task 2 theo metric e2e, và đảo thứ tự đáp án. Đăng ký trước: PROGRESS.md, 2026-12-26.
    py -3.14 scripts/llm_gate/t2_dec.py run [số cặp thử]     chấm q9p (cần llama-server Qwen3.5-9B; ghi dần, chạy lại thì tiếp tục)
    py -3.14 scripts/llm_gate/t2_dec.py score                D1, D2, và D3 nếu đã chấm đủ q9p"""
import itertools
import sys

import numpy as np

import t2_local as T
from t2_local import ROOT, json, pl

OPT = {"A": "Supports: the abstract provides evidence that the claim is true.\n",
       "B": "Refutes: the abstract provides evidence that the claim is false.\n",
       "C": "Not enough information: the abstract does not provide enough evidence to support or refute the claim.\n"}
OLD = "".join(f"{k}. {v}" for k, v in OPT.items())
assert T.PROMPT.count(OLD) == 1
PROMPT_P = T.PROMPT.replace(OLD, f"A. {OPT['C']}B. {OPT['B']}C. {OPT['A']}")


def run(limit=0):
    make, rate = T.make_prompt, T.rate
    T.MODEL_OF["q9p"] = T.MODEL_OF["q9c"]
    texts = T.texts
    T.texts = lambda name: texts("q9c")
    T.make_prompt = lambda key, orig, en: make(key, orig, en, PROMPT_P)
    T.rate = lambda *a: (lambda p, mass, k: (p[::-1], mass, k))(*rate(*a))      # ghi theo thứ tự S, R, NEI như mọi tệp khác
    T.run("q9p", int(limit))


def score():
    from sklearn.linear_model import LogisticRegression
    sys.path.insert(0, str(ROOT / "outputs/ceiling/retrans"))
    from common import Data
    P, y = T.pairs()
    y, ar = np.asarray(y), np.asarray([p[0] == "ar" for p in P])

    def read(name):
        got = {tuple(r["pair"]): r["p"] for r in map(json.loads, (T.OUT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines())}
        return np.asarray([got[p] for p in P]) if set(got) >= set(P) else None
    llm = {"q9c": read("q9c")}
    if (T.OUT / "q9p.jsonl").exists() and (q := read("q9p")) is not None:
        g = np.exp((np.log(llm["q9c"] + 1e-9) + np.log(q + 1e-9)) / 2)
        llm |= {"q9p": q, "q9sym": g / g.sum(1, keepdims=True)}
        print(f"q9p và q9c cùng đáp án ở {(q.argmax(1) == llm['q9c'].argmax(1)).mean():.3f} số cặp")
    folder = next((ROOT / "outputs").glob("submissions-cc27-v5.6.0-E4-*"))
    gold = {(a, b, int(c)): (f, r) for a, b, c, f, r in pl.read_parquet(next(folder.glob("oof_gold-*.parquet"))).filter(pl.col("experiment") == "mt2")
            .select("lang", "claim_id", "abstract_id", "fold", "rank").rows()}
    fold, rank = np.asarray([gold[p][0] for p in P]), np.asarray([gold[p][1] or 1000 for p in P])
    top = rank <= 10
    # Ma trận feature: chép đúng từ t2_local.score; dòng đối chiếu bên dưới phải ra 0.5402 / 0.5477.
    d = Data()
    row = {(*d.keys[g], int(a)): i for i, (g, a) in enumerate(zip(d.g, d.docs)) if d.y[i]}
    at = np.asarray([row.get(p, -1) for p in P])
    get = lambda c: np.where(at >= 0, np.asarray(d.X[:, d.at[c]])[at], np.nan)  # noqa: E731
    five = lambda S, R, N: [S, R, N, np.log(S + 1e-6) - np.log(R + 1e-6), 1 - N]  # noqa: E731
    base = [c for v in ("nli0", "nliFT") for part in ("full", "win") for c in five(*(get(f"{v}_{part}_{t}") for t in "SRN"))]
    base += [get(c) for c in ("qwen4_orig", "bgeft_en", "bgeft_orig", "bge0_en", "minilm_en")] + [np.log1p(rank), ar.astype(float)]

    def proba(M, fit, held):
        miss = np.isnan(M)
        fill = np.nan_to_num(np.nanmedian(M[fit], axis=0))
        Z = np.where(miss, fill, M)
        sd = Z[fit].std(0)
        sd[sd == 0] = 1
        Z = np.hstack([(Z - Z[fit].mean(0)) / sd, miss[:, miss[fit].any(0)].astype(float)])
        return LogisticRegression(C=.5, max_iter=3000, class_weight="balanced", random_state=27).fit(Z[fit], y[fit]).predict_proba(Z[held])

    def e2e(pred, m):
        return np.mean([T.macro(y[m & k], np.where(top, pred, 2)[m & k]) for k in (ar, ~ar)])
    grid = sorted(itertools.product(np.arange(-1.5, 1.51, .25), repeat=2), key=lambda b: (abs(b[0]) + abs(b[1]), b))

    def stack(name, only_top=False, bias=False):
        M, out, used = np.stack(base + five(*llm[name].T), 1), np.zeros(len(y), int), top if only_top else np.ones(len(y), bool)
        for f in range(5):
            held, off = fold == f, np.zeros(3)
            if bias:
                inner = np.zeros((len(y), 3))
                for h in set(range(5)) - {f}:
                    inner[fold == h] = np.log(proba(M, used & ~held & (fold != h), fold == h) + 1e-12)
                off[:2] = max(grid, key=lambda b: round(e2e((inner + [*b, 0]).argmax(1), ~held), 10))   # max giữ phần tử đầu, tức độ lệch nhỏ nhất
                print(f"  {name}, fold {f}: độ lệch S {off[0]:+.2f}, R {off[1]:+.2f}")
            out[held] = (np.log(proba(M, used & ~held, held) + 1e-12) + off).argmax(1)
        return out
    A = {"q9c": stack("q9c"), "D1 bias": stack("q9c", bias=True), "D2 top10": stack("q9c", only_top=True)}
    if "q9sym" in llm:
        A |= {"q9p": stack("q9p"), "D3 q9sym": stack("q9sym")}
    ids = {c: i for i, c in enumerate(sorted({p[1] for p in P}))}
    cid = np.asarray([ids[p[1]] for p in P])
    W = np.random.default_rng(27).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 10000)

    def boot(pred):
        res = []
        for m in (ar, ~ar):
            C = np.zeros((len(ids), 9))
            np.add.at(C, (cid[m], y[m] * 3 + pred[m]), 1)
            cm = (W @ C).reshape(-1, 3, 3)
            res.append((2 * np.einsum("bii->bi", cm) / np.maximum(1, cm.sum(1) + cm.sum(2))).mean(1))
        return np.stack(res, 1)
    S = {}
    for n, p in A.items():
        q = np.where(top, p, 2)
        S[n] = np.asarray([T.macro(y[m], q[m]) for m in (ar, ~ar)]), boot(q)
        acc = " / ".join(f"{(p[top & (y == k)] == k).mean():.3f}" for k in range(3))
        print(f"stack {n:<9} e2e AR {S[n][0][0]:.4f} DE {S[n][0][1]:.4f} TB {S[n][0].mean():.4f} | trong top 10 gán đúng S/R/NEI {acc}")
    assert np.allclose(S["q9c"][0], (.5402, .5477), atol=6e-5), "mốc không khớp t2_local.score"
    for n in S:
        if n[0] == "D":
            v, w = S[n][0] - S["q9c"][0], S[n][1] - S["q9c"][1]
            ci = [np.percentile(x, [100 * .05 / 6, 100 - 100 * .05 / 6]) for x in (w[:, 0], w[:, 1], w.mean(1))]
            print(f"{n} − q9c, CI 98,3%: " + "  ".join(f"{l} {x:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]" for l, x, c in zip(("AR", "DE", "TB"), (*v, v.mean()), ci))
                  + f"  >>> {'ĐẠT' if ci[2][0] > 0 and v.min() >= -.003 else 'KHÔNG ĐẠT'}")


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]](*sys.argv[2:])
