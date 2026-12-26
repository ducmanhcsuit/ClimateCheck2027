"""opt_order: thiên lệch vị trí đáp án của LLM ở Task 2, đủ 6 hoán vị, ba mô hình. Đăng ký trước: PROGRESS.md, 2026-12-26.
    py -3.14 scripts/llm_gate/opt_order.py run <4|9|L> [số cặp thử]    chấm các thứ tự còn thiếu (ghi dần, chạy lại thì tiếp tục)
    py -3.14 scripts/llm_gate/opt_order.py score"""
import sys
from itertools import permutations

import numpy as np

import t2_local as T
from t2_local import json
from t2_dec import OLD, OPT

TEXT = {"S": OPT["A"], "R": OPT["B"], "N": OPT["C"]}
ORDERS = ["".join(p) for p in permutations("SRN")]
DONE = {("4", "SRN"): "q4c", ("9", "SRN"): "q9c", ("9", "NRS"): "q9p"}         # đã chấm đủ 6.046 cặp trước đăng ký này
MODEL = {"4": T.MODEL_OF["q4c"], "9": T.MODEL_OF["q9c"], "L": "Meta-Llama-3.1-8B-Instruct-Q4_K_M"}


def prompt(order):
    return T.PROMPT.replace(OLD, "".join(f"{k}. {TEXT[o]}" for k, o in zip("ABC", order)))


def sample():
    P, y = T.pairs()
    claims = sorted({p[1] for p in P})
    keep = set(np.random.default_rng(27).permutation(claims)[:len(claims) // 2].tolist())
    at = [i for i, p in enumerate(P) if p[1] in keep]
    return [P[i] for i in at], [y[i] for i in at]


def run(size, limit=0):
    make, rate, texts, half = T.make_prompt, T.rate, T.texts, sample()
    T.pairs, T.texts = lambda: half, lambda name: texts("q9c")
    for order in ORDERS:
        if (size, order) in DONE:
            continue
        name = f"o{size}_{order}"
        T.MODEL_OF[name] = MODEL[size]
        T.make_prompt = lambda key, orig, en, order=order: make(key, orig, en, prompt(order))

        def by_label(*a, order=order):                            # ghi theo thứ tự S, R, NEI như mọi tệp khác
            p, mass, k = rate(*a)
            return [p[order.index(o)] for o in "SRN"], mass, k
        T.rate = by_label
        T.run(name, int(limit))


def score():
    P, y = sample()
    y, ar = np.asarray(y), np.asarray([p[0] == "ar" for p in P])
    ids = {c: i for i, c in enumerate(sorted({p[1] for p in P}))}
    cid, n = np.asarray([ids[p[1]] for p in P]), len(ids)
    W = np.random.default_rng(27).multinomial(n, np.full(n, 1 / n), 10000)
    print(f"{n} claim, {len(P)} cặp (AR {ar.sum()}, DE {(~ar).sum()})")

    def f1(pred):                                                 # (10001,) macro-F1 TB; dòng 0 là mẫu gốc
        out = []
        for m in (ar, ~ar):
            C = np.zeros((n, 9))
            np.add.at(C, (cid[m], y[m] * 3 + pred[m]), 1)
            cm = (np.vstack([np.ones(n, int), W]) @ C).reshape(-1, 3, 3)
            out.append((2 * np.einsum("bii->bi", cm) / np.maximum(1, cm.sum(1) + cm.sum(2))).mean(1))
        return out

    def mean(v):                                                  # (10001,) trung bình theo cặp, rồi TB hai ngôn ngữ
        U, out = np.vstack([np.ones(n, int), W]), []
        for m in (ar, ~ar):
            out.append(U @ np.bincount(cid[m], v[m], n) / (U @ np.bincount(cid[m], minlength=n)))
        return out

    def show(name, parts):
        cell = [f"{l} {v[0]:+.4f} [{np.percentile(v[1:], 1.25):+.4f}, {np.percentile(v[1:], 98.75):+.4f}]" for l, v in zip(("AR", "DE", "TB"), (*parts, sum(parts) / 2))]
        print(f"{name}, CI 97,5%: " + "  ".join(cell))
    tb = {}
    for size in MODEL:
        if not all((T.OUT / f"{DONE.get((size, o), f'o{size}_{o}')}.jsonl").exists() for o in ORDERS):
            continue
        L = {}
        for o in ORDERS:
            name = DONE.get((size, o), f"o{size}_{o}")
            got = {tuple(r["pair"]): r["p"] for r in map(json.loads, (T.OUT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines())}
            L[o] = np.asarray([got[p] for p in P])
        pred = {o: p.argmax(1) for o, p in L.items()}
        F = {o: f1(p) for o, p in pred.items()}
        tb[size] = {o: (F[o][0][0] + F[o][1][0]) / 2 for o in ORDERS}
        print(f"\n== {MODEL[size]}")
        pos = {o: np.asarray([o.index(x) for x in "SRN"])[pred[o]] for o in ORDERS}
        for o in ORDERS:
            print(f"{o}  macro-F1 AR {F[o][0][0]:.4f} DE {F[o][1][0]:.4f} TB {tb[size][o]:.4f} | đoán S/R/N {np.round(np.bincount(pred[o], minlength=3) / len(y), 3)} | vị trí A/B/C {np.round(np.bincount(pos[o], minlength=3) / len(y), 3)}")
        print(f"TB 6 thứ tự, chọn vị trí A/B/C: {np.round(np.mean([np.bincount(pos[o], minlength=3) / len(y) for o in ORDERS], 0), 3)}; khoảng macro-F1 TB {max(tb[size].values()) - min(tb[size].values()):.4f}")
        print(f"cùng một nhãn ở cả 6 thứ tự: {np.mean([len(set(x)) == 1 for x in zip(*pred.values())]):.3f}")
        show("O1 vị trí C − A", mean(np.mean([(pos[o] == 2) * 1. - (pos[o] == 0) for o in ORDERS], 0)))
        both = f1(np.mean([np.log(p + 1e-9) for p in L.values()], 0).argmax(1))
        print(f"gộp 6 thứ tự: macro-F1 AR {both[0][0]:.4f} DE {both[1][0]:.4f}")
        show("O2 gộp − trung bình thứ tự đơn", [both[i] - np.mean([F[o][i] for o in ORDERS], 0) for i in (0, 1)])
    print(f"\n9B hơn 4B ở {sum(tb['9'][o] > tb['4'][o] for o in ORDERS)}/6 thứ tự; 4B tốt nhất {max(tb['4'].values()):.4f}, 9B kém nhất {min(tb['9'].values()):.4f}")


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]](*sys.argv[2:])
