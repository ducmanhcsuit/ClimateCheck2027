"""V50 `icl`: gán nhãn Task 2 có 6 ví dụ train gần nghĩa. Đăng ký trước: PROGRESS.md, 2027-01-01. Cần llama-server ở cổng của t2_local (xem t2_icl.sh).
    python scripts/llm_gate/t2_icl.py run [số cặp]     python scripts/llm_gate/t2_icl.py score"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "rerank_trial")]
import t2_local as T  # noqa: E402

HEAD_TOKENS, TAIL_TOKENS, PER_CLASS, SEED, SLOT_TOKENS = 40, 120, 2, 27, 2816
OUT = T.OUT / "icl9.jsonl"
INTRO = "Here are examples labelled by the annotators of this dataset. Follow the same standard.\n\n"
ONE = "Example {n}\nClaim: {claim}\nAbstract: {abstract}\nAnswer: {answer}\n\n"


def folds():
    t = np.load(T.ROOT / "outputs/stage2/table.npz")
    return dict(zip(t["claim"].tolist(), t["fold"].tolist()))


def inside_pairs():
    from t2_claude_pilot import stack
    key, y, _, inside, _ = stack()
    return [k for k, i in zip(key, inside) if i], [int(v) for v, i in zip(y, inside) if i]


def examples(targets, english, fold_of):
    """{claim đích: [(cặp, nhãn)]}: mỗi lớp 2 cặp, từ claim train gần nhất khác fold. fold_of trả về -1 cho claim test."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    gold = {}
    for (lang, q, d), label in zip(*T.pairs()):
        if lang == "de":
            gold.setdefault(q, {}).setdefault(label, []).append(d)
    source, out = sorted(gold), {}
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english").fit([english["de", q] for q in source])
    S = vec.transform([english["de", q] for q in source])
    for q in targets:
        sim, got = (S @ vec.transform([english["de", q]]).T).toarray().ravel(), []
        near = [source[j] for j in np.argsort(-sim, kind="stable") if source[j] != q and fold_of[source[j]] != fold_of.get(q, -1)]
        for label in range(3):
            got += [(("de", c, min(gold[c][label])), label) for c in near if label in gold[c]][:PER_CLASS]
        order = np.random.default_rng([SEED, int(q.split("_")[1])]).permutation(len(got))
        out[q] = [got[j] for j in order]
    return out


def shorten(ids):
    return ids if len(ids) <= HEAD_TOKENS + TAIL_TOKENS else ids[:HEAD_TOKENS] + ids[-TAIL_TOKENS:]


def run(limit=0):
    T.model_check("q9c")
    todo, (orig, en) = inside_pairs()[0], T.texts("q9c")
    todo = todo[:limit] if limit else todo
    done = {tuple(json.loads(x)["pair"]) for x in OUT.read_text(encoding="utf-8").splitlines()} if OUT.exists() else set()
    groups = {}
    for p in todo:
        if p not in done:
            groups.setdefault(p[1], []).append(p)
    chosen = examples(list(groups), en, folds())
    want = {p[2] for p in todo} | {k[2] for v in chosen.values() for k, _ in v}
    docs = dict(pl.scan_parquet(T.SHARED / "corpus.parquet").select("abstract_id", "document").filter(pl.col("abstract_id").is_in(sorted(want))).collect().rows())

    def claim(q):
        plain = T.make_prompt(("de", q), orig, en)
        room = T.LENGTH - sum(len(T.tokens(x)) for x in plain)   # abstract đang chấm được cắt đúng như q9c
        block = [T.tokens(INTRO)]
        for n, (k, label) in enumerate(chosen[q], 1):
            a, b = ONE.format(n=n, claim=en["de", k[1]], abstract=T.SLOT, answer="ABC"[label]).split(T.SLOT)
            block += [T.tokens(a), shorten(T.tokens(docs[k[2]])), T.tokens(b)]
        before, after = plain[0].split("Decide whether the scientific abstract")
        head = T.tokens(before) + sum(block, []) + T.tokens("Decide whether the scientific abstract" + after)
        tail = T.tokens(plain[1])
        if len(head) + len(tail) + room >= SLOT_TOKENS:
            raise ValueError(f"{q}: prompt quá dài")
        return [(p, *T.rate(head, tail, docs[p[2]], room)) for p in groups[q]]

    n, t0 = 0, time.time()
    with ThreadPoolExecutor(T.WORKERS) as pool, OUT.open("a", encoding="utf-8") as f:
        for got in pool.map(claim, groups):
            f.writelines(json.dumps({"pair": p, "p": prob, "mass": mass, "found": k}) + "\n" for p, prob, mass, k in got)
            f.flush()
            n += len(got)
    print(f"icl9: {n} cặp mới, {n / (time.time() - t0):.2f} cặp/s", flush=True)


def score():
    from ar_from_de import macro_f1
    from sklearn.linear_model import LogisticRegression
    from t2_claude_pilot import RUNS
    from t2_dl4 import read
    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines()]
    key, y = inside_pairs()
    y, icl, q9 = np.array(y), {tuple(r["pair"]): np.array(r["p"]) for r in rows}, read(T.OUT / "q9c.jsonl")
    if set(icl) != set(key):
        raise ValueError(f"mới có {len(icl)}/{len(key)} cặp")
    missing = sum(r["found"] < 3 for r in rows)
    print(f"HỢP LỆ: {'ĐẠT' if missing <= .01 * len(rows) else 'KHÔNG ĐẠT'}, thiếu đáp án {missing}/{len(rows)}")
    q27, runs, fo = read(T.OUT / "q27c.jsonl"), [read(T.ROOT / p) for p in RUNS], folds()
    log = lambda v: np.log(np.clip(v / v.sum(), 1e-5, 1))  # noqa: E731
    part = {"q9c": np.stack([log(q9[k]) for k in key]), "icl9": np.stack([log(icl[k]) for k in key]), "q27c": np.stack([log(q27[k]) for k in key]),
            "dl4": np.stack([log(np.mean([r[k] for r in runs], 0)[:3]) for k in key])}
    fold, claims = np.array([fo[k[1]] for k in key]), sorted({k[1] for k in key})
    cid = np.array([claims.index(k[1]) for k in key])
    W = np.random.default_rng(SEED).multinomial(len(claims), np.full(len(claims), 1 / len(claims)), size=5000).astype(float)

    def table(names):
        X, p = np.hstack([part[n] for n in names]), np.zeros(len(y), int)
        for f in range(5):
            p[fold == f] = LogisticRegression(C=.1, max_iter=2000, class_weight="balanced").fit(X[fold != f], y[fold != f]).predict(X[fold == f])
        z = np.zeros((len(claims), 3, 3))
        np.add.at(z, (cid, y, p), 1)
        return z

    raw = lambda n: macro_f1(np.bincount(y * 3 + part[n].argmax(1), minlength=9).reshape(3, 3))  # noqa: E731
    print("chưa hiệu chỉnh:", {n: round(float(raw(n)), 4) for n in part})
    full, cm = {}, {n: table(v) for n, v in {"q9c": ["q9c"], "icl9": ["icl9"], "q27c+dl4": ["q27c", "dl4"], "q27c+dl4+icl9": ["q27c", "dl4", "icl9"], "q27c+dl4+q9c": ["q27c", "dl4", "q9c"]}.items()}
    for n, z in cm.items():
        full[n] = float(macro_f1(z.sum(0)))
        print(f"{n:16s} macro-F1 trong top 10: {full[n]:.4f}")
    f = lambda z: macro_f1(np.einsum("bc,cij->bij", W, z))  # noqa: E731
    for a, b in (("icl9", "q9c"), ("q27c+dl4+icl9", "q27c+dl4"), ("q27c+dl4+icl9", "q27c+dl4+q9c")):
        lo, hi = np.quantile(f(cm[a]) - f(cm[b]), [.025, .975])
        print(f"{a} − {b}: {full[a] - full[b]:+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    run(int(sys.argv[2]) if len(sys.argv) > 2 else 0) if sys.argv[1] == "run" else score()
