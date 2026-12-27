"""KC4, cổng: hỏi riêng "abstract đủ để kết luận chưa" bằng Qwen3.5-9B, hai thứ tự đáp án. Đăng ký trước: PROGRESS.md, 2026-12-27.
    py -3.14 scripts/llm_gate/t2_suf.py check     chấm lại 40 cặp q9c, in prompt mới và thử 40 cặp
    py -3.14 scripts/llm_gate/t2_suf.py run       chấm sufY, sufN trên cặp có nhãn trong top 10 của final_full (ghi dần, chạy lại thì tiếp tục)
    py -3.14 scripts/llm_gate/t2_suf.py score     cổng AUC và các phép mô tả
check và run cần llama-server ở T.PORT (scripts/llm_gate/t2_suf.sh)."""
import hashlib
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import t2_local as T
from t2_local import ROOT, json, pl

RUN = "cc27-v5.12.0-E4-20261226T210230152232Z"
YES = "Yes: the abstract reports a finding that is enough to conclude that this exact claim is true, or enough to conclude that it is false.\n"
NO = "No: the abstract does not report enough to conclude whether this exact claim is true or false, even if it is about the same topic.\n"
OPEN = "Decide whether the scientific abstract reports enough evidence to reach a verdict on the claim, in either direction."


def prompt(name):
    if name == "q9c":
        return T.PROMPT
    head, options = T.PROMPT.split("Options:\n")
    old = "Decide whether the scientific abstract provides evidence for or against the claim."
    assert head.count(old) == 1 and options.endswith("Answer with a single letter: A, B or C.")
    a, b = (YES, NO) if name == "sufY" else (NO, YES)
    return head.replace(old, OPEN) + f"Options:\nA. {a}B. {b}\nAnswer with a single letter: A or B."


def top10():
    """Cặp có nhãn trong top 10 OOF của final_full, cùng fold và nhãn gold."""
    t = pl.read_parquet(ROOT / f"outputs/submissions-{RUN}/oof_gold-{RUN}.parquet").filter((pl.col("experiment") == "final_full") & (pl.col("rank") <= 10))
    t = t.sort("lang", "claim_id", "abstract_id")
    return [(a, b, int(c)) for a, b, c in t.select("lang", "claim_id", "abstract_id").rows()], t["gold"].to_list(), t["fold"].to_numpy()


def load(name):
    return {tuple(r["pair"]): r for r in map(json.loads, (T.OUT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines())}


def rate(head, tail, doc, letters):
    r = T.post("/completion", {"prompt": head + doc + tail, "n_predict": 1, "temperature": 0, "n_probs": T.TOP, "cache_prompt": True})
    top = r["completion_probabilities"][0]["top_logprobs"]
    found = {t["token"]: t["logprob"] for t in top if t["token"] in letters}
    floor = min(t["logprob"] for t in top)
    p = [math.exp(found.get(a, floor)) for a in letters]
    return {"p": [x / sum(p) for x in p], "mass": sum(map(math.exp, found.values())), "found": len(found)}


def grade(name, todo, out, show=False):
    T.model_check("q9c")
    path, t0, n = T.OUT / f"{out}.jsonl", time.time(), 0
    done = {tuple(json.loads(x)["pair"]) for x in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    orig, en = T.texts("q9c")
    docs = dict(pl.scan_parquet(T.SHARED / "corpus.parquet").select("abstract_id", "document").filter(pl.col("abstract_id").is_in(sorted({p[2] for p in todo}))).collect().rows())
    by_claim = {}
    for p in todo:
        if p not in done:
            by_claim.setdefault(p[:2], []).append(p)

    def claim(key):
        room = T.LENGTH - sum(len(T.tokens(x)) for x in T.make_prompt(key, orig, en))  # abstract cắt đúng như q9c
        parts = T.make_prompt(key, orig, en, prompt(name))
        head, tail = map(T.tokens, parts)
        assert room >= 64 and len(head) + len(tail) + room < 1280
        return parts, [(p, rate(head, tail, T.tokens(docs[p[2]])[:room], "ABC" if name == "q9c" else "AB")) for p in by_claim[key]]

    with ThreadPoolExecutor(T.WORKERS) as pool, path.open("a", encoding="utf-8") as f:
        for parts, got in pool.map(claim, by_claim):
            for p, r in got:
                f.write(json.dumps({"pair": p, **r}) + "\n")
            f.flush()
            n += len(got)
    if show:
        print(f"--- {name}, sha256 mẫu prompt {hashlib.sha256(prompt(name).encode()).hexdigest()}\n{parts[0]}<ABSTRACT>{parts[1]}|<hết>")
    print(f"{out}: {n} cặp mới, {n / (time.time() - t0):.1f} cặp/s")


def valid(name):
    rows = load(name).values()
    bad = sum(r["found"] < 2 or r["mass"] < .5 for r in rows)
    print(f"{name}: {len(rows)} cặp, thiếu A/B hoặc khối lượng < 0,5: {bad} ({bad / len(rows):.2%}), khối lượng thấp nhất {min(r['mass'] for r in rows):.3f}")
    return bad <= .01 * len(rows)


def check():
    P = top10()[0]
    some = P[:20] + P[-20:]
    for name in ("q9c", "sufY", "sufN"):
        (T.OUT / f"suf_check_{name}.jsonl").unlink(missing_ok=True)
        grade(name, some, f"suf_check_{name}", show=name != "q9c")
    old, new = load("q9c"), load("suf_check_q9c")
    gap = max(np.abs(np.subtract(old[p]["p"], new[p]["p"])).max() for p in some)
    ok = gap <= .05 and all([valid("suf_check_sufY"), valid("suf_check_sufN")])
    print(f"chấm lại q9c, lệch tối đa {gap:.4f} (cần ≤ 0,05) >>> {'HỢP LỆ' if ok else 'KHÔNG HỢP LỆ, dừng'}")
    sys.exit(not ok)


def run():
    for name in ("sufY", "sufN"):
        grade(name, top10()[0], name)


def score():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    P, gold, fold = top10()
    y, ar = np.asarray([T.LABELS.index(g) for g in gold]), np.asarray([p[0] == "ar" for p in P])
    if not all([valid("sufY"), valid("sufN")]):
        sys.exit("KHÔNG HỢP LỆ")
    raw = {n: load(n) for n in ("sufY", "sufN", "q9c", "q9p")}
    if set(raw["sufY"]) != set(P) or set(raw["sufN"]) != set(P):
        sys.exit("Chưa chấm đủ cặp")
    pr = {n: np.asarray([v[p]["p"] for p in P]) for n, v in raw.items()}
    logit = lambda a, b: np.log(a + 1e-9) - np.log(b + 1e-9)  # noqa: E731
    s = {"sufY": logit(pr["sufY"][:, 0], pr["sufY"][:, 1]), "sufN": logit(pr["sufN"][:, 1], pr["sufN"][:, 0])}
    s["t2_suf"] = (s["sufY"] + s["sufN"]) / 2
    s["q9c"] = logit(1 - pr["q9c"][:, 2], pr["q9c"][:, 2])
    both = np.exp((np.log(pr["q9c"] + 1e-9) + np.log(pr["q9p"] + 1e-9)) / 2)  # như q9sym của t2_dec
    both /= both.sum(1, keepdims=True)
    s["q9c+q9p"] = logit(1 - both[:, 2], both[:, 2])
    S, R, N = pr["q9c"].T
    five = np.stack([S, R, N, np.log(S + 1e-6) - np.log(R + 1e-6), 1 - N, ar], 1)
    for name, M in (("LR q9c", five), ("LR q9c + t2_suf", np.c_[five, s["t2_suf"]])):
        s[name] = np.zeros(len(y))
        for f in np.unique(fold):
            fit = fold != f
            mu, sd = M[fit].mean(0), M[fit].std(0)
            s[name][~fit] = LogisticRegression(C=.5, max_iter=3000, class_weight="balanced").fit((M[fit] - mu) / sd, y[fit] < 2).decision_function((M[~fit] - mu) / sd)

    ids, cid = np.unique([p[1] for p in P], return_inverse=True)
    W = np.vstack([np.ones(len(ids)), np.random.default_rng(27).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 10000)])

    def auc(v, pos=(0, 1)):
        """(10001, 2): AUC của AR và DE; dòng 0 là mẫu gốc."""
        out = []
        for m in (ar, ~ar):
            a, b = np.flatnonzero(m & np.isin(y, pos)), np.flatnonzero(m & (y == 2))
            K = (v[a, None] > v[None, b]) + .5 * (v[a, None] == v[None, b])
            C = np.zeros((len(ids), len(ids)))
            np.add.at(C, (cid[a][:, None], cid[b][None]), K)      # gộp theo claim để nhân nhanh
            na, nb = W @ np.bincount(cid[a], minlength=len(ids)), W @ np.bincount(cid[b], minlength=len(ids))
            out.append(((W @ C) * W).sum(1) / (na * nb))
            assert abs(out[-1][0] - roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[v[a], v[b]])) < 1e-9
        return np.stack(out, 1)

    def show(name, d):
        cell = [(n, x[0], *np.percentile(x[1:], [2.5, 97.5])) for n, x in (("AR", d[:, 0]), ("DE", d[:, 1]), ("TB", d.mean(1)))]
        print(f"{name}: " + " · ".join(f"{n} {v:+.4f} [{lo:+.4f}, {hi:+.4f}]" for n, v, lo, hi in cell))
        return cell[2][2]

    print(f"{len(P)} cặp, {len(ids)} claim; S/R/NEI AR {np.bincount(y[ar])} DE {np.bincount(y[~ar])}")
    A = {n: auc(v) for n, v in s.items()}
    for n, a in A.items():
        print(f"AUC S/R với NEI {n:<16} AR {a[0, 0]:.4f} DE {a[0, 1]:.4f} TB {a[0].mean():.4f}")
    for n in ("sufY", "sufN", "t2_suf", "q9c"):
        print(f"tỷ lệ trả lời đủ (log-odds > 0) {n}: gold S {(s[n][y == 0] > 0).mean():.3f} R {(s[n][y == 1] > 0).mean():.3f} NEI {(s[n][y == 2] > 0).mean():.3f}")
    print(f"sufY và sufN cùng đáp án {((s['sufY'] > 0) == (s['sufN'] > 0)).mean():.3f}; Spearman t2_suf với q9c {np.corrcoef(s['t2_suf'].argsort().argsort(), s['q9c'].argsort().argsort())[0, 1]:.3f}")
    low = show("CHÍNH Δ AUC t2_suf − q9c, CI 95%", A["t2_suf"] - A["q9c"])
    print(f"CỔNG t2_suf: {'QUA' if low > 0 else 'KHÔNG QUA'}")
    show("mô tả · t2_suf − (q9c+q9p)", A["t2_suf"] - A["q9c+q9p"])
    show("mô tả · LR q9c + t2_suf − LR q9c", A["LR q9c + t2_suf"] - A["LR q9c"])
    for name, pos in (("S", (0,)), ("R", (1,))):
        show(f"mô tả · {name} với NEI, t2_suf − q9c", auc(s["t2_suf"], pos) - auc(s["q9c"], pos))


if __name__ == "__main__":
    {"check": check, "run": run, "score": score}[sys.argv[1]]()
