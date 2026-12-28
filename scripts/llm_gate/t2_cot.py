"""KC5: Qwen3.5-9B viết lý do ngắn rồi mới đọc xác suất nhãn, so với q9c. Đăng ký trước: PROGRESS.md, 2026-12-28.
    py -3.14 scripts/llm_gate/t2_cot.py check     chấm lại 40 cặp q9c, chấm cot 50 cặp đầu để đo tốc độ
    py -3.14 scripts/llm_gate/t2_cot.py run       chấm đủ 400 cặp (ghi dần, chạy lại thì tiếp tục)
    py -3.14 scripts/llm_gate/t2_cot.py score     phép so chính và các phép mô tả
check và run cần llama-server ở T.PORT (scripts/llm_gate/t2_cot.sh)."""
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import t2_local as T
import t2_suf as S
from t2_local import json, pl

LAST = "Answer with a single letter: A, B or C."
WRITE = ("Before answering, write at most three short sentences: what the abstract reports about this exact claim, "
         "and whether that is enough to decide. Do not give the letter yet.")
REASON, MAX_NEW, SPLIT = "<<<REASON_SLOT>>>", 150, {"Supports": 50, "Refutes": 50, "Not Enough Information": 100}
assert T.PROMPT.count(LAST) == 1 and T.PROMPT.endswith(LAST)


def sample():
    """400 cặp, thứ tự xáo để 50 cặp đầu có đủ hai ngôn ngữ và ba nhãn."""
    P, gold, _ = S.top10()
    rng, out = random.Random(27), []
    for lang in T.LANG:
        for label, n in SPLIT.items():
            out += [(p, label) for p in rng.sample([p for p, g in zip(P, gold) if p[0] == lang and g == label], n)]
    rng.shuffle(out)
    return out


def grade(todo):
    T.model_check("q9c")
    path, t0 = T.OUT / "cot.jsonl", time.time()
    done = {tuple(json.loads(x)["pair"]) for x in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    todo = [p for p in todo if p not in done]
    orig, en = T.texts("q9c")
    docs = dict(pl.scan_parquet(T.SHARED / "corpus.parquet").select("abstract_id", "document").filter(pl.col("abstract_id").is_in(sorted({p[2] for p in todo}))).collect().rows())

    def one(p):
        key = p[:2]
        room = T.LENGTH - sum(len(T.tokens(x)) for x in T.make_prompt(key, orig, en))      # abstract cắt đúng như q9c
        user = T.PROMPT.replace(LAST, WRITE).format(lang=T.LANG[key[0]], claim=orig[key], english=en[key], abstract=T.SLOT)
        chat = [{"role": "system", "content": T.SYSTEM}, {"role": "user", "content": user}]
        ask = lambda messages: T.post("/apply-template", {"messages": messages, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]  # noqa: E731
        doc = T.tokens(docs[p[2]])[:room]
        head, tail = map(T.tokens, ask(chat).split(T.SLOT))
        got = T.post("/completion", {"prompt": head + doc + tail, "n_predict": MAX_NEW, "temperature": 0, "cache_prompt": True})
        text = got["content"].strip()
        full = ask([*chat, {"role": "assistant", "content": REASON}, {"role": "user", "content": LAST}])
        head2, rest = full.split(T.SLOT)
        r = S.rate(T.tokens(head2), T.tokens(rest.replace(REASON, text)), doc, "ABC")
        return {"pair": p, **r, "reason": text, "new": got["tokens_predicted"], "cut": got["stop_type"] == "limit"}, full

    n = new = 0
    with ThreadPoolExecutor(T.WORKERS) as pool, path.open("a", encoding="utf-8") as f:
        for r, full in pool.map(one, todo):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            n, new = n + 1, new + r["new"]
    if n:
        s = time.time() - t0
        print(f"cot: {n} cặp mới, {s:.0f} s, {n / s:.2f} cặp/s, {new / s:.0f} token sinh/s")
        return full, s / n


def check():
    some = [p for p, _ in sample()]
    (T.OUT / "cot_check_q9c.jsonl").unlink(missing_ok=True)
    S.grade("q9c", some[:40], "cot_check_q9c")
    old, new = S.load("q9c"), S.load("cot_check_q9c")
    gap = max(np.abs(np.subtract(old[p]["p"], new[p]["p"])).max() for p in some[:40])
    print(f"chấm lại q9c, lệch tối đa {gap:.4f} (cần ≤ 0,05)")
    if gap > .05:
        sys.exit("KHÔNG HỢP LỆ")
    got = grade(some[:50])
    if got:
        print(got[0])
        print(f"ước tính cho 400 cặp: {got[1] * 400 / 60:.0f} phút")
        if got[1] * 400 > 3 * 3600:
            sys.exit("quá 3 giờ, dừng theo đăng ký")


def score():
    pairs, rows, ref = sample(), S.load("cot"), S.load("q9c")
    P, y = [p for p, _ in pairs], np.asarray([T.LABELS.index(g) for _, g in pairs])
    assert set(P) == set(rows), (len(P), len(rows))
    bad = sum(r["found"] < 3 or r["mass"] < .5 for r in rows.values())
    print(f"thiếu A/B/C hoặc khối lượng < 0,5: {bad}/400; lý do bị cắt ở {MAX_NEW} token: {np.mean([r['cut'] for r in rows.values()]):.1%}; TB {np.mean([r['new'] for r in rows.values()]):.0f} token")
    if bad > 4:
        sys.exit("KHÔNG HỢP LỆ")
    ar = np.asarray([p[0] == "ar" for p in P])
    pr = {"cot": np.asarray([rows[p]["p"] for p in P]), "q9c": np.asarray([ref[p]["p"] for p in P])}
    hat = {n: v.argmax(1) for n, v in pr.items()}
    ids, cid = np.unique([p[1] for p in P], return_inverse=True)
    W = np.vstack([np.ones(len(ids)), np.random.default_rng(27).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 10000)])

    def f1(pred):                                                 # (10001, 2): AR, DE; dòng 0 là mẫu gốc
        out = []
        for m in (ar, ~ar):
            C = np.zeros((len(ids), 9))
            np.add.at(C, (cid[m], y[m] * 3 + pred[m]), 1)
            cm = (W @ C).reshape(-1, 3, 3)
            out.append((2 * np.einsum("bii->bi", cm) / np.maximum(1, cm.sum(1) + cm.sum(2))).mean(1))
            assert abs(out[-1][0] - T.macro(y[m], pred[m])) < 1e-9
        return np.stack(out, 1)

    def auc(v, m):
        a, b = v[m & (y < 2)], v[m & (y == 2)]
        return float(((a[:, None] > b) + .5 * (a[:, None] == b)).mean())
    F, nei = {n: f1(v) for n, v in hat.items()}, {}
    for n, v in hat.items():
        recall = [(v[y == k] == k).mean() for k in range(3)]
        nei[n] = recall[2]
        print(f"{n:<4} macro-F1 AR {F[n][0, 0]:.4f} DE {F[n][0, 1]:.4f} TB {F[n][0].mean():.4f} | recall S/R/NEI {' / '.join(f'{x:.3f}' for x in recall)} | "
              f"AUC S/R với NEI AR {auc(1 - pr[n][:, 2], ar):.4f} DE {auc(1 - pr[n][:, 2], ~ar):.4f}")
    d = F["cot"] - F["q9c"]
    cells = [(n, x[0], *np.percentile(x[1:], [2.5, 97.5])) for n, x in (("AR", d[:, 0]), ("DE", d[:, 1]), ("TB", d.mean(1)))]
    print("CHÍNH Δ macro-F1 cot − q9c, CI 95%: " + " · ".join(f"{n} {v:+.4f} [{lo:+.4f}, {hi:+.4f}]" for n, v, lo, hi in cells))
    ok = {n: v == y for n, v in hat.items()}
    print(f"đổi nhãn {(hat['cot'] != hat['q9c']).sum()}: sai→đúng {(ok['cot'] & ~ok['q9c']).sum()}, đúng→sai {(~ok['cot'] & ok['q9c']).sum()}; Δ recall NEI {nei['cot'] - nei['q9c']:+.3f}")
    _, delta, low, _ = cells[2]
    drop = nei["cot"] < nei["q9c"]
    print("QUY TẮC KC5:", "BÁC BỎ" if delta <= 0 or drop else "CÓ ÍCH" if low > 0 else "CHƯA KẾT LUẬN")


if __name__ == "__main__":
    {"check": check, "run": lambda: grade([p for p, _ in sample()]), "score": score}[sys.argv[1]]()
