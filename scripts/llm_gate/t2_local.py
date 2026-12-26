"""LLM gán nhãn Task 2 chạy trên máy (llama.cpp), đúng prompt của llm_t2. Đăng ký trước: PROGRESS.md, 2026-12-25.
    py -3.14 scripts/llm_gate/t2_local.py check               prompt, token đáp án, 40 cặp đầu
    py -3.14 scripts/llm_gate/t2_local.py run <q4|q9|q4c|q9c|q9v|q9c_test>     chấm 6,046 cặp train có nhãn (ghi dần, chạy lại thì tiếp tục)
    py -3.14 scripts/llm_gate/t2_local.py score               stack OOF và hai phép so

Cần llama-server đang chạy ở PORT với đúng mô hình của lượt chấm."""
import base64
import gzip
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/llm_gate/t2"
PORT, WORKERS, LENGTH, TOP = 8127, 2, 1024, 60
LABELS = ("Supports", "Refutes", "Not Enough Information")
MODEL_OF = {"q4": "Qwen3-4B-Instruct-2507-Q8_0", "q4c": "Qwen3-4B-Instruct-2507-Q8_0", "q9": "Qwen3.5-9B-Q4_K_M", "q9c": "Qwen3.5-9B-Q4_K_M", "q9v": "Qwen3.5-9B-Q4_K_M", "q9c_test": "Qwen3.5-9B-Q4_K_M", "q4ft": ""}
MODEL_SHA = "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"
SHARED = ROOT / "outputs/v5_local/00/shared"

code = (ROOT / "src/climatecheck/rerank/stages/task2.py").read_text(encoding="utf-8")
SPACE = {}
exec(code[code.index("LLM_T2_SYSTEM ="):code.index("LLM_T2_COLUMNS =")], SPACE)      # đúng nguyên văn prompt của pipeline
SYSTEM, PROMPT, SLOT = SPACE["LLM_T2_SYSTEM"], SPACE["LLM_T2_PROMPT"], "<<<ABSTRACT_SLOT>>>"
CHECKS = (                                                        # q9v: chèn ngay trước "Options:", phần còn lại giữ nguyên
    "Before answering, silently check whether the abstract addresses the exact assertion in the claim:\n"
    "- the same entities, place and time period;\n"
    "- the same quantities, numbers and units;\n"
    "- the same direction of the relation, including negation, comparison and cause.\n"
    "Sharing a topic with the claim is not evidence. If the abstract does not address the exact assertion, choose C. "
    "Do not use outside knowledge.\n\n")
assert PROMPT.count("Options:\n") == 1
PROMPT_V = PROMPT.replace("Options:\n", CHECKS + "Options:\n")
LANG = {"ar": "Levantine Arabic", "de": "German"}


def post(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path} {e.code}: {e.read()[:300]}") from None


def tokens(text):
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]


def pairs():
    j = pl.read_parquet(SHARED / "judgments.parquet").sort("lang", "claim_id", "abstract_id")
    return [(a, b, int(c)) for a, b, c in j.select("lang", "claim_id", "abstract_id").rows()], [LABELS.index(x) for x in j["label"]]


def test_pairs():
    """Hợp top 10 test của mọi ZIP v5 đã tải về. Chỉ suy luận, không có nhãn và không dùng để chọn gì."""
    import zipfile
    out = set()
    for z in (ROOT / "outputs").glob("submissions-cc27-v5.*/exp_E*.zip"):
        with zipfile.ZipFile(z) as f:
            for lang in LANG:
                out |= {(lang, q, int(a)) for q, a, *_ in (r.split(",") for r in f.read(f"predictions_{lang}.csv").decode().splitlines()[1:])}
    return sorted(out)


def texts(run):
    if run.endswith("_test"):                                     # claim của notebook 00, bản dịch thứ hai đi kèm notebook 08
        c = pl.read_parquet(SHARED / "claims.parquet").filter(pl.col("split") == "test")
        en = {(lang, q): t for lang in LANG for q, t in json.loads((ROOT / f"src/climatecheck/rerank/data/claims_{lang}_mt2.json").read_text(encoding="utf-8"))["texts"]}
        return {(a, b): t for a, b, t in c.select("lang", "claim_id", "claim").rows()}, en
    c = pl.read_parquet(ROOT / "outputs/ceiling/bundle/claims.parquet")
    orig = {(a, b): t for a, b, t in c.select("lang", "claim_id", "claim").rows()}
    en = {(a, b): t for a, b, t in c.select("lang", "claim_id", "claim_en").rows()}
    if run in ("q4c", "q9c", "q9v"):
        for p in ("retrans/ar_claude.json", "retrans_de/de_train_claude.json"):
            en |= {(a, b): t for a, b, t in json.loads((ROOT / "outputs/ceiling" / p).read_text(encoding="utf-8"))}
    return orig, en


def make_prompt(key, orig, en, prompt=PROMPT):
    user = prompt.format(lang=LANG[key[0]], claim=orig[key], english=en[key], abstract=SLOT)
    text = post("/apply-template", {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                    "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    head, tail = text.split(SLOT)
    return head, tail


def rate(head, tail, doc, room):
    assert room >= 64
    r = post("/completion", {"prompt": head + tokens(doc)[:room] + tail, "n_predict": 1, "temperature": 0, "n_probs": TOP, "cache_prompt": True})
    top = r["completion_probabilities"][0]["top_logprobs"]
    found = {t["token"]: t["logprob"] for t in top if t["token"] in ("A", "B", "C")}
    floor = min(t["logprob"] for t in top)
    p = [math.exp(found.get(a, floor)) for a in "ABC"]
    return [x / sum(p) for x in p], sum(math.exp(v) for v in found.values()), len(found)


def model_check(run):
    path = post("/props")["model_path"]
    assert MODEL_OF[run] in path, path


def run(name, limit=0):
    model_check(name)
    todo = test_pairs() if name.endswith("_test") else pairs()[0]
    orig, en = texts(name)
    docs = dict(pl.scan_parquet(SHARED / "corpus.parquet").select("abstract_id", "document").filter(pl.col("abstract_id").is_in(sorted({p[2] for p in todo}))).collect().rows())
    path, t0 = OUT / f"{name}{'_check' if limit else ''}.jsonl", time.time()
    done = {tuple(json.loads(x)["pair"]) for x in path.read_text(encoding="utf-8").splitlines()} if path.exists() and not limit else set()
    if limit:
        todo = todo[:limit // 2] + todo[-limit // 2:]
        path.unlink(missing_ok=True)
    by_claim = {}
    for p in todo:
        if p not in done:
            by_claim.setdefault(p[:2], []).append(p)

    def claim(key):
        plain = parts = make_prompt(key, orig, en)
        room = LENGTH - sum(len(tokens(x)) for x in plain)        # q9v cắt abstract đúng như q9c, prompt dài thêm nằm ngoài 1,024 token
        if name == "q9v":
            parts = make_prompt(key, orig, en, PROMPT_V)
        head, tail = map(tokens, parts)
        assert len(head) + len(tail) + room < 1280                # cửa sổ của mỗi slot llama-server (-c 2560 -np 2)
        return parts, [(p, *rate(head, tail, docs[p[2]], room)) for p in by_claim[key]]

    n = 0
    with ThreadPoolExecutor(WORKERS) as pool, path.open("a", encoding="utf-8") as f:
        for parts, got in pool.map(claim, by_claim):
            for p, prob, mass, k in got:
                f.write(json.dumps({"pair": p, "p": prob, "mass": mass, "found": k}) + "\n")
            f.flush()
            n += len(got)
    if limit:
        print("ĐẦU PROMPT:\n" + parts[0] + "\n...\nCUỐI PROMPT:\n" + parts[1] + "|<hết>")
    r = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    print(f"{name}: {n} cặp, {n / (time.time() - t0):.1f} cặp/s; khối lượng xác suất trên A/B/C thấp nhất {min(x['mass'] for x in r):.3f}, thiếu đáp án trong top {TOP}: {sum(x['found'] < 3 for x in r)}")


def macro(y, p):
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
    return float(np.mean(2 * np.diag(cm) / np.maximum(1, cm.sum(0) + cm.sum(1))))


def pack():
    """Ghi điểm q9c (train và test) thành rerank/data/t2_q9.json cho notebook 08. Chỉ có xác suất của LLM, không có nhãn."""
    data = ROOT / "src/climatecheck/rerank/data"
    rows = {tuple(r["pair"]): r["p"] for n in ("q9c", "q9c_test") for r in map(json.loads, (OUT / f"{n}.jsonl").read_text(encoding="utf-8").splitlines())}
    want = set(pairs()[0]) | set(test_pairs())
    assert set(rows) == want, (len(rows), len(want))
    claims = {(a, b): t for a, b, t in pl.read_parquet(SHARED / "claims.parquet").select("lang", "claim_id", "claim").rows()}
    used = texts("q9c")[0] | texts("q9c_test")[0]
    assert all(claims[p[:2]] == used[p[:2]] for p in rows), "câu gốc khác notebook 00"
    scores = {lang: {} for lang in LANG}
    for (lang, q, d), v in sorted(rows.items()):
        scores[lang].setdefault(q, {})[str(d)] = [round(x, 7) for x in v]
    head = {"model": "Qwen/Qwen3.5-9B, GGUF Q4_K_M (unsloth), llama.cpp b13707, tắt suy luận",
            "model_sha256": MODEL_SHA, "prompt": "như llm_t2, bản dịch tiếng Anh lấy từ claims_ar_mt2.json và claims_de_mt2.json", "scored": "2026-12-25, bổ sung 573 cặp test 2026-12-26",
            "source_key": {lang: json.loads((data / f"claims_{lang}_mt2.json").read_text(encoding="utf-8"))["source_key"] for lang in LANG}}
    # Nén gzip + base64: để dạng JSON thường thì notebook 08 vượt 1 MB, giới hạn mã nguồn của Kaggle.
    raw = json.dumps(scores, separators=(",", ":")).encode()
    packed = base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode()
    text = json.dumps(head | {"scores_gz": packed}, ensure_ascii=False, indent=1) + "\n"
    assert json.loads(gzip.decompress(base64.b64decode(json.loads(text)["scores_gz"]))) == scores
    (data / "t2_q9.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(rows)} cặp, {len(text) / 1024:.0f} KB; làm tròn đổi argmax ở {sum(int(np.argmax(v)) != int(np.argmax([round(x, 7) for x in v])) for v in rows.values())} cặp")


def gate():
    """Kiểm tra đăng ký trước: zero-shot của q4 phải lệch pipeline (manifest v5.6.0) không quá 0.015."""
    P, y = pairs()
    got = {tuple(r["pair"]): r["p"] for r in map(json.loads, (OUT / "q4.jsonl").read_text(encoding="utf-8").splitlines())}
    y, v, ar = np.asarray(y), np.asarray([got[p] for p in P]).argmax(1), np.asarray([p[0] == "ar" for p in P])
    e = macro(y[ar], v[ar]), macro(y[~ar], v[~ar])
    print(f"zero-shot q4 AR {e[0]:.4f} DE {e[1]:.4f}; pipeline 0.6088 / 0.6307")
    if max(abs(e[0] - .6088), abs(e[1] - .6307)) > .015:
        sys.exit("LỖI: lệch quá 0.015, dừng để tìm lỗi")


def score():
    from sklearn.linear_model import LogisticRegression
    sys.path.insert(0, str(ROOT / "outputs/ceiling/retrans"))
    from common import Data
    P, y = pairs()
    y, ar = np.asarray(y), np.asarray([p[0] == "ar" for p in P])
    llm = {}
    for name in MODEL_OF:
        path = OUT / f"{name}.jsonl"
        if path.exists():
            got = {tuple(r["pair"]): r["p"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
            if len(got) == len(P):
                llm[name] = np.asarray([got[p] for p in P])
    print("đã chấm đủ:", list(llm))
    for n, v in llm.items():
        print(f"zero-shot {n:<4} AR {macro(y[ar], v[ar].argmax(1)):.4f} DE {macro(y[~ar], v[~ar].argmax(1)):.4f}  tỷ lệ đoán S/R/N {np.round(np.bincount(v.argmax(1), minlength=3) / len(y), 3)}")
    folder = next((ROOT / "outputs").glob("submissions-cc27-v5.6.0-E4-*"))
    gold = {(a, b, int(c)): (f, r, l) for a, b, c, f, r, l in pl.read_parquet(next(folder.glob("oof_gold-*.parquet"))).filter(pl.col("experiment") == "mt2")
            .select("lang", "claim_id", "abstract_id", "fold", "rank", "label").rows()}
    fold, rank = np.asarray([gold[p][0] for p in P]), np.asarray([gold[p][1] or 1000 for p in P])
    top = rank <= 10
    d = Data()
    row = {(*d.keys[g], int(a)): i for i, (g, a) in enumerate(zip(d.g, d.docs)) if d.y[i]}
    at = np.asarray([row.get(p, -1) for p in P])
    get = lambda c: np.where(at >= 0, np.asarray(d.X[:, d.at[c]])[at], np.nan)  # noqa: E731
    five = lambda S, R, N: [S, R, N, np.log(S + 1e-6) - np.log(R + 1e-6), 1 - N]  # noqa: E731
    base = [c for v in ("nli0", "nliFT") for part in ("full", "win") for c in five(*(get(f"{v}_{part}_{t}") for t in "SRN"))]
    base += [get(c) for c in ("qwen4_orig", "bgeft_en", "bgeft_orig", "bge0_en", "minilm_en")] + [np.log1p(rank), ar.astype(float)]
    print(f"cặp có trong pool A: {(at >= 0).mean():.3f}; cặp trong top 10 của mt2: {top.mean():.3f}")

    def stack(*names):
        M, out = np.stack(base + [c for n in names for c in five(*llm[n].T)], 1), np.zeros(len(y), int)
        for f in range(5):
            fit = fold != f
            miss = np.isnan(M)
            fill = np.nan_to_num(np.nanmedian(M[fit], axis=0))
            Z = np.where(miss, fill, M)
            sd = Z[fit].std(0)
            sd[sd == 0] = 1
            Z = np.hstack([(Z - Z[fit].mean(0)) / sd, miss[:, miss[fit].any(0)].astype(float)])
            m = LogisticRegression(C=.5, max_iter=3000, class_weight="balanced", random_state=27).fit(Z[fit], y[fit])
            out[~fit] = m.predict_proba(Z[~fit]).argmax(1)
        return out

    ids = {c: i for i, c in enumerate(sorted({p[1] for p in P}))}
    cid = np.asarray([ids[p[1]] for p in P])
    W = np.random.default_rng(27).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 10000)

    def boot(pred):                                               # (10000, 2): macro-F1 theo ngôn ngữ ở mỗi mẫu
        res = []
        for m in (ar, ~ar):
            C = np.zeros((len(ids), 9))
            np.add.at(C, (cid[m], y[m] * 3 + pred[m]), 1)
            cm = (W @ C).reshape(-1, 3, 3)
            res.append((2 * np.einsum("bii->bi", cm) / np.maximum(1, cm.sum(1) + cm.sum(2))).mean(1))
        return np.stack(res, 1)
    ref = np.asarray([LABELS.index(gold[p][2]) for p in P])
    A = {"pipeline mt2 (đối chiếu)": ref} | {("+".join(n) or "không LLM"): stack(*n) for n in [(), *[(n,) for n in llm], *[c for c in (("q4", "q9"), ("q9c", "q4c"), ("q9c", "q4ft")) if set(c) <= set(llm)]]}
    E, S = {n: np.where(top, p, 2) for n, p in A.items()}, {}
    for n, p in A.items():
        e = [macro(y[m], E[n][m]) for m in (ar, ~ar)]
        S[n] = (np.asarray(e), boot(E[n]))
        print(f"stack {n:<26} e2e AR {e[0]:.4f} DE {e[1]:.4f} TB {np.mean(e):.4f} | trên cặp có nhãn AR {macro(y[ar], p[ar]):.4f} DE {macro(y[~ar], p[~ar]):.4f}")
    for n in ("q9c", "q9v"):
        if n in A:
            for lang, m in (("AR", ar), ("DE", ~ar)):
                print(f"{n} {lang}, trong top 10, tỷ lệ gán đúng S/R/NEI: " + " / ".join(f"{(A[n][m & top & (y == k)] == k).mean():.3f}" for k in range(3)))
    for a, b, rule in (("q4", "không LLM", 0), ("q9", "q4", 1), ("q4c", "q4", 1), ("q4+q9", "q4", 0), ("q9c", "q9", 1), ("q9c", "q4", 0), ("q9v", "q9c", 1), ("q9c+q4ft", "q9c", 1), ("q4ft", "q4c", 1), ("q9c+q4c", "q9c", 0), ("q9c+q4ft", "q9c+q4c", 0)):
        if a in S and b in S:
            delta, draws = S[a][0] - S[b][0], S[a][1] - S[b][1]
            full = [(n, v, np.percentile(x, [1.25, 98.75])) for n, v, x in (("AR", delta[0], draws[:, 0]), ("DE", delta[1], draws[:, 1]), ("TB", delta.mean(), draws.mean(1)))]
            print(f"Δ {a} − {b}, CI 97,5%: " + "  ".join(f"{n} {v:+.4f} [{lo:+.4f}, {hi:+.4f}]" for n, v, (lo, hi) in full) + (f"  >>> {'ĐẠT' if full[2][2][0] > 0 else 'KHÔNG ĐẠT'}" if rule else "  (mô tả)"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"check": lambda n: run(n, 40), "run": run, "gate": gate, "pack": pack, "score": score}[sys.argv[1]](*sys.argv[2:])
