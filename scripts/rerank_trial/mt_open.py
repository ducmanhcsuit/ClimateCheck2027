"""Bản dịch claim bằng mô hình mở (Qwen3.5-9B 4-bit) thay cho Claude, đo trên pool A. Đăng ký trước: PROGRESS.md, 2026-12-25.
    py -3.14 scripts/rerank_trial/mt_open.py translate            dịch 780 + 176 claim mỗi ngôn ngữ (cần llama-server)
    MT_OPEN=retrans_q35s py -3.14 scripts/rerank_trial/mt_open.py clean     làm sạch bản dịch bằng quy tắc cố định (thăm dò)
    py -3.14 scripts/rerank_trial/mt_open.py prepare              dựng thư mục xử lý từ mã đã dùng cho mt2_de
    py -3.14 scripts/rerank_trial/mt_open.py verify               bảng AR dựng bằng mã này có khớp bảng cũ của Claude không
    py -3.14 scripts/rerank_trial/mt_open.py fit <q35|add3> <fold> <seed đầu>
    py -3.14 scripts/rerank_trial/mt_open.py report

Người dịch chỉ thấy câu gốc. Không dùng bản dịch khác, nhãn hay abstract."""
import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
CEIL = ROOT / "outputs/ceiling"
NAME = os.environ.get("MT_OPEN", "retrans_q35")                    # "retrans_q35s": bản đã làm sạch
OUTQ = CEIL / NAME
PORT, WORKERS = 8127, 4
LANGS = {"ar": "Arabic (mostly Levantine dialect)", "de": "German"}
PROMPT = """Translate this {language} social-media post into English.
Translate the full meaning faithfully. Keep negation, numbers, units, comparisons and the degree of certainty. Translate hashtags by meaning and keep the # sign and underscores. Leave out emojis. Do not add, explain or summarise anything.
Reply with the English translation only, on one line.

{text}"""


def sources(lang, split):
    import polars as pl
    d = pl.concat([pl.read_parquet(p) for p in sorted((ROOT / f"data/raw/claims/{lang}").glob(f"{split}*.parquet"))])
    d = d.select("claim_id", "claim").unique(["claim_id"]).sort("claim_id")
    return d["claim_id"].to_list(), [" ".join(x.split()) for x in d["claim"]]


def translate():
    def one(job):
        language, text = job
        body = {"messages": [{"role": "user", "content": PROMPT.format(language=language, text=text)}], "max_tokens": 400,
                "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            c = json.load(r)["choices"][0]
        return " ".join(c["message"]["content"].split()), c["finish_reason"]
    for lang, language in LANGS.items():
        for split, count in (("train", 780), ("test", 176)):
            path = OUTQ / lang / f"{split}_q35.json"
            if path.exists():
                print("đã có", path.name, lang)
                continue
            ids, src = sources(lang, split)
            assert len(ids) == count, len(ids)
            t0 = time.time()
            with ThreadPoolExecutor(WORKERS) as pool:
                got = list(pool.map(one, [(language, s) for s in src]))
            path.parent.mkdir(parents=True, exist_ok=True)
            bad = [i for i, (t, why) in zip(ids, got) if not t or why != "stop"]
            foreign = [i for i, (t, _) in zip(ids, got) if re.search(r"[\u0600-\u06ff]", t)]
            path.write_text(json.dumps([[lang, i, t] for i, (t, _) in zip(ids, got)], ensure_ascii=False, indent=0), encoding="utf-8", newline="\n")
            print(f"{lang} {split}: {len(ids)} claim, {time.time() - t0:.0f} s | rỗng hoặc bị cắt {bad} | còn chữ Ả Rập {len(foreign)} | sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)


def clean():
    """Xóa hashtag mà câu gốc không có; bản dịch quá dài hoặc rỗng thì lấy bản NLLB. Quy tắc ghi trong PROGRESS.md."""
    import polars as pl
    assert NAME == "retrans_q35s", "đặt MT_OPEN=retrans_q35s"
    nllb = {(a, b): c for a, b, c in pl.read_parquet(CEIL / "bundle/claims.parquet").select("lang", "claim_id", "claim_en").rows()}
    for lang in LANGS:
        (OUTQ / lang).mkdir(parents=True, exist_ok=True)
        for split in ("train", "test"):
            src, out, cut, back = dict(zip(*sources(lang, split))), [], 0, []
            for _, i, t in json.loads((CEIL / f"retrans_q35/{lang}/{split}_q35.json").read_text(encoding="utf-8")):
                if "#" not in src[i] and "#" in t:
                    t, cut = " ".join(re.sub(r"#\w+", " ", t).split()), cut + 1
                if not t or (len(src[i]) >= 40 and len(t) > 2.5 * len(src[i])):
                    t = nllb[lang, i]
                    back.append(i)
                out.append([lang, i, t])
            path = OUTQ / lang / f"{split}_q35.json"
            path.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n")
            print(f"{lang} {split}: xóa hashtag ở {cut} claim | dùng lại NLLB {back} | sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def prepare():
    """Mã xử lý giống mt2_de, chỉ đổi thư mục, tên bản dịch và (với AR) ngôn ngữ."""
    src = CEIL / "retrans_de"
    for lang in LANGS:
        out = OUTQ / lang
        (out / "cache").mkdir(parents=True, exist_ok=True)
        (out / "work").mkdir(exist_ok=True)
        for name in ("common.py", "rlib.py", "cfg.json", "d2_branches.py", "d3_score.py", "d4_feats.py"):
            t = (src / name).read_text(encoding="utf-8")
            t = t.replace("ceiling/retrans_de", f"ceiling/{NAME}/{lang}").replace("de_train_claude.json", "train_q35.json").replace('"claude"', '"q35"')
            if lang == "ar":
                keep = "\0both\0"
                t = t.replace('("ar", "de")', keep).replace('"de"', '"ar"').replace("~d.is_ar", "d.is_ar").replace(keep, '("ar", "de")')
            (out / name).write_text(t, encoding="utf-8")
        print(lang, "sẵn sàng")


def verify():
    """Chạy bước dựng feature AR trên bản dịch Claude bằng mã vừa dựng, rồi so với F_claude_cheap.npy và prior đã lưu."""
    old, tmp = CEIL / "retrans/cache", OUTQ / "check"
    (tmp / "cache").mkdir(parents=True, exist_ok=True)
    (tmp / "work").mkdir(exist_ok=True)
    for name in ("common.py", "rlib.py", "cfg.json", "d4_feats.py"):
        (tmp / name).write_text((OUTQ / "ar" / name).read_text(encoding="utf-8").replace(f"{NAME}/ar", f"{NAME}/check"), encoding="utf-8")
    (tmp / "train_q35.json").write_bytes((CEIL / "retrans/ar_claude.json").read_bytes())
    for w in ("bm25", "dense"):
        d = pickle.loads((old / f"br_{w}.pkl").read_bytes())
        (tmp / f"cache/br_{w}.pkl").write_bytes(pickle.dumps({("q35", n): x for (v, n), x in d.items() if v == "claude"}))
    (tmp / "cache/s_q35_minilm.npz").write_bytes((old / "s_claude_minilm.npz").read_bytes())
    subprocess.run([sys.executable, "d4_feats.py", "q35", "rẻ"], cwd=tmp, check=True)
    a, b = np.load(tmp / "cache/F_q35_cheap.npy"), np.load(old / "F_claude_cheap.npy")
    print("feature lệch tối đa", float(np.nanmax(np.abs(a - b))), "| NaN khác", int((np.isnan(a) != np.isnan(b)).sum()))
    print("prior lệch tối đa", max(float(np.abs(np.load(tmp / f"cache/prior_q35_f{f}.npy") - np.load(old / f"prior_claude_f{f}.npy")).max()) for f in range(5)))


def load_common():
    sys.path.insert(0, str(ROOT / "scripts/pool_a"))
    import common
    return common


def fit(mode, f, s0):
    c = load_common()
    t0, d, K = time.time(), c.Data(), c.CACHE
    base, ar = d.col(d.ft_cols()), np.repeat(d.is_ar, c.POOL_K)
    N = base.copy()
    N[ar] = np.load(K / "F_claude_cheap.npy")
    changed = [i for i in range(N.shape[1]) if not np.array_equal(N[:, i], base[:, i], equal_nan=True)]
    del N

    def view(ar_dir, de_dir, name):                                # mỗi ngôn ngữ dùng bản dịch của chính nó
        F, P = np.empty((len(ar), len(changed)), "float32"), np.load(ar_dir / f"prior_{name}_f{f}.npy").copy()
        F[ar], F[~ar] = np.load(ar_dir / f"F_{name}_cheap.npy")[:, changed], np.load(de_dir / f"F_{name}_cheap.npy")[:, changed]
        P[~ar] = np.load(de_dir / f"prior_{name}_f{f}.npy")[~ar]
        return [F, P]
    q35 = view(OUTQ / "ar/cache", OUTQ / "de/cache", "q35")
    parts = [base, np.load(K / f"prior_f{f}.npy")] + (view(K, CEIL / "retrans_de/cache", "claude") if mode == "add3" else []) + q35
    X = np.hstack(parts)
    del base, parts
    held, inner = d.fold == f, d.fold == (f + 1) % c.N_FOLDS
    ltr, lr, rounds = np.zeros(len(d.y)), np.zeros(len(d.y)), []
    for s in range(s0, s0 + 5):
        m = c.fit_lgbm(d, X, d.y, ~held & ~inner, inner, s)
        rounds.append(m.best_iteration)
        ltr[held] += c.pct(d, m.predict(X, num_iteration=m.best_iteration, num_threads=c.THREADS))[held] / 5
    if s0 == 27:
        m, Z = c.fit_logreg(X, d.y, ~held)
        lr[held] = m.decision_function(Z)[held]
    np.savez(OUTQ / f"t1_{mode}_{s0}_f{f}.npz", ltr=ltr, lr=lr)
    print(mode, s0, f, X.shape, rounds, round(time.time() - t0), "s")


def report():
    c = load_common()
    d = c.Data()
    B, K, D = c.Boot(d), c.CACHE, CEIL / "retrans_de/cache"
    get = lambda p, k: sum(np.load(str(p) % f)[k] for f in range(5))  # noqa: E731
    T = {}
    for n, a, b in (("mt2_de", D / "t1_main_27_f%d.npz", D / "t1_main_32_f%d.npz"),
                    ("q35", OUTQ / "t1_q35_27_f%d.npz", OUTQ / "t1_q35_32_f%d.npz"), ("add3", OUTQ / "t1_add3_27_f%d.npz", OUTQ / "t1_add3_32_f%d.npz")):
        T[n] = c.t1(d, c.pct(d, get(a, "ltr") + get(b, "ltr")) + c.pct(d, get(a, "lr")))
    s1 = np.load(K / "base_s1.npz")
    T["nllb"] = c.t1(d, c.pct(d, s1["ltr"] + get(K / "t1_s2_base_f%d.npz", "ltr")) + c.pct(d, get(K / "t1_s2_base_f%d.npz", "lr")))
    for n in ("nllb", "mt2_de", "q35", "add3"):
        c.show(d, n, T[n])
    r = {}
    for a, b in (("q35", "nllb"), ("q35", "mt2_de"), ("add3", "mt2_de")):
        r[a, b] = B.delta(T[a], T[b])
        print(f"Δ {a} − {b}, CI 90%:", c.fmt(r[a, b]))
        print("          CI 95%:", c.fmt(B.delta(T[a], T[b], level=95)))
    print(">>> (1) dịch mở có ích so với chỉ NLLB:", "ĐẠT" if r["q35", "nllb"]["TB"]["lo"] > 0 else "KHÔNG ĐẠT")
    print(">>> (2) thay được bản dịch Claude:", "ĐẠT" if r["q35", "mt2_de"]["TB"]["lo"] > -0.005 else "KHÔNG ĐẠT")
    x = r["add3", "mt2_de"]
    print(">>> (3) thêm bản dịch thứ ba:", "ĐẠT" if x["TB"]["lo"] > 0 and min(x["AR"]["delta"], x["DE"]["delta"]) >= -0.003 else "KHÔNG ĐẠT")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "fit":
        fit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        {"translate": translate, "clean": clean, "prepare": prepare, "verify": verify, "report": report}[what]()
