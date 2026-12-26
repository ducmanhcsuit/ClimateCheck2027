"""Cổng llm_rel cho GLM-5.4 qua API của FPT AI Factory, theo mục đăng ký 2026-12-25 trong PROGRESS.md.
    py -3.14 scripts/llm_gate/fpt_llm.py waitkey   chờ biến môi trường FPT_API_KEY (tối đa 3 giờ)
    py -3.14 scripts/llm_gate/fpt_llm.py smoke     ba cặp tự đặt, kiểm tra kỹ thuật
    py -3.14 scripts/llm_gate/fpt_llm.py run       chấm 400 cặp của đề, không đọc khóa; chạy tiếp được nếu bị ngắt
    py -3.14 scripts/llm_gate/fpt_llm.py score     mở khóa và áp quy tắc

Chỉ gửi claim, bản dịch của claim AR và abstract. Khóa API không được in hay ghi ra tệp."""
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import local_llm as base

URL, MODEL = "https://token-api.fpt.ai/v1/chat/completions", "GLM-5.4"
OUT = base.OUT.parent / "glm"
RAW, CSV = OUT / "glm54.jsonl", OUT / "ratings_glm54.csv"
WORKERS, MAX_TOKENS, TRIES, MAX_MISSING = 2, 8192, 30, 8          # 8 cặp = 2% của 400; máy chủ hay trả 529 (quá tải)


def api_key():
    k = os.environ.get("FPT_API_KEY")
    if not k and sys.platform == "win32":                         # biến User mới đặt chưa tới được tiến trình đang chạy
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
                k = winreg.QueryValueEx(h, "FPT_API_KEY")[0]
        except FileNotFoundError:
            pass
    return (k or "").strip()


def parse(text):
    """Chữ số duy nhất 0–9 của câu trả lời cuối; None nếu không đúng dạng."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip().strip("*.` ")
    return int(text) if re.fullmatch(r"[0-9]", text) else None


def call(claim, abstract):
    body = {"model": MODEL, "temperature": 0, "max_tokens": MAX_TOKENS, "messages": [
        {"role": "system", "content": base.SYSTEM}, {"role": "user", "content": base.PROMPT.format(claim=claim, abstract=abstract)}]}
    head = {"Content-Type": "application/json", "Authorization": "Bearer " + api_key()}
    for n in range(TRIES):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), head), timeout=300) as r:
                got = json.load(r)
            if got.get("model") == MODEL:                         # từng thấy API trả lời bằng GLM-5.3 khi được yêu cầu GLM-5.4
                return got
            why = f"mô hình trả lời là {got.get('model')}"
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429) and e.code < 500:
                raise RuntimeError(f"HTTP {e.code}: {e.read(300)!r}") from None
            why = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            why = type(e).__name__
        time.sleep(min(60, 2 ** (n + 1)))
    raise RuntimeError(f"thử {TRIES} lần vẫn lỗi: {why}")


def rate(claim, abstract):
    """Trả lời sai dạng thì gọi lại đúng một lần."""
    for n in (1, 2):
        r = call(claim, abstract)
        c = r["choices"][0]
        d = parse(c["message"].get("content"))
        if d is not None:
            break
    return {"digit": d, "calls": n, "finish": c.get("finish_reason"), "model": r.get("model"), "usage": r.get("usage"),
            "answer": (c["message"].get("content") or "")[-200:]}


def main_waitkey():
    for _ in range(1080):
        if api_key():
            return print("đã có FPT_API_KEY")
        time.sleep(10)
    sys.exit("hết 3 giờ, chưa thấy FPT_API_KEY")


def main_smoke():
    claim = "Mangrove forests store large amounts of carbon in their soils."
    for name, a in (("trực tiếp", "Soil carbon in mangroves. We measured 25 mangrove sites and found that soils hold on average 1,023 Mg carbon per hectare, among the largest stores of any forest type."),
                    ("cùng chủ đề", "Bird diversity in mangroves. We surveyed bird communities in mangrove forests and describe seasonal changes in species richness."),
                    ("lạc đề", "A new algorithm for sorting integers. We present a faster radix sort and prove its running time.")):
        t = time.time()
        print(name, rate(claim, a), f"{time.time() - t:.1f} s")


def main_run():
    assert not CSV.exists(), "đã chấm một lượt, không chấm lại"
    data, t0, lock = base.items(), time.time(), threading.Lock()
    done = {json.loads(x)["item"] for x in RAW.read_text(encoding="utf-8").splitlines()} if RAW.exists() else set()

    def one(i):
        r = {"item": i, **rate(*data[i])}
        with lock, RAW.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, [i for i in sorted(data) if i not in done]))
    got = sorted((json.loads(x) for x in RAW.read_text(encoding="utf-8").splitlines()), key=lambda r: r["item"])
    assert [r["item"] for r in got] == list(range(1, 401))
    CSV.write_text("item,score\n" + "".join(f"{r['item']},{'' if r['digit'] is None else r['digit']}\n" for r in got), encoding="utf-8", newline="\n")
    print(f"{len(got)} cặp, {time.time() - t0:.0f} s | không đọc được điểm: {sum(r['digit'] is None for r in got)} | gọi lại: {sum(r['calls'] > 1 for r in got)}")
    print("mô hình", {r["model"] for r in got}, "| token đầu ra", sum((r["usage"] or {}).get("completion_tokens", 0) for r in got))
    print("sha256 điểm", hashlib.sha256(CSV.read_bytes()).hexdigest())


def main_score():
    import numpy as np
    import polars as pl
    key = pl.read_parquet(OUT.parent / "key.parquet").join(pl.read_csv(CSV, schema_overrides={"score": pl.Int64}).rename({"score": "glm"}), on="item")
    key = key.join(pl.read_csv(OUT.parent / "ratings.csv").rename({"score": "opus"}), on="item")
    assert len(key) == 400
    missing = key["glm"].null_count()
    assert missing <= MAX_MISSING, f"thiếu {missing} điểm, không đọc kết quả"
    pos = key.with_row_index("i").pivot(on="group", index=["lang", "claim_id"], values="i").sort("lang", "claim_id")
    g, u, ar = pos["gold_SR"].to_numpy(), pos["unjudged"].to_numpy(), (pos["lang"] == "ar").to_numpy()
    W = np.random.default_rng(27).multinomial(len(g), np.full(len(g), 1 / len(g)), 10000) / len(g)
    win = {}
    for n in ("glm", "opus"):
        s = key[n].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        w = win[n] = np.where(np.isnan(s[g]) | np.isnan(s[u]), .5, (s[g] > s[u]) + .5 * (s[g] == s[u]))
        lo, hi = np.percentile(W @ w, [5, 95])
        print(f"{n:<5} {w.mean():.4f} CI90 [{lo:.4f}, {hi:.4f}] AR {w[ar].mean():.3f} DE {w[~ar].mean():.3f} hòa {(s[g] == s[u]).mean():.2f}")
        if n == "glm":
            print("  >>> QUY TẮC CỔNG:", "ĐẠT" if w.mean() >= .60 and lo > .55 else "KHÔNG ĐẠT", f"| thiếu {missing}")
    print("trừ Opus 5.6: %.4f CI90 [%.4f, %.4f]" % ((win["glm"] - win["opus"]).mean(), *np.percentile(W @ (win["glm"] - win["opus"]), [5, 95])))
    print("Spearman với Opus 5.6: %.3f" % key.drop_nulls("glm").select(pl.corr("glm", "opus", method="spearman")).item())


if __name__ == "__main__":
    {"waitkey": main_waitkey, "smoke": main_smoke, "run": main_run, "score": main_score}[sys.argv[1]]()
