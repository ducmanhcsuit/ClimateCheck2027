"""Chấm mức bằng chứng 0–9 bằng LLM mở chạy trên máy (llama.cpp), theo mục đăng ký 2026-12-25 trong PROGRESS.md.
    py -3.14 scripts/llm_gate/local_llm.py smoke      ba cặp tự đặt, kiểm tra kỹ thuật
    py -3.14 scripts/llm_gate/local_llm.py run        chấm 400 cặp của đề, không đọc khóa
    py -3.14 scripts/llm_gate/local_llm.py score      mở khóa và áp quy tắc

Cần llama-server đang chạy ở PORT. Điểm chính = kỳ vọng của chữ số đầu tiên theo xác suất của mô hình."""
import hashlib
import json
import math
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs/llm_gate/local"
PORT, WORKERS, TOP = 8127, 4, 40
MIN_MASS = 0.9                                                    # tổng xác suất tối thiểu nằm trên 10 chữ số

SYSTEM = "You are a careful assistant for climate-science literature search. Follow the instruction exactly."
PROMPT = """Rate how much evidence the abstract gives about the claim, on a scale from 0 to 9.
0: off topic.
1-3: same topic, but no evidence for or against the claim.
4-6: indirect or partial evidence.
7-9: direct evidence that supports or refutes the claim.
Evidence that refutes the claim counts as much as evidence that supports it.

Claim: {claim}

Abstract: {abstract}

Answer with a single digit from 0 to 9."""


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def rate(claim, abstract):
    """→ (kỳ vọng, chữ số xác suất cao nhất, tổng xác suất trên các chữ số)."""
    r = post("/v1/chat/completions", {
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT.format(claim=claim, abstract=abstract)}],
        "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": TOP,
        "chat_template_kwargs": {"enable_thinking": False}})
    p = [0.0] * 10
    for t in r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
        if re.fullmatch(r"[0-9]", t["token"]):
            p[int(t["token"])] += math.exp(t["logprob"])
    mass = sum(p)
    if mass == 0:
        raise ValueError(f"không có chữ số trong top {TOP}: {r['choices'][0]}")
    return sum(i * x for i, x in enumerate(p)) / mass, max(range(10), key=p.__getitem__), mass


def items():
    """Đọc đề đúng như người chấm trước đã đọc: {số thứ tự: (claim kèm bản dịch nếu là AR, abstract)}."""
    text = "\n".join(p.read_text(encoding="utf-8") for p in sorted((OUT.parent).glob("batch_*.md")))
    found = re.findall(r"^#(\d+) C: (.*?)\nA: (.*?)$", text, flags=re.M | re.S)
    out = {int(i): (c.replace("\nEN: ", "\nEnglish translation: "), a) for i, c, a in found}
    assert sorted(out) == list(range(1, 401)), len(out)
    return out


def main_smoke():
    claim = "Mangrove forests store large amounts of carbon in their soils."
    for name, a in (("trực tiếp", "Soil carbon in mangroves. We measured 25 mangrove sites and found that soils hold on average 1,023 Mg carbon per hectare, among the largest stores of any forest type."),
                    ("cùng chủ đề", "Bird diversity in mangroves. We surveyed bird communities in mangrove forests and describe seasonal changes in species richness."),
                    ("lạc đề", "A new algorithm for sorting integers. We present a faster radix sort and prove its running time.")):
        print(name, rate(claim, a))


def main_run():
    path = OUT / "ratings_local.csv"
    assert not path.exists(), "đã chấm một lượt, không chấm lại"
    data, t0 = items(), time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        got = list(pool.map(lambda i: (i, *rate(*data[i])), sorted(data)))
    low = [g[0] for g in got if g[3] < MIN_MASS]
    path.write_text("item,expected,digit,mass\n" + "".join(f"{i},{e:.6f},{d},{m:.6f}\n" for i, e, d, m in got), encoding="utf-8")
    print(f"{len(got)} cặp, {time.time() - t0:.0f} s | cặp có tổng xác suất chữ số < {MIN_MASS}: {len(low)}")
    print("sha256 điểm", hashlib.sha256(path.read_bytes()).hexdigest())


def main_score():
    import numpy as np
    import polars as pl
    key = pl.read_parquet(OUT.parent / "key.parquet").join(pl.read_csv(OUT / "ratings_local.csv"), on="item")
    key = key.join(pl.read_csv(OUT.parent / "ratings.csv").rename({"score": "opus"}), on="item")
    assert len(key) == 400
    pos = key.with_row_index("i").pivot(on="group", index=["lang", "claim_id"], values="i").sort("lang", "claim_id")
    g, u, ar = pos["gold_SR"].to_numpy(), pos["unjudged"].to_numpy(), (pos["lang"] == "ar").to_numpy()
    W = np.random.default_rng(27).multinomial(len(g), np.full(len(g), 1 / len(g)), 10000) / len(g)
    win = {}
    for n in ("expected", "digit", "opus"):
        s = key[n].to_numpy().astype(float)
        w = win[n] = (s[g] > s[u]) + .5 * (s[g] == s[u])
        lo, hi = np.percentile(W @ w, [5, 95])
        print(f"{n:<9} {w.mean():.4f} CI90 [{lo:.4f}, {hi:.4f}] AR {w[ar].mean():.3f} DE {w[~ar].mean():.3f} hòa {(s[g] == s[u]).mean():.2f}")
        if n == "expected":
            print("  >>> QUY TẮC CỔNG:", "ĐẠT" if w.mean() >= .60 and lo > .55 else "KHÔNG ĐẠT")
    d = W @ (win["expected"] - win["opus"])
    print("trừ Opus 5.6: %.4f CI90 [%.4f, %.4f]" % ((win["expected"] - win["opus"]).mean(), *np.percentile(d, [5, 95])))
    print("Spearman với Opus 5.6: %.3f" % key.select(pl.corr("expected", "opus", method="spearman")).item())


if __name__ == "__main__":
    {"smoke": main_smoke, "run": main_run, "score": main_score}[sys.argv[1]]()
