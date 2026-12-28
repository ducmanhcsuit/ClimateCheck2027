"""open_mt, bước 1: dịch claim bằng Index-Translate-9B (mô hình mở) rồi đóng gói cho notebook 20. Đăng ký trước: PROGRESS.md, 2026-12-28.
    py -3.14 scripts/rerank_trial/mt_index.py translate     dịch 956 claim mỗi ngôn ngữ (cần llama-server ở PORT; ghi dần, chạy lại thì tiếp tục)
    py -3.14 scripts/rerank_trial/mt_index.py pack          làm sạch theo quy tắc đã chốt, ghi rerank/data/claims_{ar,de}_open.json

Mô hình chỉ thấy câu gốc. Không dùng nhãn, abstract hay bản dịch khác, trừ bản NLLB ở các câu không hợp lệ."""
import hashlib
import json
import re
import sys
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
OUT, DATA, SHARED = ROOT / "outputs/ceiling/retrans_index", ROOT / "src/climatecheck/rerank/data", ROOT / "outputs/v5_local/00/shared"
PORT, WORKERS, MAX_NEW = 8127, 4, 400
MODEL, SHA = "Index-Translate-9B.Q4_K_M.gguf", "9cc6758b0007f4cbf42ea3400768cbff91ae74ef8d640e467158348426d33713"
NAMES = {"ar": "阿拉伯语", "de": "德语"}
PROMPT = "请将以下{name}文本翻译为英语，直接输出翻译结果，不要进行任何解释。\n\n{text}"


def sources():
    return {(a, b): c for a, b, c in pl.read_parquet(SHARED / "claims.parquet").select("lang", "claim_id", "claim").sort("lang", "claim_id").rows()}


def post(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def translate():
    assert MODEL in post("/props")["model_path"]
    OUT.mkdir(parents=True, exist_ok=True)
    path, src = OUT / "raw.jsonl", sources()
    done = {tuple(json.loads(x)["key"]) for x in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    todo, t0, new = [k for k in src if k not in done], time.time(), 0

    def one(k):
        c = post("/v1/chat/completions", {"messages": [{"role": "user", "content": PROMPT.format(name=NAMES[k[0]], text=src[k])}], "max_tokens": MAX_NEW,
                                          "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        return {"key": k, "text": c["choices"][0]["message"]["content"], "stop": c["choices"][0]["finish_reason"], "new": c["usage"]["completion_tokens"]}
    with ThreadPoolExecutor(WORKERS) as pool, path.open("a", encoding="utf-8") as f:
        for n, r in enumerate(pool.map(one, todo), start=1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            new += r["new"]
            if n in (50, len(todo)):
                print(f"{n}/{len(todo)} claim, {time.time() - t0:.0f} s, {new / (time.time() - t0):.0f} token/s", flush=True)


def clean(text, stop, src):
    """Trả về bản dịch đã làm sạch, hoặc None nếu phải dùng bản NLLB. Quy tắc chốt trong PROGRESS.md trước khi có bản dịch nào."""
    t = " ".join(unicodedata.normalize("NFKC", text).split())      # NFKC: chỉ đổi dạng ký tự (CO₂ thành CO2), pipeline bắt buộc
    if "#" not in src:
        t = " ".join(re.sub(r"#\w+", " ", t).split())
    bad = not t or stop != "stop" or re.search(r"[\u0600-\u06ff\u4e00-\u9fff]", t) or (len(src) >= 40 and len(t) > 2.5 * len(src))
    return None if bad else t


def pack():
    src, raw = sources(), {tuple(r["key"]): r for r in map(json.loads, (OUT / "raw.jsonl").read_text(encoding="utf-8").splitlines())}
    assert set(raw) == set(src) and len(src) == 2 * 956, (len(raw), len(src))
    nllb = {(a, b): c for a, b, c in json.loads(next(SHARED.glob("translations*.json")).read_text(encoding="utf-8"))}
    key = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()  # noqa: E731, như fingerprint của pipeline
    digits = lambda s: sorted(re.findall(r"\d+", s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))))  # noqa: E731
    for lang in NAMES:
        own = [k for k in src if k[0] == lang]
        got = {k: clean(raw[k]["text"], raw[k]["stop"], src[k]) for k in own}
        back = [k[1] for k in own if got[k] is None]
        final = {k: " ".join(nllb[k].split()) if got[k] is None else got[k] for k in own}
        tags = sum("#" not in src[k] and "#" in raw[k]["text"] for k in own)
        off = sum(digits(src[k]) != digits(final[k]) for k in own)
        texts, ref = [[k[1], final[k]] for k in own], json.loads((DATA / f"claims_{lang}_mt2.json").read_text(encoding="utf-8"))
        assert ref["source_key"] == key(sorted([k[1], src[k]] for k in own)), "câu gốc khác notebook 00"
        body = {"translator": "IndexTeam/Index-Translate-9B, GGUF Q4_K_M, llama.cpp b13707, giải mã tham lam", "model_sha256": SHA, "prompt": PROMPT.format(name=NAMES[lang], text="{claim}"),
                "translated": "2026-12-28", "fallback_nllb": back, "source_key": ref["source_key"], "texts_key": key(sorted(texts)), "texts": texts}
        path = DATA / f"claims_{lang}_open.json"
        path.write_text(json.dumps(body, ensure_ascii=False, indent=0) + "\n", encoding="utf-8", newline="\n")
        same = sum(final[k] == dict(map(tuple, ref["texts"]))[k[1]] for k in own)
        print(f"{lang}: {len(own)} claim | dùng lại NLLB {len(back)} | xóa hashtag tự thêm {tags} | lệch tập chữ số {off} | trùng hệt bản Claude {same} | "
              f"{path.stat().st_size / 1024:.0f} KB, sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    {"translate": translate, "pack": pack}[sys.argv[1]]()
