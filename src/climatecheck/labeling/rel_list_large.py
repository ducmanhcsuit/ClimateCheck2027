"""Notebook 31 · lw27: Qwen3.6-27B đọc cả 20 bài của một claim trong một lượt rồi xếp thứ tự theo mức bằng chứng, làm feature Task 1.

Đăng ký trước: PROGRESS.md, 2026-12-31 (V43). Mô hình và máy như rel27 (notebook 23). Phần A là 40% claim train đầu, phần B là phần còn lại và test.
Nhãn có trong Input nhưng không đi vào prompt; điểm dừng tính tại máy sau khi tải phần A về."""
import hashlib
import json
import math
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..common.settings import BudgetExceeded, check_budget, file_hash, find_inputs, load_settings, run_main, write_json
from .rel_llm_large import REL_SYSTEM, check_machine, load, one_input
from .t2_llm_large import LENGTH, LLAMA, MODELS, TOP, Server, build_server, model_file

VERSION, NAME = "v5.36.0", "lw27.jsonl"
LETTERS, SLOT_TOKENS, BAD_SHARE = "ABCDEFGHIJKLMNOPQRST", 12288, .05
HEAD, TAIL = 600, 800  # bằng REL_HEAD, REL_TAIL của rel_gate.py
GRAMMAR = f'root ::= [A-T] (" " [A-T]){{{len(LETTERS) - 1}}}'
PROMPT = """Below are a claim and 20 scientific abstracts, labelled A to T. Rank the abstracts by how much evidence they give about the claim, from most to least:
- First, direct evidence that supports or refutes the claim. Evidence that refutes the claim counts as much as evidence that supports it.
- Then, indirect or partial evidence.
- Then, abstracts on the same topic with no evidence for or against the claim.
- Last, off-topic abstracts.

Claim: {claim}

{abstracts}

Claim (repeated): {claim}

Answer with all 20 letters in ranked order, separated by single spaces, each letter exactly once, and nothing else."""


class ListServer(Server):
    """Như Server nhưng mỗi slot đủ chỗ cho cả danh sách."""

    def __init__(self, cfg, binary, model, log):
        self.port, self.log, self.path = cfg.PORT, log.open("w", encoding="utf-8"), log
        self.process = subprocess.Popen([binary, "-m", str(model), "--host", "127.0.0.1", "--port", str(self.port), "-ngl", "99", "-c", str(cfg.SLOT_TOKENS * cfg.WORKERS),
                                         "-np", str(cfg.WORKERS), "--cache-ram", "0", "--ctx-checkpoints", "0", "--jinja"], stdout=self.log, stderr=subprocess.STDOUT)


def shuffled(key, docs, seed=27):
    """Thứ tự đưa vào prompt, cố định theo claim và ngôn ngữ, không phụ thuộc thứ hạng nền."""
    return sorted(docs, key=lambda d: hashlib.sha256(f"{seed}|{key[0]}|{key[1]}|{d}".encode()).hexdigest())


def clip(text):
    text = " ".join(text.split())
    return text if len(text) <= HEAD + TAIL else text[:HEAD] + " […] " + text[-TAIL:]


def user_prompt(key, data):
    claim = " ".join(data.claims[key].split()) + f"\nEnglish translation: {data.english[key]}"
    docs = shuffled(key, data.lists[key])
    return docs, PROMPT.format(claim=claim, abstracts="\n\n".join(f"[{a}] {clip(data.docs[d])}" for a, d in zip(LETTERS, docs)))


def parse(text):
    """Chỉ số bài theo thứ tự trả lời; lặp thì giữ lần đầu, thiếu thì thêm vào cuối theo thứ tự đưa vào."""
    found = [LETTERS.index(x) for x in dict.fromkeys(re.findall(r"[A-T]", text))]
    return [*found, *(i for i in range(len(LETTERS)) if i not in found)], len(LETTERS) - len(found)


def rank(server, key, data):
    docs, user = user_prompt(key, data)
    text = server.post("/apply-template", {"messages": [{"role": "system", "content": REL_SYSTEM}, {"role": "user", "content": user}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    r = server.post("/completion", {"prompt": text, "n_predict": 3 * len(LETTERS), "temperature": 0, "n_probs": TOP, "cache_prompt": False, "grammar": GRAMMAR})
    if r.get("truncated"):
        raise RuntimeError(f"{key}: prompt bị cắt, tăng SLOT_TOKENS")
    order, missing = parse(r["content"])
    top = r["completion_probabilities"][0]["top_logprobs"]
    first, floor = {t["token"].strip(): t["logprob"] for t in reversed(top) if t["token"].strip() in tuple(LETTERS)}, min(t["logprob"] for t in top)
    place = {i: 1 - n / (len(LETTERS) - 1) for n, i in enumerate(order)}
    return {"list": list(key), "docs": docs, "score": [round(place[i], 6) for i in range(len(docs))], "first": [round(first.get(a, floor), 5) for a in LETTERS],
            "seen": len(first), "missing": missing, "tokens": r.get("tokens_evaluated"), "answer": r["content"]}


def run_lists(cfg, server, todo, data, path):
    started, shown, done = time.time(), time.time(), 0

    def one(key):
        check_budget(cfg, "xếp xong mọi danh sách")
        return rank(server, key, data)

    pool = ThreadPoolExecutor(cfg.WORKERS)
    try:
        with path.open("a", encoding="utf-8") as f:
            for row in pool.map(one, todo):
                f.write(json.dumps(row) + "\n")
                f.flush()
                done += 1
                if time.time() - shown > 120 or done in (1, len(todo)):
                    shown, speed = time.time(), done / (time.time() - started)
                    print(f"lw27: {done:,}/{len(todo):,} danh sách, {1 / speed:.1f} giây mỗi danh sách, còn khoảng {(len(todo) - done) / speed / 60:.0f} phút", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def read_lists(path):
    return {tuple(r["list"]): r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.is_file() else {}


def main():
    cfg = load_settings(TEMP_DIR="/tmp/cc27_llm", PORT=8127, WORKERS=2, LIMIT=0, LLAMA_SERVER="", MAIN_MODEL="q27", REQUIRE_CHECK=True, PART="A", SHARE=.4, SLOT_TOKENS=SLOT_TOKENS)
    if cfg.PART not in ("A", "B"):
        raise ValueError("PART phải là \"A\" hoặc \"B\".")
    folder = cfg.WORK_DIR / "labeling"
    folder.mkdir(parents=True, exist_ok=True)
    Path(cfg.TEMP_DIR).mkdir(parents=True, exist_ok=True)
    data = load(cfg)
    if data.meta["pool"] != len(LETTERS):
        raise ValueError(f"Danh sách phải có {len(LETTERS)} bài")
    stored = {tuple(r["pair"]): r for r in map(json.loads, one_input(cfg, "q27c.jsonl", "output notebook 17").read_text(encoding="utf-8").splitlines())}
    train, test = data.meta["order"]["train"], data.meta["order"]["test"]
    cut = math.ceil(cfg.SHARE * len(train))
    ids = (train[:cut] if cfg.PART == "A" else [*train[cut:], *test])[:cfg.LIMIT or None]  # LIMIT > 0 chỉ để thử mã: số claim
    wanted, path = [(lang, q) for q in ids for lang in ("ar", "de")], folder / NAME
    rows = {k: r for p in find_inputs(cfg, NAME) for k, r in read_lists(p).items() if k in set(wanted) and sorted(r["docs"]) == sorted(data.lists[k])}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows.values()), encoding="utf-8")
    todo, check, stopped = [k for k in wanted if k not in rows], None, ""
    print(f"Phần {cfg.PART}: {len(ids)} claim, {len(wanted):,} danh sách, còn {len(todo):,}", flush=True)
    if todo:
        with ListServer(cfg, build_server(cfg), model_file(cfg, cfg.MAIN_MODEL), folder / "server_q27.log") as server:
            check = check_machine(cfg, server, data, stored, folder)
            try:
                run_lists(cfg, server, todo, data, path)
            except BudgetExceeded as exc:  # giữ phần đã xếp và vẫn ghi manifest
                stopped = str(exc)
    rows = read_lists(path)
    bad = sum(r["missing"] > 0 for r in rows.values())
    ok = bad <= BAD_SHARE * len(rows)
    print(f"HỢP LỆ (đáp án): {'ĐẠT' if ok else 'KHÔNG ĐẠT'}: {bad}/{len(rows)} danh sách có chữ thiếu hoặc lặp; chữ cái thấy trong top {TOP} ở vị trí đầu: trung bình "
          f"{np.mean([r['seen'] for r in rows.values()]):.1f}/20; prompt dài nhất {max(r['tokens'] or 0 for r in rows.values())} token", flush=True)
    write_json(folder / "manifest_lw27.json", {
        "run_id": cfg.RUN_ID, "version": VERSION, "part": cfg.PART, "share": cfg.SHARE, "shared_key": data.shared.key, "model": MODELS.get(cfg.MAIN_MODEL), "llama_cpp": LLAMA, "limit": cfg.LIMIT,
        "system": REL_SYSTEM, "prompt": PROMPT, "grammar": GRAMMAR, "clip": [HEAD, TAIL], "check_length": LENGTH, "pairs_file": {"sha256": data.pairs_sha256}, "machine_check": check,
        "answers_ok": ok, "bad_lists": bad, "scored": len(rows), "wanted": len(wanted), "complete": set(rows) == set(wanted), "stopped": stopped, "sha256": {NAME: file_hash(path)}})
    print(f"XONG: phần {cfg.PART}, {len(rows):,}/{len(wanted):,} danh sách{'; hết giờ, gắn output làm Input để chạy tiếp' if stopped else ''}", flush=True)


if __name__ == "__main__":
    run_main(main)
