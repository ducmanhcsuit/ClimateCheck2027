"""Notebook 17 · q27c: Qwen3.6-27B (GGUF Q4_K_M, llama.cpp) gán nhãn Task 2, đúng prompt và đúng các cặp của q9c.

Đăng ký trước: PROGRESS.md, 2026-12-27 (V30). Kiểm máy bằng Qwen3.5-9B trên 40 cặp đã chấm trước, rồi mới chấm bằng 27B."""
import json
import math
import os
import platform
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..common.settings import check_budget, file_hash, load_settings, run_main, write_json
from .inputs import RERANK, limited, load_pairs, read_rows, report

LLAMA = ("https://github.com/ggml-org/llama.cpp", "b13707", "6db905fd7330a1684474c418282effaf8f418a6a")  # cùng bản đã chấm q9c
MODELS = {
    "q9": ("unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5", "Qwen3.5-9B-Q4_K_M.gguf",
           "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"),
    "q27": ("unsloth/Qwen3.6-27B-GGUF", "82d411acf4a06cfb8d9b073a5211bf410bfc29bf", "Qwen3.6-27B-Q4_K_M.gguf",
            "5ed60d0af4650a854b1755bd392f9aef4872643dc25a254bc68043fa638392a0"),
}
LENGTH, TOP, SLOT_TOKENS = 1024, 60, 1280       # như scripts/llm_gate/t2_local.py
CHECK_PAIRS, CHECK_SAME, CHECK_MEAN = 40, 38, .02  # điều kiện hợp lệ đã đăng ký
LANG = {"ar": "Levantine Arabic", "de": "German"}
SLOT = "<<<ABSTRACT_SLOT>>>"

code = (RERANK / "stages/task2.py").read_text(encoding="utf-8")
SPACE = {}
exec(code[code.index("LLM_T2_SYSTEM ="):code.index("LLM_T2_COLUMNS =")], SPACE)  # đúng nguyên văn prompt của pipeline
SYSTEM, PROMPT = SPACE["LLM_T2_SYSTEM"], SPACE["LLM_T2_PROMPT"]


def shell(*args, tail=25, **options):
    """Chạy lệnh dài, chỉ in phần cuối khi lỗi."""
    done = subprocess.run([str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", **options)
    if done.returncode:
        raise RuntimeError(f"Lệnh lỗi ({done.returncode}): {' '.join(map(str, args))[:300]}\n" + "\n".join(done.stdout.splitlines()[-tail:]))
    return done.stdout


def driver_library():
    """Đường dẫn thật của libcuda mà trình nạp đang dùng. Image Kaggle chỉ có libcuda.so.1, nên CMake tìm libcuda.so không thấy."""
    import ctypes
    ctypes.CDLL("libcuda.so.1")
    paths = [line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()]
    return next(p for p in paths if Path(p).name.startswith("libcuda.so"))


def build_server(cfg):
    """Build llama-server từ đúng tag đã dùng cho q9c. Không dùng bản dựng sẵn để khỏi phụ thuộc glibc của image."""
    if cfg.LLAMA_SERVER:
        return cfg.LLAMA_SERVER
    url, tag, commit = LLAMA
    folder, started = Path(cfg.TEMP_DIR) / "llama.cpp", time.time()
    nvcc = shutil.which("nvcc") or next((str(p) for p in Path("/usr/local").glob("cuda*/bin/nvcc")), None)
    driver = driver_library()
    print(f"glibc {platform.libc_ver()[1]}, libcuda {driver}, nvcc {nvcc}, cmake {shutil.which('cmake')}, {os.cpu_count()} CPU", flush=True)
    if not nvcc:
        raise RuntimeError("Không thấy nvcc trong image Kaggle nên không build được llama.cpp với CUDA.")
    if not folder.is_dir():
        shell("git", "clone", "-q", "--depth", "1", "--branch", tag, url, folder)
    head = shell("git", "-C", folder, "rev-parse", "HEAD").strip()
    if head != commit:
        raise RuntimeError(f"Tag {tag} trỏ tới commit {head}, cần {commit}")
    shell("cmake", "-S", folder, "-B", folder / "build", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", "-DGGML_CUDA_NCCL=OFF",
          "-DGGML_CUDA_CCCL_VERSION=v3.4.3", "-DCMAKE_CUDA_ARCHITECTURES=75", f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCUDA_cuda_driver_LIBRARY={driver}", "-DLLAMA_BUILD_TESTS=OFF",
          "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_OPENSSL=OFF")
    shell("cmake", "--build", folder / "build", "--target", "llama-server", "-j", os.cpu_count())
    print(f"build llama.cpp {tag} xong sau {(time.time() - started) / 60:.1f} phút", flush=True)
    return str(folder / "build/bin/llama-server")


def model_file(cfg, name):
    if name in cfg.LOCAL_MODELS:
        return cfg.LOCAL_MODELS[name]
    from huggingface_hub import hf_hub_download
    repo, revision, filename, digest = MODELS[name]
    started = time.time()
    path = hf_hub_download(repo, filename, revision=revision, local_dir=Path(cfg.TEMP_DIR) / name)
    if file_hash(path) != digest:
        raise RuntimeError(f"{filename}: sha256 khác bản đã đăng ký")
    print(f"{filename}: đã tải và kiểm sha256, {(time.time() - started) / 60:.1f} phút", flush=True)
    return path


class Server:
    """Một llama-server cho một mô hình, chia layer trên mọi GPU của phiên."""

    def __init__(self, cfg, binary, model, log):
        self.port, self.log = cfg.PORT, log.open("w", encoding="utf-8")
        self.process = subprocess.Popen([binary, "-m", str(model), "--host", "127.0.0.1", "--port", str(self.port), "-ngl", "99", "-c", str(SLOT_TOKENS * cfg.WORKERS),
                                         "-np", str(cfg.WORKERS), "--cache-ram", "0", "--ctx-checkpoints", "0", "--jinja"], stdout=self.log, stderr=subprocess.STDOUT)
        self.path = log

    def __enter__(self):
        for _ in range(900):
            if self.process.poll() is not None:
                break
            try:
                if self.post("/health").get("status") == "ok":
                    text = self.path.read_text(encoding="utf-8", errors="replace")
                    print("\n".join(line for line in text.splitlines() if "offloaded" in line or "CUDA" in line and "buffer size" in line), flush=True)
                    if shutil.which("nvidia-smi"):
                        print(shell("nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader").strip(), flush=True)
                    return self
            except (OSError, RuntimeError):
                pass
            time.sleep(1)
        self.__exit__()
        raise RuntimeError("llama-server không chạy được:\n" + "\n".join(self.path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]))

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait()
        self.log.close()

    def post(self, path, body=None):
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=600) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{path} {e.code}: {e.read()[:300]}") from None

    def tokens(self, text):
        return self.post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]

    def prompt(self, key, pairs):
        user = PROMPT.format(lang=LANG[key[0]], claim=pairs.claims[key], english=pairs.english[key], abstract=SLOT)
        text = self.post("/apply-template", {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                             "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        head, tail = text.split(SLOT)
        return head, tail

    def rate(self, head, tail, doc, room):
        if room < 64:
            raise ValueError("Claim quá dài, không còn chỗ cho abstract")
        r = self.post("/completion", {"prompt": head + self.tokens(doc)[:room] + tail, "n_predict": 1, "temperature": 0, "n_probs": TOP, "cache_prompt": True})
        top = r["completion_probabilities"][0]["top_logprobs"]
        found = {t["token"]: t["logprob"] for t in top if t["token"] in ("A", "B", "C")}
        floor = min(t["logprob"] for t in top)
        p = [math.exp(found.get(a, floor)) for a in "ABC"]
        return {"p": [x / sum(p) for x in p], "mass": sum(math.exp(v) for v in found.values()), "found": len(found)}


def score(cfg, server, todo, pairs, path, what):
    """Chấm các cặp chưa có trong `path`, ghi dần theo claim."""
    groups, done, started, shown = {}, 0, time.time(), time.time()
    for p in todo:
        groups.setdefault(p[:2], []).append(p)
    total = len(todo)

    def claim(key):
        check_budget(cfg, f"chấm xong {what}")
        head, tail = map(server.tokens, server.prompt(key, pairs))
        room = LENGTH - len(head) - len(tail)
        return [{"pair": p, **server.rate(head, tail, pairs.docs[p[2]], room)} for p in groups[key]]

    pool = ThreadPoolExecutor(cfg.WORKERS)
    try:
        with path.open("a", encoding="utf-8") as f:
            for rows in pool.map(claim, groups):
                f.writelines(json.dumps(r) + "\n" for r in rows)
                f.flush()
                done += len(rows)
                if time.time() - shown > 120 or done == total:
                    shown, speed = time.time(), done / (time.time() - started)
                    print(f"{what}: {done:,}/{total:,} cặp, {speed:.2f} cặp/s, còn khoảng {(total - done) / speed / 60:.0f} phút", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def check_machine(cfg, server, pairs, folder):
    """Điều kiện hợp lệ đã đăng ký: Qwen3.5-9B trên máy này phải cho lại điểm q9c đã lưu."""
    path = folder / "q9c_check.jsonl"
    path.unlink(missing_ok=True)
    chosen = limited(pairs.train, CHECK_PAIRS)
    score(cfg, server, chosen, pairs, path, "kiểm máy bằng Qwen3.5-9B")
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    new, old = np.asarray([r["p"] for r in rows]), np.asarray([pairs.stored[tuple(r["pair"])] for r in rows])
    same, mean, worst = int((new.argmax(1) == old.argmax(1)).sum()), float(np.abs(new - old).mean()), float(np.abs(new - old).max())
    ok = len(rows) == CHECK_PAIRS and same >= CHECK_SAME and mean <= CHECK_MEAN
    print(f"HỢP LỆ (máy): {'ĐẠT' if ok else 'KHÔNG ĐẠT'}: cùng đáp án {same}/{len(rows)}, lệch trung bình {mean:.4f}, lệch lớn nhất {worst:.4f}", flush=True)
    if not ok:
        raise RuntimeError("Prompt hoặc máy chấm khác lượt q9c: dừng theo đăng ký, không chấm bằng 27B.")
    return {"same_answer": same, "pairs": len(rows), "mean_abs": mean, "max_abs": worst}


def main():
    cfg = load_settings(TEMP_DIR="/tmp/cc27_llm", PORT=8127, WORKERS=4, LIMIT=0, LLAMA_SERVER="", MAIN_MODEL="q27")
    folder = cfg.WORK_DIR / "labeling"
    folder.mkdir(parents=True, exist_ok=True)
    Path(cfg.TEMP_DIR).mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(cfg)
    binary = build_server(cfg)
    with Server(cfg, binary, model_file(cfg, "q9"), folder / "server_q9.log") as server:
        check = check_machine(cfg, server, pairs, folder)
    path, wanted = folder / "q27c.jsonl", limited(pairs.train, cfg.LIMIT) + limited(pairs.test, cfg.LIMIT)
    rows = {p: r for p, r in read_rows(cfg, "q27c.jsonl").items() if p in set(wanted)}  # phần đã chấm ở phiên trước
    path.write_text("".join(json.dumps(r) + "\n" for r in rows.values()), encoding="utf-8")
    todo = [p for p in wanted if p not in rows]
    if todo:
        with Server(cfg, binary, model_file(cfg, cfg.MAIN_MODEL), folder / "server_q27.log") as server:
            print("ĐẦU PROMPT:\n" + "<abstract>".join(server.prompt(todo[0][:2], pairs)) + "|<hết>", flush=True)
            score(cfg, server, todo, pairs, path, "q27c")
    rows = {tuple(r["pair"]): r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    if set(rows) != set(wanted):
        raise RuntimeError(f"Mới có {len(rows)}/{len(wanted)} cặp")
    missing = sum(r["found"] < 3 for r in rows.values())
    ok = missing <= .01 * len(rows)
    print(f"HỢP LỆ (đáp án): {'ĐẠT' if ok else 'KHÔNG ĐẠT'}: thiếu A/B/C trong top {TOP} ở {missing}/{len(rows)} cặp, "
          f"khối lượng xác suất thấp nhất {min(r['mass'] for r in rows.values()):.3f}", flush=True)
    alone = report("q27c", pairs, {p: r["p"] for p, r in rows.items()})
    write_json(folder / "manifest_q27c.json", {
        "run_id": cfg.RUN_ID, "version": "v5.19.1", "shared_key": pairs.shared_key, "model": MODELS[cfg.MAIN_MODEL], "llama_cpp": LLAMA, "length": LENGTH, "limit": cfg.LIMIT,
        "machine_check": check, "answers_ok": ok, "missing_answers": missing, "pairs": {"train": len(pairs.train), "test": len(pairs.test), "scored": len(rows)},
        "zero_shot_macro_f1": alone, "sha256": file_hash(path)})
    print(f"XONG: {len(rows):,} cặp, labeling/q27c.jsonl", flush=True)


if __name__ == "__main__":
    run_main(main)
