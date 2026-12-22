"""Model dùng chung (revision cố định) và chạy suy luận trên một hoặc nhiều GPU."""
import gc
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .settings import check_budget

CATALOG = {
    "nllb13": ("facebook/nllb-200-distilled-1.3B", "7be3e24664b38ce1cac29b8aeed6911aa0cf0576"),
    "e5": ("intfloat/multilingual-e5-base", "ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610"),
    "jina": ("jinaai/jina-embeddings-v5-text-small", "dd76d535f5447ca3897a9c893fb1e612ead98192"),
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "splade": ("prithivida/Splade_PP_en_v2", "f0d4aa214dcb60c274052a52c0497535e3aec64c"),
    "colbert": ("colbert-ir/colbertv2.0", "c1e84128e85ef755c096a95bdb06b47793b13acf"),
    "llm": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
}
# from_pretrained thay tạm các hàm toàn cục: hai luồng nạp cùng lúc làm hỏng trọng số (lỗi "meta tensor" của v4.2.0).
LOAD_LOCK = threading.Lock()


def source(cfg, name):
    """(đường dẫn hoặc repo, tùy chọn from_pretrained)."""
    if name in cfg.LOCAL_MODELS:
        return cfg.LOCAL_MODELS[name], {"local_files_only": True}
    repo, revision = CATALOG[name]
    return repo, {"revision": revision}


def signature(cfg, name):
    return str(cfg.LOCAL_MODELS[name]) if name in cfg.LOCAL_MODELS else list(CATALOG[name])


def model_file(cfg, name, filename):
    """Đường dẫn local của một tệp trong repo model."""
    if name in cfg.LOCAL_MODELS:
        return str(Path(cfg.LOCAL_MODELS[name]) / filename)
    from huggingface_hub import hf_hub_download
    repo, revision = CATALOG[name]
    return hf_hub_download(repo, filename, revision=revision)


def devices(cfg):
    return [f"cuda:{i}" for i in range(min(cfg.MAX_DEVICES, torch.cuda.device_count()))] or ["cpu"]


def half(device):
    return torch.float32 if str(device) == "cpu" else torch.float16


def check_loaded(model, name):
    stuck = [n for n, p in model.named_parameters() if p.is_meta]
    if stuck:
        raise RuntimeError(f"{name}: trọng số chưa được nạp: {stuck[:3]}")
    return model


def run_jobs(cfg, load, jobs, process, desc):
    """Chia jobs cho các GPU, mỗi GPU một bản model. load(device) -> model; process(job, model, device) -> kết quả."""
    if not jobs:
        return []
    check_budget(cfg, desc)
    active, results, done, lock = devices(cfg)[:len(jobs)], [None] * len(jobs), [0], threading.Lock()
    queue = iter(range(len(jobs)))

    def worker(device):
        with LOAD_LOCK:
            model = load(device)
        with torch.inference_mode():
            while True:
                with lock:
                    i = next(queue, None)
                if i is None:
                    return
                check_budget(cfg, f"{desc} ({done[0]}/{len(jobs)} phần đã xong)")
                results[i] = process(jobs[i], model, device)
                with lock:
                    done[0] += 1
                    if done[0] % max(1, len(jobs) // 20) == 0 or done[0] == len(jobs):
                        print(f"  {desc}: {done[0]}/{len(jobs)}", flush=True)

    try:
        with ThreadPoolExecutor(len(active)) as pool:
            list(pool.map(worker, active))
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
