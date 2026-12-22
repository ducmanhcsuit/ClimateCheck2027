"""Tải các model embedding ứng viên về HF cache (song song). Không tải mã .py của repo model."""
import site, sys
site.addsitedir(site.getusersitepackages())
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download
M = {
    "Qwen/Qwen3-Embedding-0.6B": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "jinaai/jina-embeddings-v5-text-small": "dd76d535f5447ca3897a9c893fb1e612ead98192",
    "Snowflake/snowflake-arctic-embed-l-v2.0": "ac6544c8a46e00af67e330e85a9028c66b8cfd9a",
    "microsoft/harrier-oss-v1-0.6b": "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee",
}
def get(item):
    repo, rev = item
    extra = ["adapters/retrieval/*"] if "jina" in repo else []
    return repo, snapshot_download(repo, revision=rev, allow_patterns=["*.json", "model.safetensors", "*.txt", "*.model", *extra],
                                   ignore_patterns=["onnx/*", "adapters/classification/*", "adapters/clustering/*", "adapters/text-matching/*"])
with ThreadPoolExecutor(4) as pool:
    for r in pool.map(get, M.items()):
        print(*r, flush=True)
