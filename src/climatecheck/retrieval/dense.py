"""Notebook 02 · Dense Retrieval: e5 (V4), jina-v5-small (V4.4) và Qwen3-Embedding; mỗi model tìm bằng claim gốc và bản dịch."""
from ..common.contract import write_branch
from ..common.encoders import ENCODERS, corpus_vectors, encode_queries, search, verify_vectors
from ..common.models import devices, signature
from ..common.settings import load_settings, run_main
from ..common.shared import load_shared

DEFAULTS = dict(
    ENCODERS=["e5", "jina", "qwen"],
    VIEWS=["orig", "en"],      # orig: claim gốc AR/DE · en: bản dịch thống nhất
    ENCODER_OVERRIDES={},      # đổi cấu hình một encoder (dùng cho mock)
)


def main():
    cfg = load_settings(**DEFAULTS)
    unknown = (set(cfg.ENCODERS) - set(ENCODERS)) | (set(cfg.VIEWS) - {"orig", "en"})
    if unknown:
        raise ValueError(f"ENCODERS / VIEWS không hợp lệ: {unknown}")
    shared = load_shared(cfg)
    print("Thiết bị:", devices(cfg))
    for name in cfg.ENCODERS:
        folder = corpus_vectors(cfg, shared, name)
        verify_vectors(cfg, shared, name, folder)
        for view in cfg.VIEWS:
            texts = shared.claims if view == "orig" else shared.english
            rows, scores = search(cfg, folder, encode_queries(cfg, name, [texts[k] for k in shared.keys]), cfg.DEPTH)
            write_branch(cfg, shared, f"{name}_{view}", "dense", {k: (rows[i], scores[i]) for i, k in enumerate(shared.keys)},
                         model=signature(cfg, name), query="claim" if view == "orig" else "claim_en")


if __name__ == "__main__":
    run_main(main)
