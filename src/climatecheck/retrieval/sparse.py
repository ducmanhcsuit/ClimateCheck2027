"""Notebook 01 · Sparse Retrieval: BM25 (V4), BM25 từ hiếm (V4), BM25-PRF (RM3) và SPLADE. Truy vấn là bản dịch tiếng Anh."""
import gc

import numpy as np
import scipy.sparse as sp
import torch

from ..common.contract import write_branch
from ..common.models import check_loaded, devices, half, run_jobs, signature, source
from ..common.settings import batches, find_inputs, fingerprint, load_settings, run_main
from ..common.shared import load_shared
from .lexical import Fts5Index, SparseBM25, top_positive

DEFAULTS = dict(
    RETRIEVERS=["bm25", "bm25_rare", "bm25_prf", "splade"],
    PRF_DOCS=10, PRF_TERMS=20, PRF_ALPHA=0.5,  # alpha: trọng số của truy vấn gốc
    SPLADE_LENGTH=320, SPLADE_BATCH=32,
    SPLADE_TERMS=200,  # số từ nặng nhất được giữ cho mỗi abstract
    BLOCK=8192,        # đơn vị lưu chỉ mục SPLADE để chạy tiếp
)


def load_splade(cfg, device):
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    path, options = source(cfg, "splade")
    model = AutoModelForMaskedLM.from_pretrained(path, dtype=half(device), **options)
    return AutoTokenizer.from_pretrained(path, **options), check_loaded(model, "splade").to(device).eval()


def splade_vectors(cfg, texts, loaded, device):
    """Ma trận thưa (văn bản × từ vựng): max theo vị trí của log(1 + ReLU(logit))."""
    tokenizer, model = loaded
    rows, cols, data = [], [], []
    for part in batches(sorted(range(len(texts)), key=lambda i: -len(texts[i])), cfg.SPLADE_BATCH):
        tokens = tokenizer([texts[i] for i in part], padding=True, truncation=True, max_length=cfg.SPLADE_LENGTH, return_tensors="pt").to(device)
        logits = model(**tokens).logits
        logits = logits.masked_fill(tokens["attention_mask"].unsqueeze(-1) == 0, 0)
        weights = torch.log1p(torch.relu(logits.amax(1).float()))
        if not torch.isfinite(weights).all():
            raise ValueError("SPLADE: trọng số không hữu hạn")
        value, index = weights.topk(min(cfg.SPLADE_TERMS, weights.shape[1]), dim=1)
        value, index = value.cpu().numpy(), index.cpu().numpy()
        keep = value > 0
        rows.append(np.repeat(np.asarray(part), keep.sum(1)))
        cols.append(index[keep])
        data.append(value[keep])
    return sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(len(texts), model.config.vocab_size), dtype="float32")


def splade(cfg, shared):
    key = fingerprint([signature(cfg, "splade"), shared.manifest["corpus_key"], cfg.SPLADE_LENGTH, cfg.SPLADE_TERMS, cfg.BLOCK])[:24]
    folder = cfg.WORK_DIR / "splade_index"
    folder.mkdir(exist_ok=True)
    names = {start: f"splade-{key}-{start}.npz" for start in range(0, len(shared.documents), cfg.BLOCK)}

    def ready():
        return {p.name: p for p in find_inputs(cfg, f"splade-{key}-*.npz")}

    def index_block(start, loaded, device):
        temp = folder / f"tmp-{start}.npz"
        sp.save_npz(temp, splade_vectors(cfg, shared.documents[start:start + cfg.BLOCK], loaded, device))
        temp.replace(folder / names[start])

    done = ready()
    run_jobs(cfg, lambda d: load_splade(cfg, d), [s for s, n in names.items() if n not in done], index_block, "SPLADE: lập chỉ mục")
    done = ready()
    by_term = sp.vstack([sp.load_npz(done[n]) for n in names.values()]).T.tocsr()
    queries = run_jobs(cfg, lambda d: load_splade(cfg, d), [[shared.english[k] for k in shared.keys]],
                       lambda texts, loaded, device: splade_vectors(cfg, texts, loaded, device), "SPLADE: truy vấn")[0]
    return {shared.keys[q]: top_positive(scores, cfg.DEPTH) for part in batches(np.arange(len(shared.keys)), 32)
            for q, scores in zip(part, (queries[part] @ by_term).toarray())}


def main():
    cfg = load_settings(**DEFAULTS)
    unknown = set(cfg.RETRIEVERS) - set(DEFAULTS["RETRIEVERS"])
    if unknown:
        raise ValueError(f"RETRIEVERS không hợp lệ: {unknown}")
    shared = load_shared(cfg)
    print("Thiết bị:", devices(cfg))
    if {"bm25", "bm25_rare"} & set(cfg.RETRIEVERS):
        index = Fts5Index(cfg, shared)
        found = dict(zip(shared.keys, index.query_many([shared.english[k] for k in shared.keys], cfg.DEPTH, rare=True)))
        for part, name in enumerate(("bm25", "bm25_rare")):
            if name in cfg.RETRIEVERS:
                write_branch(cfg, shared, name, "sparse", {k: v[part] for k, v in found.items()}, allow_empty=True, query="claim_en")
    if "bm25_prf" in cfg.RETRIEVERS:
        bm25 = SparseBM25(shared.documents)
        queries = bm25.rm3(bm25.queries([shared.english[k] for k in shared.keys]), cfg.PRF_DOCS, cfg.PRF_TERMS, cfg.PRF_ALPHA)
        write_branch(cfg, shared, "bm25_prf", "sparse", dict(zip(shared.keys, bm25.search(queries, cfg.DEPTH))), allow_empty=True,
                     query="claim_en", prf=[cfg.PRF_DOCS, cfg.PRF_TERMS, cfg.PRF_ALPHA])
        del bm25
        gc.collect()
    if "splade" in cfg.RETRIEVERS:
        write_branch(cfg, shared, "splade", "sparse", splade(cfg, shared), allow_empty=True, query="claim_en",
                     model=signature(cfg, "splade"), max_length=cfg.SPLADE_LENGTH, kept_terms=cfg.SPLADE_TERMS)


if __name__ == "__main__":
    run_main(main)
