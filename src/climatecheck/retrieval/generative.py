"""Notebook 05 · Generative Retrieval: LLM viết HyDE, nhiều cách diễn đạt và mệnh đề con; sau đó tìm bằng dense và BM25.

Prompt chỉ có claim gốc và bản dịch của CHÍNH claim đó. LLM không được yêu cầu khôi phục claim tiếng Anh gốc, và văn bản sinh ra
chỉ dùng để tìm kiếm, không làm bằng chứng."""
import re

import numpy as np

from ..common.contract import write_branch
from ..common.encoders import corpus_vectors, encode_queries, rrf_merge, search, verify_vectors
from ..common.llm import generate
from ..common.models import devices, signature
from ..common.settings import load_settings, run_main, write_json
from ..common.shared import load_shared
from .lexical import SparseBM25

DEFAULTS = dict(
    RETRIEVERS=["hyde", "hyde_bm25", "multi_query", "decomposition"],
    ENCODER="jina",         # dùng lại vector corpus của notebook 02 nếu được gắn; nếu không sẽ mã hóa lại
    ENCODER_OVERRIDES={},
    N_QUERIES=4,            # số cách diễn đạt của multi_query
    MAX_SUBCLAIMS=3,
    CLAIM_REPEAT=5,         # hyde_bm25: trọng số của claim so với đoạn sinh ra (kiểu Query2doc)
    LLM_BATCH=16,
)
LANG_NAME = {"ar": "Levantine Arabic", "de": "German"}
CLAIM = "Claim ({lang}): {claim}\nEnglish translation: {english}\n\n"
PROMPTS = {
    "hyde": CLAIM + ("Write a short passage (about 120 words) in the style of a scientific abstract that reports evidence bearing on this claim. "
                     "Use precise scientific terminology. Do not mention the claim itself. Output only the passage."),
    "multi_query": CLAIM + ("Write {n} different English search queries that would find scientific abstracts supporting or refuting this claim. "
                            "Vary the terminology (technical terms, synonyms, measured variables). Keep the meaning of the claim. "
                            "Output one query per line, without numbering."),
    "decomposition": CLAIM + ("Split this claim into at most {n} short, self-contained English statements, each of which can be checked against a "
                              "scientific paper. If the claim makes a single statement, output it once. Do not add facts. "
                              "Output one statement per line, without numbering."),
}


def lines(text, limit):
    """Các dòng không trùng, đã bỏ số thứ tự và gạch đầu dòng."""
    found = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip(" \"'") for line in text.splitlines()]
    return list(dict.fromkeys(line for line in found if len(line) > 3))[:limit]


def write_texts(cfg, shared):
    """{loại: [danh sách đoạn sinh ra cho từng claim]}. Claim không sinh được gì thì danh sách rỗng."""
    limits = {"hyde": (None, 220), "multi_query": (cfg.N_QUERIES, 160), "decomposition": (cfg.MAX_SUBCLAIMS, 160)}
    texts = {}
    for kind in dict.fromkeys(name.removesuffix("_bm25") for name in cfg.RETRIEVERS):
        n, max_new = limits[kind]
        prompts = [PROMPTS[kind].format(lang=LANG_NAME[k[0]], claim=shared.claims[k], english=shared.english[k], n=n) for k in shared.keys]
        out = generate(cfg, kind, prompts, max_new, cfg.LLM_BATCH)
        texts[kind] = [[" ".join(t.split())] if t.strip() else [] for t in out] if kind == "hyde" else [lines(t, n) for t in out]
        print(f"{kind}: trung bình {np.mean([len(t) for t in texts[kind]]):.2f} đoạn mỗi claim, "
              f"{sum(not t for t in texts[kind])} claim không sinh được (chỉ dùng bản dịch)", flush=True)
    write_json(cfg.WORK_DIR / "generated_queries.json", {kind: [[*k, t] for k, t in zip(shared.keys, found)] for kind, found in texts.items()})
    return texts


def main():
    cfg = load_settings(**DEFAULTS)
    unknown = set(cfg.RETRIEVERS) - set(DEFAULTS["RETRIEVERS"])
    if unknown:
        raise ValueError(f"RETRIEVERS không hợp lệ: {unknown}")
    shared = load_shared(cfg)
    print("Thiết bị:", devices(cfg))
    texts = write_texts(cfg, shared)
    english = [shared.english[k] for k in shared.keys]
    info = {"llm": signature(cfg, "llm"), "prompts": "v5.0"}
    dense = [r for r in cfg.RETRIEVERS if r != "hyde_bm25"]
    if dense:
        folder = corpus_vectors(cfg, shared, cfg.ENCODER)
        verify_vectors(cfg, shared, cfg.ENCODER, folder)
        base = encode_queries(cfg, cfg.ENCODER, english).astype("float32")
    for kind in dense:
        if kind == "hyde":
            # Như HyDE gốc: trung bình vector của truy vấn và của đoạn giả định (mã hóa như một abstract).
            has = [i for i, t in enumerate(texts[kind]) if t]
            vectors = base.copy()
            if has:
                vectors[has] += encode_queries(cfg, cfg.ENCODER, [texts[kind][i][0] for i in has], "passage").astype("float32")
            rows, scores = search(cfg, folder, vectors, cfg.DEPTH)
            results = {k: (rows[i], scores[i]) for i, k in enumerate(shared.keys)}
        else:
            flat = [(i, t) for i, found in enumerate(texts[kind]) for t in found]
            vectors = np.concatenate([base, encode_queries(cfg, cfg.ENCODER, [t for _, t in flat]).astype("float32")]) if flat else base
            rows, _ = search(cfg, folder, vectors, cfg.DEPTH)
            rankings = [[rows[i]] for i in range(len(shared.keys))]  # bản dịch luôn là truy vấn đầu tiên
            for j, (i, _) in enumerate(flat, start=len(shared.keys)):
                rankings[i].append(rows[j])
            results = {k: rrf_merge(rankings[i], cfg.DEPTH) for i, k in enumerate(shared.keys)}
        write_branch(cfg, shared, kind, "generative", results, model=signature(cfg, cfg.ENCODER), **info)
    if "hyde_bm25" in cfg.RETRIEVERS:
        bm25 = SparseBM25(shared.documents)
        queries = cfg.CLAIM_REPEAT * bm25.queries(english) + bm25.queries([t[0] if t else "" for t in texts["hyde"]])
        write_branch(cfg, shared, "hyde_bm25", "generative", dict(zip(shared.keys, bm25.search(queries.tocsr(), cfg.DEPTH))),
                     allow_empty=True, claim_repeat=cfg.CLAIM_REPEAT, **info)


if __name__ == "__main__":
    run_main(main)
