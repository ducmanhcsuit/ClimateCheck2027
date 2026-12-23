"""Notebook 03 · Graph Retrieval: đồ thị abstract - thực thể và Personalized PageRank (chỉ cần CPU).

Thực thể = từ khóa, khái niệm, chủ đề OpenAlex của corpus. Tên thực thể được dò lại trong mọi abstract và trong claim, nên
abstract thiếu metadata vẫn nối được vào đồ thị. Mầm của PageRank: thực thể có trong claim + top BM25 của claim."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

from ..common.contract import write_branch
from ..common.settings import batches, check_budget, load_settings, run_main
from ..common.shared import load_shared
from .lexical import STOPWORDS, Fts5Index, top_positive, unit_rows

DEFAULTS = dict(
    MIN_DF=3,            # bỏ thực thể xuất hiện trong ít hơn MIN_DF abstract
    MAX_DF=0.05,         # bỏ thực thể quá chung (có trong hơn 5% corpus)
    MAX_WORDS=4,         # độ dài tối đa của tên thực thể khi dò trong văn bản
    METADATA_BONUS=1.0,  # cộng thêm vào cạnh khi OpenAlex đã gắn thực thể cho abstract
    SEED_DOCS=20,        # số abstract BM25 làm mầm
    SEED_SHARE=0.5,      # phần khối lượng mầm đặt vào abstract BM25; còn lại đặt vào thực thể trong claim
    RESTART=0.5,         # xác suất quay về mầm
    STEPS=10,
    HUB_PENALTY=0.5,     # chia điểm cho (bậc abstract)^HUB_PENALTY để abstract nhiều thực thể không lấn át
    THREADS=4,
)


def entity_graph(cfg, shared):
    """(ma trận abstract × thực thể có trọng số, ma trận claim × thực thể)."""
    from sklearn.feature_extraction.text import CountVectorizer
    tokenize = CountVectorizer(token_pattern=r"[a-z0-9]+").build_analyzer()
    names, normalized, rows, cols = {}, {}, [], []
    for i, entities in enumerate(shared.entities()):
        for raw in entities:
            if raw not in normalized:
                normalized[raw] = " ".join(tokenize(raw))
            if normalized[raw]:
                rows.append(i)
                cols.append(names.setdefault(normalized[raw], len(names)))
    if not names:
        raise ValueError("Corpus không có từ khóa/khái niệm OpenAlex nên không dựng được đồ thị thực thể")
    n = len(shared.documents)
    tagged = sp.csr_matrix((np.ones(len(rows), "float32"), (rows, cols)), shape=(n, len(names)))
    tagged.data[:] = 1  # một thực thể được gắn nhiều lần (từ khóa lẫn khái niệm) chỉ tính một
    order = sorted(w for w in names if len(w.split()) <= cfg.MAX_WORDS and len(w) > 2 and w not in STOPWORDS)
    print(f"{len(names):,} thực thể, dò {len(order):,} tên trong văn bản…", flush=True)
    matcher = CountVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=(1, cfg.MAX_WORDS), vocabulary=order, dtype=np.float32)
    to_all = sp.csr_matrix((np.ones(len(order), "float32"), (np.arange(len(order)), [names[w] for w in order])), shape=(len(order), len(names)))
    mentions = (matcher.transform(shared.documents) @ to_all).tocsr()
    claims = (matcher.transform([shared.english[k] for k in shared.keys]) @ to_all).tocsc()
    mentions.data = 1 + np.log(mentions.data)
    graph = (mentions + cfg.METADATA_BONUS * tagged).tocsc()
    df = np.diff(graph.indptr)
    keep = np.flatnonzero((df >= cfg.MIN_DF) & (df <= cfg.MAX_DF * n))
    idf = sp.diags(np.log(n / df[keep]).astype("float32"))
    graph, claims = (graph[:, keep] @ idf).tocsr(), (claims[:, keep] @ idf).tocsr()
    print(f"Đồ thị: {n:,} abstract × {len(keep):,} thực thể, {graph.nnz:,} cạnh; "
          f"{(np.diff(graph.indptr) == 0).mean():.1%} abstract không có cạnh, "
          f"{(np.diff(claims.indptr) == 0).mean():.1%} claim không có thực thể", flush=True)
    return graph, claims


def pagerank(cfg, shared, graph, claims, seeds):
    """Personalized PageRank trên đồ thị hai phía, tính theo lô claim. Trả về {claim: (dòng corpus, điểm)}."""
    to_entity, to_doc = unit_rows(graph).T.tocsr(), unit_rows(graph.T.tocsr()).T.tocsr()
    degree = np.maximum(np.asarray(graph.sum(1)).ravel(), 1e-6) ** cfg.HUB_PENALTY
    claims, n_docs = unit_rows(claims), graph.shape[0]

    def solve(part):
        check_budget(cfg, "PageRank")
        p_entity = claims[part].toarray().T.astype("float32")
        p_doc = np.zeros((n_docs, len(part)), dtype="float32")
        for j, q in enumerate(part):
            docs = seeds[shared.keys[q]]
            if len(docs):
                weight = 1 / np.arange(1, len(docs) + 1)
                p_doc[docs, j] = weight / weight.sum()
        # Claim thiếu một loại mầm thì dồn toàn bộ khối lượng sang loại còn lại.
        share = np.where(p_entity.sum(0) == 0, 1.0, np.where(p_doc.sum(0) == 0, 0.0, cfg.SEED_SHARE)).astype("float32")
        p_doc, p_entity = p_doc * share, p_entity * (1 - share)
        doc, entity = p_doc, p_entity
        for _ in range(cfg.STEPS):
            doc, entity = (cfg.RESTART * p_doc + (1 - cfg.RESTART) * (to_doc @ entity),
                           cfg.RESTART * p_entity + (1 - cfg.RESTART) * (to_entity @ doc))
        return [(shared.keys[q], top_positive(doc[:, j] / degree, cfg.DEPTH)) for j, q in enumerate(part)]

    with ThreadPoolExecutor(cfg.THREADS) as pool:
        return dict(pair for part in pool.map(solve, batches(np.arange(len(shared.keys)), 32)) for pair in part)


def main():
    cfg = load_settings(**DEFAULTS)
    shared = load_shared(cfg)
    index = Fts5Index(cfg, shared)
    seeds = {k: full[0] for k, (full, _) in zip(shared.keys, index.query_many([shared.english[k] for k in shared.keys], cfg.SEED_DOCS))}
    graph, claims = entity_graph(cfg, shared)
    write_branch(cfg, shared, "graph_ppr", "graph", pagerank(cfg, shared, graph, claims, seeds), allow_empty=True, query="claim_en",
                 settings={name: getattr(cfg, name) for name in DEFAULTS if name != "THREADS"})


if __name__ == "__main__":
    run_main(main)
