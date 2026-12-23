"""Hai chỉ mục BM25 dùng chung: FTS5 (đúng nhánh BM25 của V4) và ma trận thưa (cho truy vấn có trọng số)."""
import re
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import cached_property

import numpy as np
import scipy.sparse as sp

from ..common.settings import batches, find_inputs

STOPWORDS = set("a an and are as at be been but by for from has have in into is it its of on or that the their this to was were which with will would can could should they we you these those than then also about how what when there more most some such".split())
EXPANSIONS = {"co2": "carbon dioxide", "ch4": "methane", "n2o": "nitrous oxide", "carbon dioxide": "co2",
              "methane": "ch4", "nitrous oxide": "n2o", "global warming": "climate change",
              "sea level rise": "sea level", "greenhouse gas": "ghg", "ghg": "greenhouse gas"}


def terms(text):
    return [s for s in re.findall(r"[a-z0-9]+", text.lower()) if s not in STOPWORDS]


def top_positive(scores, depth):
    """(dòng, điểm) của `depth` điểm dương cao nhất, hòa thì theo số dòng."""
    top = np.argpartition(-scores, depth - 1)[:depth] if depth < len(scores) else np.arange(len(scores))
    top = top[np.lexsort((top, -scores[top]))]
    top = top[scores[top] > 0]
    return top, scores[top]


class Fts5Index:
    """BM25 của SQLite FTS5 trên (tiêu đề, văn bản), có Porter stemming. Công thức và tham số giữ đúng như V4."""

    def __init__(self, cfg, shared):
        name = f"bm25-{shared.manifest['corpus_key'][:24]}.sqlite"
        found = find_inputs(cfg, name)
        self.path = found[0] if found else cfg.WORK_DIR / name
        if not found:
            print("Dựng chỉ mục BM25 (FTS5)…", flush=True)
            temp = self.path.with_suffix(".tmp")
            temp.unlink(missing_ok=True)
            with closing(sqlite3.connect(temp)) as db:
                db.execute("CREATE VIRTUAL TABLE papers USING fts5(title, body, content='', tokenize='porter unicode61')")
                db.executemany("INSERT INTO papers(rowid,title,body) VALUES (?,?,?)",
                               ((i + 1, t, d) for i, (t, d) in enumerate(zip(shared.titles, shared.documents))))
                db.execute("INSERT INTO papers(papers) VALUES ('optimize')")
                db.execute("CREATE VIRTUAL TABLE vocabulary USING fts5vocab(papers, 'row')")
                db.commit()
            temp.replace(self.path)
        self.local = threading.local()

    @property
    def db(self):
        """Mỗi luồng một kết nối. Input của Kaggle chỉ đọc; immutable để SQLite không tìm cách tạo tệp phụ."""
        if not hasattr(self.local, "db"):
            self.local.db = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
            self.local.db.execute("PRAGMA mmap_size = 1073741824")
        return self.local.db

    @cached_property
    def df(self):
        """{từ: số abstract chứa từ}. Đọc cả bảng một lần: tra từng claim làm mỗi truy vấn chậm gấp đôi và không song song được."""
        return dict(self.db.execute("SELECT term, doc FROM vocabulary"))

    def _search(self, words, title_weight, depth):
        if not words:
            return [], []
        found = self.db.execute("SELECT rowid, bm25(papers, ?, 1.0) FROM papers WHERE papers MATCH ? ORDER BY 2 LIMIT ?",
                                (title_weight, " OR ".join(f'"{w}"' for w in words), depth)).fetchall()
        return [r - 1 for r, _ in found], [-s for _, s in found]

    def query_many(self, texts, depth, rare=False):
        """[query(text)] theo thứ tự, chạy song song (SQLite nhả GIL khi tìm)."""
        if rare:
            self.df  # đọc từ vựng một lần trước khi chia luồng
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            return list(pool.map(lambda text: self.query(text, depth, rare), texts))

    def query(self, text, depth, rare=False):
        """(nhánh đầy đủ, nhánh 8 từ hiếm nhất nếu rare=True). Nhánh từ hiếm trống khi claim có dưới 3 từ trong từ vựng."""
        normalized = text.lower()
        extra = [alias for phrase, alias in EXPANSIONS.items() if re.search(r"\b" + re.escape(phrase) + r"\b", normalized)]
        words = list(dict.fromkeys(terms(" ".join([normalized, *extra]))))[:64]
        if not words:
            return ([], []), ([], [])
        full = self._search(words, 2.0, depth)
        if not rare:
            return full, ([], [])
        rarest = sorted((w for w in words if w in self.df), key=lambda w: (self.df[w], w))[:8]
        return full, (self._search(rarest, 3.0, depth) if len(rarest) >= 3 else ([], []))


def unit_rows(m):
    """Chia mỗi dòng cho tổng của nó."""
    total = np.asarray(m.sum(1)).ravel()
    return (sp.diags((1 / np.where(total > 0, total, 1)).astype("float32")) @ m).tocsr()


class SparseBM25:
    """BM25 dạng ma trận abstract × từ. Truy vấn là vector trọng số, nên dùng được cho RM3 và Query2doc."""

    def __init__(self, documents, k1=1.2, b=0.75, min_df=2):
        from sklearn.feature_extraction.text import CountVectorizer
        print("Dựng ma trận BM25…", flush=True)
        self.vectorizer = CountVectorizer(token_pattern=r"[a-z0-9]+", stop_words=sorted(STOPWORDS), min_df=min_df, dtype=np.float32)
        self.counts = self.vectorizer.fit_transform(documents).tocsr()
        lengths = np.asarray(self.counts.sum(1)).ravel()
        df = np.bincount(self.counts.indices, minlength=self.counts.shape[1])
        self.idf = np.log(1 + (len(documents) - df + 0.5) / (df + 0.5)).astype("float32")
        weights = self.counts.copy()
        norm = np.repeat(k1 * (1 - b + b * lengths / lengths.mean()), np.diff(weights.indptr)).astype("float32")
        weights.data = self.idf[weights.indices] * weights.data * (k1 + 1) / (weights.data + norm)
        self.by_term = weights.T.tocsr()

    def queries(self, texts):
        return self.vectorizer.transform(texts).tocsr()

    def search(self, queries, depth, batch=32):
        """queries: ma trận thưa (n, từ vựng). Trả về [(dòng corpus, điểm)]."""
        return [top_positive(scores, depth) for rows in batches(np.arange(queries.shape[0]), batch)
                for scores in (queries[rows] @ self.by_term).toarray()]

    def rm3(self, queries, feedback_docs, feedback_terms, alpha):
        """Mở rộng truy vấn kiểu RM3 từ top `feedback_docs` của chính BM25 (không dùng nhãn). alpha: trọng số truy vấn gốc."""
        expanded = []
        for docs, scores in self.search(queries, feedback_docs):
            if not len(docs):
                expanded.append(sp.csr_matrix((1, queries.shape[1]), dtype="float32"))
                continue
            weight = sp.csr_matrix((scores / scores.sum())[None, :].astype("float32"))
            # Nhân idf để từ chung (study, results...) không chiếm chỗ của từ đặc trưng.
            model = (weight @ unit_rows(self.counts[docs])).multiply(self.idf[None, :]).tocsr()
            if model.nnz > feedback_terms:
                model.data[model.data < np.partition(model.data, -feedback_terms)[-feedback_terms]] = 0
                model.eliminate_zeros()
            expanded.append(unit_rows(model))
        return (alpha * unit_rows(queries) + (1 - alpha) * sp.vstack(expanded)).tocsr().astype("float32")
