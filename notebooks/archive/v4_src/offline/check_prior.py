"""So PriorIndex của notebook v4 (06_pool) với FoldFeatures offline trên dữ liệu thật."""
import sys, re, numpy as np
from collections import defaultdict
sys.path.insert(0, 'notebooks/archive/v4_src/offline')
from experiments import Data, FoldFeatures
from load_cache import LABELS, N_FOLDS
from sklearn.feature_extraction.text import TfidfVectorizer
d = Data('outputs/results (1)/v3_store/features.parquet', 'data/raw', 'outputs/results (1)/cc27-cache')
src = open('notebooks/archive/v4_src/06_pool.py', encoding='utf-8').read()
cls = src[src.index('class PriorIndex'):src.index('labels_of_claim = defaultdict(dict)')]
g = dict(np=np, defaultdict=defaultdict, TfidfVectorizer=TfidfVectorizer, LABELS=LABELS, N_FOLDS=N_FOLDS,
         train_keys=d.train_keys, judgments=d.judgments, english=d.english, CLAIM_ORDER=d.keys, LANGUAGES=("ar", "de"),
         FOLD={k[1]: f for k, f in d.key_fold.items() if f >= 0}, SPLIT=d.split, doc_ids=None)
exec(cls, g)
P = g['PriorIndex'](20)
ff = FoldFeatures(d, 20)
rows = list(zip(d.row_key, d.docs.tolist()))
for outer in (None, 0, 3):
    a = P.columns(rows, outer); b = ff.columns(outer)
    print(outer, {c: (float(np.abs(a[c] - b[c]).max()), int((np.abs(a[c] - b[c]) > 1e-5).sum())) for c in P.COLUMNS})
