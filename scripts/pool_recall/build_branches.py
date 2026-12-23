"""Tái tạo các nhánh truy hồi của v3 (view nllb13) trên máy local, cho claim train, từ cache Kaggle.
Lưu: corpus meta, claims, judgments, nhánh BM25/dense ở độ sâu DEPTH."""
import json, pickle, re, sqlite3, sys, unicodedata, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import pyarrow as pa
from transformers import AutoTokenizer, AutoModel

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
DEPTH = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
CACHE = ROOT / "outputs/results (1)/cc27-cache"
LABELS = ("Supports", "Refutes", "Not Enough Information")


def clean(v):
    return "" if v is None else " ".join(unicodedata.normalize("NFKC", str(v)).split())


t0 = time.time()
doc_ids, documents, titles = [], [], []
for part in sorted((ROOT / "data/raw/publications/train").glob("data-*.arrow")):
    with pa.memory_map(str(part)) as src:
        table = pa.ipc.open_stream(src).read_all().select(["abstract_id", "title", "abstract"])
    for aid, t, a in zip(*(table[c].to_pylist() for c in ("abstract_id", "title", "abstract"))):
        t, a = clean(t), clean(a)
        doc_ids.append(int(aid)); titles.append(t)
        documents.append(f"{t}. {a}" if t else a)
assert len(doc_ids) == 394269, len(doc_ids)
id_to_row = {a: i for i, a in enumerate(doc_ids)}
print("corpus", len(doc_ids), f"{time.time()-t0:.0f}s", flush=True)

queries, judgments = {}, defaultdict(dict)
for lang in ("ar", "de"):
    for split in ("train", "test"):
        for r in pq.read_table(ROOT / f"data/raw/claims/{lang}/{split}.parquet").to_pylist():
            key = (lang, r["claim_id"])
            queries[key] = clean(r["claim"])
            if split == "train":
                judgments[key][id_to_row[int(r["abstract_id"])]] = clean(r["annotation"])
train_keys = sorted(judgments)
trans = {(l, q): t for l, q, t in json.load(open(next(CACHE.glob("translations-*.json")), encoding="utf-8"))}
missing = [k for k in train_keys if k not in trans]
assert not missing, missing[:3]
print("train claims", len(train_keys))

# ---------- BM25 như 05_retrieval ----------
stopwords = set("a an and are as at be been but by for from has have in into is it its of on or that the their this to was were which with will would can could should they we you these those than then also about how what when there more most some such".split())
expansions = {"co2": "carbon dioxide", "ch4": "methane", "n2o": "nitrous oxide", "carbon dioxide": "co2",
              "methane": "ch4", "nitrous oxide": "n2o", "global warming": "climate change",
              "sea level rise": "sea level", "greenhouse gas": "ghg", "ghg": "greenhouse gas"}


def terms(text):
    return [s for s in re.findall(r"[a-z0-9]+", clean(text).lower()) if s not in stopwords]


db = sqlite3.connect(f"file:{next(CACHE.glob('bm25-*.sqlite'))}?mode=ro", uri=True)


def search(ws, tw, k):
    if not ws:
        return [], []
    expr = " OR ".join(f'"{w}"' for w in ws)
    found = db.execute("SELECT rowid, bm25(papers, ?, 1.0) FROM papers WHERE papers MATCH ? ORDER BY 2 LIMIT ?", (tw, expr, k)).fetchall()
    return [r - 1 for r, _ in found], [-s for _, s in found]


def lexical(text, k):
    normalized = clean(text).lower()
    extra = [a for p, a in expansions.items() if re.search(r"\b" + re.escape(p) + r"\b", normalized)]
    words = list(dict.fromkeys(terms(" ".join([normalized, *extra]))))[:64]
    if not words:
        return ([], []), ([], []), words
    marks = ",".join("?" for _ in words)
    dfs = dict(db.execute(f"SELECT term, doc FROM vocabulary WHERE term IN ({marks})", words))
    rare = sorted(dfs, key=lambda w: (dfs[w], w))[:8]
    return search(words, 2.0, k), (search(rare, 3.0, k) if len(rare) >= 3 else ([], [])), words


B = {"bm25": {}, "bm25rare": {}}
qwords = {}
for i, k in enumerate(train_keys):
    B["bm25"][k], B["bm25rare"][k], qwords[k] = lexical(trans[k], DEPTH)
    if i % 300 == 0:
        print("bm25", i, f"{time.time()-t0:.0f}s", flush=True)

# ---------- Dense e5 ----------
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-base", revision="ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610")
model = AutoModel.from_pretrained("intfloat/multilingual-e5-base", revision="ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610", torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()


@torch.inference_mode()
def encode(texts, bs=64):
    out = []
    for s in range(0, len(texts), bs):
        t = tok(texts[s:s + bs], padding=True, truncation=True, max_length=320, return_tensors="pt").to(dev)
        h = model(**t).last_hidden_state
        m = t.attention_mask.unsqueeze(-1)
        v = (h * m).sum(1, dtype=torch.float32) / m.sum(1).clamp(min=1)
        out.append(torch.nn.functional.normalize(v, dim=-1).cpu())
    return torch.cat(out)


edir = next(p for p in CACHE.glob("e5-*") if p.is_dir())
starts = sorted(int(p.stem) for p in edir.glob("*.npy"))
corpus = torch.from_numpy(np.concatenate([np.load(edir / f"{s}.npy") for s in starts])).to(dev)
corpus = torch.nn.functional.normalize(corpus.float(), dim=-1)
if dev == "cuda": corpus = corpus.half()
assert corpus.shape[0] == len(documents)
# kiểm tra căn chỉnh thứ tự corpus với vector cache
probe = [0, 1000, 123456, 394268]
pv = encode(["passage: " + documents[i] for i in probe]).to(dev).to(corpus.dtype)
print("cos(probe, cache):", (pv * corpus[probe]).sum(-1).float().cpu().numpy())


def dense(texts):
    q = encode(["query: " + t for t in texts]).to(dev).to(corpus.dtype)
    out = []
    for s in range(0, len(q), 128):
        sims = q[s:s + 128] @ corpus.T
        v, i = sims.float().topk(DEPTH, dim=-1)
        out += list(zip(i.cpu().tolist(), v.cpu().tolist()))
    return out


B["dense_orig"] = dict(zip(train_keys, dense([queries[k] for k in train_keys])))
B["dense"] = dict(zip(train_keys, dense([trans[k] for k in train_keys])))
print("dense done", f"{time.time()-t0:.0f}s", flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "wb") as f:
    pickle.dump(dict(doc_ids=doc_ids, doc_len=[len(d.split()) for d in documents], titles=titles,
                     queries=queries, trans=trans, judgments=dict(judgments), train_keys=train_keys,
                     branches=B, qwords=qwords), f)
print("saved", OUT)
