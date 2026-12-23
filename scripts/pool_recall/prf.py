"""Thử pseudo-relevance feedback (PRF) cho BM25 (RM3 đơn giản) và dense (Rocchio) trên train.
Không dùng nhãn khi sinh truy vấn mở rộng; chỉ dùng nhãn để đo recall."""
import json, math, pickle, re, sqlite3, sys, time, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow as pa
import torch

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(sys.argv[1]); PKL = sys.argv[2]; OUT = sys.argv[3]
CACHE = ROOT / "outputs/results (1)/cc27-cache"
D = pickle.load(open(PKL, "rb"))
B, J, keys, doc_ids = D["branches"], D["judgments"], D["train_keys"], D["doc_ids"]
gold = {k: {i for i, l in J[k].items() if l in ("Supports", "Refutes")} for k in keys}
keys = [k for k in keys if gold[k]]
W0 = {"bm25": .3, "bm25rare": .1, "dense_orig": .33, "dense": .27}


def clean(v):
    return "" if v is None else " ".join(unicodedata.normalize("NFKC", str(v)).split())


documents = []
for part in sorted((ROOT / "data/raw/publications/train").glob("data-*.arrow")):
    with pa.memory_map(str(part)) as src:
        t = pa.ipc.open_stream(src).read_all().select(["title", "abstract"])
    for ti, a in zip(t["title"].to_pylist(), t["abstract"].to_pylist()):
        ti, a = clean(ti), clean(a)
        documents.append(f"{ti}. {a}" if ti else a)
print("docs", len(documents), flush=True)


def fuse(views, limit=280, rrf_k=40, quota=35):
    sc = defaultdict(float)
    for w, r in views:
        for n, i in enumerate(r, 1):
            sc[i] += w / (rrf_k + n)
    fused = sorted(sc, key=lambda i: (-sc[i], doc_ids[i]))
    sel = set(i for _, r in views for i in r[:quota])
    for i in fused:
        if len(sel) >= limit:
            break
        sel.add(i)
    return [i for i in fused if i in sel]


def views_of(k, br):
    rare, full = br["bm25rare"][k][0][:600], br["bm25"][k][0][:600]
    v = [(W0["dense_orig"], br["dense_orig"][k][0][:600])]
    v += [(W0["bm25"], full), (W0["bm25rare"], rare)] if rare else [(W0["bm25"] + W0["bm25rare"], full)]
    v.append((W0["dense"], br["dense"][k][0][:600]))
    return v


def rec(ranks, cut, ks):
    return float(np.mean([len(set(ranks[k][:cut]) & gold[k]) / len(gold[k]) for k in ks]))


def report(br, extra_views=None):
    res = {}
    for l in ("ar", "de"):
        ks = [k for k in keys if k[0] == l]
        res[l] = {}
        for c in (280, 600):
            ranks = {}
            for k in ks:
                v = views_of(k, br) + (extra_views(k) if extra_views else [])
                ranks[k] = fuse(v, limit=c)
            res[l][f"fused@{c}"] = round(rec(ranks, c, ks), 4)
    return res


out = {"baseline": report(B)}
base_pool = {k: fuse(views_of(k, B)) for k in keys}

# ---------- BM25 RM3 đơn giản: thêm 10 từ có tf·idf cao nhất trong top-10 pool fused ----------
stop = set("a an and are as at be been but by for from has have in into is it its of on or that the their this to was were which with will would can could should they we you these those than then also about how what when there more most some such our we using used based between during study results show data".split())
db = sqlite3.connect(f"file:{next(CACHE.glob('bm25-*.sqlite'))}?mode=ro", uri=True)
N = len(documents)
dfcache = {}


def df(ws):
    need = [w for w in ws if w not in dfcache]
    for s in range(0, len(need), 500):
        part = need[s:s + 500]
        got = dict(db.execute(f"SELECT term, doc FROM vocabulary WHERE term IN ({','.join('?' * len(part))})", part))
        dfcache.update({w: got.get(w, 0) for w in part})
    return {w: dfcache[w] for w in ws}


def toks(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in stop and len(w) > 2 and not w.isdigit()]


def search(ws, tw, k=600):
    if not ws:
        return []
    expr = " OR ".join(f'"{w}"' for w in ws)
    return [r - 1 for r, _ in db.execute("SELECT rowid, bm25(papers, ?, 1.0) FROM papers WHERE papers MATCH ? ORDER BY 2 LIMIT ?", (tw, expr, k)).fetchall()]


t0 = time.time()
prf_bm25 = {}
for n, k in enumerate(keys):
    tf = Counter()
    for i in base_pool[k][:10]:
        tf.update(set(toks(documents[i])))  # số tài liệu top-10 chứa từ
    cand = [w for w, c in tf.items() if c >= 3]
    d = df(cand)
    scored = sorted(cand, key=lambda w: -(tf[w] * math.log((N + 1) / (d[w] + 1))))
    qw = D["qwords"][k]
    new = [w for w in scored if w not in qw][:10]
    prf_bm25[k] = search(list(dict.fromkeys(qw + new))[:74], 2.0)
    if n % 300 == 0:
        print("prf bm25", n, f"{time.time()-t0:.0f}s", flush=True)
out["bm25_prf_branch_recall@600"] = {l: rec(prf_bm25, 600, [k for k in keys if k[0] == l]) for l in ("ar", "de")}
out["bm25_branch_recall@600"] = {l: rec({k: B["bm25"][k][0] for k in keys}, 600, [k for k in keys if k[0] == l]) for l in ("ar", "de")}
out["add_bm25_prf_branch"] = report(B, lambda k: [(0.2, prf_bm25[k])])
B2 = dict(B); B2["bm25"] = {k: (prf_bm25[k], None) for k in keys} | {k: v for k, v in B["bm25"].items() if k not in prf_bm25}
out["replace_bm25_with_prf"] = report(B2)
print(json.dumps(out, indent=1), flush=True)

# ---------- Dense Rocchio: q' = q + beta * mean(vector top-m của pool fused) ----------
edir = next(p for p in CACHE.glob("e5-*") if p.is_dir())
starts = sorted(int(p.stem) for p in edir.glob("*.npy"))
corpus = torch.from_numpy(np.concatenate([np.load(edir / f"{s}.npy") for s in starts]).astype("float32"))
corpus = torch.nn.functional.normalize(corpus, dim=-1)
# vector truy vấn ban đầu: tái tạo từ top-1 hướng? Không có; dùng lại encode e5
from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-base", revision="ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610")
model = AutoModel.from_pretrained("intfloat/multilingual-e5-base", revision="ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610").eval()


@torch.inference_mode()
def encode(texts, bs=64):
    o = []
    for s in range(0, len(texts), bs):
        t = tok(texts[s:s + bs], padding=True, truncation=True, max_length=320, return_tensors="pt")
        h = model(**t).last_hidden_state; m = t.attention_mask.unsqueeze(-1)
        o.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), dim=-1))
    return torch.cat(o)


for kind, texts in (("dense", [D["trans"][k] for k in keys]), ("dense_orig", [D["queries"][k] for k in keys])):
    q = encode(["query: " + t for t in texts])
    for m_, beta in ((5, 0.5), (10, 1.0)):
        fb = torch.stack([corpus[base_pool[k][:m_]].mean(0) for k in keys])
        q2 = torch.nn.functional.normalize(q + beta * fb, dim=-1)
        res = {}
        for s in range(0, len(keys), 128):
            _, idx = (q2[s:s + 128] @ corpus.T).topk(600, dim=-1)
            for k, row in zip(keys[s:s + 128], idx.tolist()):
                res[k] = row
        name = f"{kind}_rocchio_m{m_}_b{beta}"
        out[name + "_branch_recall@600"] = {l: rec(res, 600, [k for k in keys if k[0] == l]) for l in ("ar", "de")}
        B3 = dict(B); B3[kind] = {k: (res[k], None) for k in keys}
        out[name + "_replace_fused"] = report(B3)
        print(name, out[name + "_branch_recall@600"], out[name + "_replace_fused"], flush=True)

json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(out, indent=1))
