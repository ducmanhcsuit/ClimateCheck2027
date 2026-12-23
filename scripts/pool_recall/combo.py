"""Fusion học được (logreg, union độ sâu 1000) có/không thêm nhánh PRF; đo recall và độ chồng lấp với pool hiện tại."""
import json, math, pickle, random, re, sqlite3, sys, time, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pyarrow as pa, torch
from sklearn.linear_model import LogisticRegression

ROOT = Path(sys.argv[1]); D = pickle.load(open(sys.argv[2], "rb")); OUT = sys.argv[3]
CACHE = ROOT / "outputs/results (1)/cc27-cache"
B, J, keys, doc_ids = D["branches"], D["judgments"], D["train_keys"], D["doc_ids"]
gold = {k: {i for i, l in J[k].items() if l in ("Supports", "Refutes")} for k in keys}
keys = [k for k in keys if gold[k]]
W0 = {"bm25": .3, "bm25rare": .1, "dense_orig": .33, "dense": .27}
DEPTH = 1000

def clean(v): return "" if v is None else " ".join(unicodedata.normalize("NFKC", str(v)).split())

def rrf_pool(k, limit=280, quota=35):
    rare, full = B["bm25rare"][k][0][:600], B["bm25"][k][0][:600]
    views = [(W0["dense_orig"], B["dense_orig"][k][0][:600])]
    views += [(W0["bm25"], full), (W0["bm25rare"], rare)] if rare else [(W0["bm25"] + W0["bm25rare"], full)]
    views.append((W0["dense"], B["dense"][k][0][:600]))
    sc = defaultdict(float)
    for w, r in views:
        for n, i in enumerate(r, 1): sc[i] += w / (40 + n)
    fused = sorted(sc, key=lambda i: (-sc[i], doc_ids[i]))
    sel = set(i for _, r in views for i in r[:quota])
    for i in fused:
        if len(sel) >= limit: break
        sel.add(i)
    return [i for i in fused if i in sel]

base = {k: rrf_pool(k) for k in keys}
docs = []
for part in sorted((ROOT / "data/raw/publications/train").glob("data-*.arrow")):
    with pa.memory_map(str(part)) as src:
        t = pa.ipc.open_stream(src).read_all().select(["title", "abstract"])
    for ti, a in zip(t["title"].to_pylist(), t["abstract"].to_pylist()):
        ti, a = clean(ti), clean(a); docs.append(f"{ti}. {a}" if ti else a)
# BM25 PRF (như prf.py), độ sâu 1000, có điểm
stop = set("a an and are as at be been but by for from has have in into is it its of on or that the their this to was were which with will would can could should they we you these those than then also about how what when there more most some such our we using used based between during study results show data".split())
db = sqlite3.connect(f"file:{next(CACHE.glob('bm25-*.sqlite'))}?mode=ro", uri=True)
N = len(docs); dfc = {}
def df(ws):
    need = [w for w in ws if w not in dfc]
    for s in range(0, len(need), 500):
        p = need[s:s+500]; got = dict(db.execute(f"SELECT term, doc FROM vocabulary WHERE term IN ({','.join('?'*len(p))})", p))
        dfc.update({w: got.get(w, 0) for w in p})
    return {w: dfc[w] for w in ws}
def toks(t): return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in stop and len(w) > 2 and not w.isdigit()]
t0 = time.time(); PRF = {}
for n, k in enumerate(keys):
    tf = Counter()
    for i in base[k][:10]: tf.update(set(toks(docs[i])))
    cand = [w for w, c in tf.items() if c >= 3]; d = df(cand)
    new = [w for w in sorted(cand, key=lambda w: -(tf[w] * math.log((N + 1) / (d[w] + 1)))) if w not in D["qwords"][k]][:10]
    ws = list(dict.fromkeys(D["qwords"][k] + new))[:74]
    found = db.execute("SELECT rowid, bm25(papers, 2.0, 1.0) FROM papers WHERE papers MATCH ? ORDER BY 2 LIMIT ?", (" OR ".join(f'"{w}"' for w in ws), DEPTH)).fetchall() if ws else []
    PRF[k] = ([r - 1 for r, _ in found], [-s for _, s in found])
    if n % 400 == 0: print("prf", n, f"{time.time()-t0:.0f}s", flush=True)
del docs
# Rocchio cho dense_orig (m=10, beta=1), độ sâu 1000, có điểm
edir = next(p for p in CACHE.glob("e5-*") if p.is_dir())
corpus = torch.cat([torch.nn.functional.normalize(torch.from_numpy(np.load(edir / f"{s}.npy").astype("float32")), dim=-1)
                    for s in sorted(int(p.stem) for p in edir.glob("*.npy"))])
from transformers import AutoTokenizer, AutoModel
rev = "ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610"
tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-base", revision=rev); model = AutoModel.from_pretrained("intfloat/multilingual-e5-base", revision=rev).eval()
@torch.inference_mode()
def enc(texts, bs=64):
    o = []
    for s in range(0, len(texts), bs):
        t = tok(texts[s:s+bs], padding=True, truncation=True, max_length=320, return_tensors="pt")
        h = model(**t).last_hidden_state; m = t.attention_mask.unsqueeze(-1)
        o.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), dim=-1))
    return torch.cat(o)
q = enc(["query: " + D["queries"][k] for k in keys])
q = torch.nn.functional.normalize(q + torch.stack([corpus[base[k][:10]].mean(0) for k in keys]), dim=-1)
ROC = {}
for s in range(0, len(keys), 64):
    v, i = (q[s:s+64] @ corpus.T).topk(DEPTH, dim=-1)
    for k, ii, vv in zip(keys[s:s+64], i.tolist(), v.tolist()): ROC[k] = (ii, vv)
del corpus
B["bm25prf"], B["dense_orig_roc"] = PRF, ROC
print("branches ready", f"{time.time()-t0:.0f}s", flush=True)

ids = sorted({k[1] for k in keys}); random.Random(27).shuffle(ids); fold = {q_: i % 5 for i, q_ in enumerate(ids)}
def feats(k, BL):
    pos = {b: {d: n for n, d in enumerate(B[b][k][0][:DEPTH])} for b in BL}
    cand = sorted(set().union(*(pos[b] for b in BL))); rows = []
    for i in cand:
        f = []
        for b in BL:
            s = B[b][k][1][:DEPTH]
            if i in pos[b]:
                n = pos[b][i]; f += [np.log1p(n + 1), 1.0, s[n], s[n] - s[0], 1 / (41 + n)]
            else:
                f += [np.log1p(DEPTH + 1), 0.0, (s[-1] if s else 0), (s[-1] - s[0]) if s else 0, 0.0]
        f += [1.0 if not B["bm25rare"][k][0] else 0.0, np.log1p(D["doc_len"][i]), 1.0 if k[0] == "ar" else 0.0]
        rows.append(f)
    return cand, np.asarray(rows, dtype="float32")
out = {}
for name, BL in {"4br": ("bm25", "bm25rare", "dense_orig", "dense"),
                 "4br+roc": ("bm25", "bm25rare", "dense_orig", "dense", "dense_orig_roc"),
                 "4br+prf+roc": ("bm25", "bm25rare", "dense_orig", "dense", "dense_orig_roc", "bm25prf")}.items():
    FE = {k: feats(k, BL) for k in keys}; learned = {}
    for f in range(5):
        tr = [k for k in keys if fold[k[1]] != f]; te = [k for k in keys if fold[k[1]] == f]
        X = np.concatenate([FE[k][1] for k in tr]); y = np.concatenate([[c in gold[k] for c in FE[k][0]] for k in tr])
        mu, sd = X.mean(0), X.std(0) + 1e-6
        m = LogisticRegression(max_iter=3000).fit((X - mu) / sd, y)
        for k in te:
            p = m.predict_proba((FE[k][1] - mu) / sd)[:, 1]; learned[k] = [FE[k][0][j] for j in np.argsort(-p)]
    res = {}
    for l in ("ar", "de"):
        ks = [k for k in keys if k[0] == l]
        res[l] = {c: round(float(np.mean([len(set(learned[k][:c]) & gold[k]) / len(gold[k]) for k in ks])), 4) for c in (100, 280, 400, 600)}
        res[l]["zero_gold@280"] = sum(1 for k in ks if not set(learned[k][:280]) & gold[k])
        res[l]["zero_gold@400"] = sum(1 for k in ks if not set(learned[k][:400]) & gold[k])
    res["new_pairs_vs_current_pool280"] = {c: round(float(np.mean([len(set(learned[k][:c]) - set(base[k])) for k in keys])), 1) for c in (280, 400, 600)}
    out[name] = res; print(name, res, flush=True)
    del FE
json.dump(out, open(OUT, "w"), indent=1)
