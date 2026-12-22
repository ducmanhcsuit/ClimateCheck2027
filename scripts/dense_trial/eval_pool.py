"""Recall pool trên train (scheme A) khi thêm nhánh dense mới. Mọi thứ học được đều CV 5 fold theo claim_id, cùng fold với notebook.
    python -I eval_pool.py <branches.pkl> [thư mục vector model có branches.pkl]"""
import site, sys
site.addsitedir(site.getusersitepackages()); sys.stdout.reconfigure(encoding='utf-8')
import json, pickle, random
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

D = pickle.load(open(sys.argv[1], "rb")); B, J, ids = D["branches"], D["judgments"], D["doc_ids"]
ALL = D["train_keys"]; gold = {k: {i for i, l in J[k].items() if l in ("Supports", "Refutes")} for k in ALL}
keys = [k for k in ALL if gold[k]]; DEPTH = 1000
q = sorted({k[1] for k in ALL}); random.Random(27).shuffle(q); fold = {c: i % 5 for i, c in enumerate(q)}  # = FOLD của notebook
NEW = []
if len(sys.argv) > 2:
    folder = Path(sys.argv[2]); X = pickle.load(open(folder / "branches.pkl", "rb"))
    for kind in ("en", "orig"):
        B[f"{folder.name}_{kind}"] = X[kind]; NEW.append(f"{folder.name}_{kind}")
OLD = ["bm25", "bm25rare", "dense_orig", "dense"]
W0 = {"bm25": .3, "bm25rare": .1, "dense_orig": .33, "dense": .27}


def rec(r, c, fn=np.mean):
    return {l: round(float(np.mean([len(set(r[k][:c]) & gold[k]) / len(gold[k]) for k in keys if k[0] == l])), 4) for l in ("ar", "de")}


def base_pool(k, limit=280, quota=35):
    rare, full = B["bm25rare"][k][0][:600], B["bm25"][k][0][:600]
    v = [(W0["dense_orig"], B["dense_orig"][k][0][:600])]
    v += [(W0["bm25"], full), (W0["bm25rare"], rare)] if rare else [(.4, full)]
    v.append((W0["dense"], B["dense"][k][0][:600])); sc = defaultdict(float)
    for w, r in v:
        for n, i in enumerate(r, 1): sc[i] += w / (40 + n)
    f = sorted(sc, key=lambda i: (-sc[i], ids[i])); sel = {i for _, r in v for i in r[:quota]}
    for i in f:
        if len(sel) >= limit: break
        sel.add(i)
    return [i for i in f if i in sel]


def feats(k, BL):
    pos = [{d: n for n, d in enumerate(B[b][k][0][:DEPTH])} for b in BL]
    cand = np.array(sorted(set().union(*pos))); cols = []
    for b, p in zip(BL, pos):
        s = np.asarray(B[b][k][1][:DEPTH] or [0.]); r = np.array([p.get(d, -1) for d in cand]); hit = r >= 0
        v = np.where(hit, s[np.clip(r, 0, len(s) - 1)], s[-1])
        cols += [np.log1p(np.where(hit, r, DEPTH) + 1), hit, v, v - s[0], np.where(hit, 1 / (41 + r), 0)]
    cols += [np.full(len(cand), float(not B["bm25rare"][k][0])), np.log1p(np.array([D["doc_len"][d] for d in cand])), np.full(len(cand), float(k[0] == "ar"))]
    return cand, np.stack(cols, 1).astype("float32")


def learned(BL):
    FE = {k: feats(k, BL) for k in ALL}; out = {}
    for f in range(5):
        tr = [k for k in keys if fold[k[1]] != f]
        X = np.concatenate([FE[k][1] for k in tr]); y = np.concatenate([np.isin(FE[k][0], list(gold[k])) for k in tr])
        mu, sd = X.mean(0), X.std(0) + 1e-6; X -= mu; X /= sd
        m = LogisticRegression(max_iter=1000).fit(X, y); del X
        for k in ALL:
            if fold[k[1]] == f:
                out[k] = FE[k][0][np.argsort(-m.decision_function((FE[k][1] - mu) / sd), kind="stable")].tolist()
    return out


res, KS = {}, (10, 60, 100, 280, 400, 600)
def show(n, r, ks=KS):
    res[n] = {c: rec(r, c) for c in ks}; print(f"{n:26s}", "  ".join(f"@{c} {v['ar']:.3f}/{v['de']:.3f}" for c, v in res[n].items()), flush=True)
base = {k: base_pool(k) for k in keys}; show("RRF hiện tại", {k: base_pool(k, 600) for k in keys}, (600,)); show("pool gốc 280", base, (280,))
L = {"logreg 4 nhánh cũ": learned(OLD)}; show("logreg 4 nhánh cũ", L["logreg 4 nhánh cũ"])
if NEW:
    for b in NEW: show(b, {k: B[b][k][0] for k in keys}, KS + (1000, 2000))
    for n, BL in {"logreg cũ + mới": OLD + NEW, "logreg bm25 + mới": ["bm25", "bm25rare"] + NEW, "logreg cũ + mới_en": OLD + NEW[:1]}.items():
        L[n] = learned(BL); show(n, L[n])
    for l in ("ar", "de"):
        lost = [(k, g) for k in keys if k[0] == l for g in gold[k] if not any(g in set(B[b][k][0]) for b in OLD)]
        hit = {c: sum(any(g in set(B[b][k][0][:c]) for b in NEW) for k, g in lost) for c in (280, 600, 1000, 2000)}
        res[f"cứu_{l}"] = [len(lost), hit]; print(l, "gold ngoài top 2000 mọi nhánh cũ:", len(lost), "| nhánh mới tìm thấy:", hit)
# giữ pool gốc 280 (dùng lại cache điểm) rồi nối thêm từ thứ hạng mới đến cỡ 400 / 468
for n, r in L.items():
    for size in (400, 468):
        p = {k: base[k] + [d for d in r[k] if d not in set(base[k])][:size - 280] for k in keys}
        show(f"gốc 280 + {n} → {size}", p, (size,))
json.dump(res, open(Path(__file__).resolve().parents[2] / f"outputs/dense_trial/eval_pool{'_' + folder.name if NEW else ''}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
if NEW:  # ứng viên thêm ngoài pool gốc cho mọi claim train: theo logreg có jina và theo RRF cũ (đối chứng)
    ext = {}
    for k in ALL:
        b = base_pool(k); sb = set(b)
        ext[k] = {"new": [d for d in L["logreg cũ + mới"][k] if d not in sb][:188], "rrf": [d for d in base_pool(k, 700) if d not in sb][:188]}
    pickle.dump(ext, open(folder / "ext.pkl", "wb"))
    for n in ("new", "rrf"):
        for m in (120, 188): print("ext", n, m, rec({k: base[k] + ext[k][n][:m] for k in keys}, 999))
    print("hợp hai nhóm TB @120/@188:", [float(np.mean([len(set(e["new"][:m]) | set(e["rrf"][:m])) for e in ext.values()])) for m in (120, 188)])
