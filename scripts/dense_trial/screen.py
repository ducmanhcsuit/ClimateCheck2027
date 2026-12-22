"""Sàng lọc model dense trên mẫu: mọi abstract có annotation + 20k abstract ngẫu nhiên.
Hạng trong toàn corpus ước lượng = 1 + (số doc ngẫu nhiên có điểm cao hơn) * N / n. Đối chứng: mE5-base từ cache.
    python -I screen.py <branches.pkl> <thư mục e5 cache> <thư mục ra> <model ...>"""
import site, sys
site.addsitedir(site.getusersitepackages()); sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0])
import json, pickle, time
from pathlib import Path
import numpy as np, torch
from data import load_documents
from embed import Encoder

D = pickle.load(open(sys.argv[1], "rb")); E5 = Path(sys.argv[2]); OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
J, N, n = D["judgments"], len(D["doc_ids"]), 20000
gold = {k: sorted(i for i, l in J[k].items() if l in ("Supports", "Refutes")) for k in D["train_keys"]}
keys = [k for k in D["train_keys"] if gold[k]]
rand = np.sort(np.random.default_rng(27).choice(N, n, replace=False))
ann = np.array(sorted({i for k in keys for i in gold[k]}))
KS = (100, 280, 600, 1000, 2000)


def report(name, q, rv, av):
    """q: {orig,en} -> ma trận truy vấn; rv, av: vector doc ngẫu nhiên / gold."""
    pos, res = {d: j for j, d in enumerate(ann)}, {}
    rv, av = torch.tensor(rv, dtype=torch.float32).cuda(), torch.tensor(av, dtype=torch.float32).cuda()
    for kind, m in q.items():
        m = torch.tensor(m, dtype=torch.float32).cuda()
        R, A = torch.sort(m @ rv.T, dim=1).values, m @ av.T
        ranks = {}
        for i, k in enumerate(keys):
            g = A[i, [pos[d] for d in gold[k]]]
            above = n - torch.searchsorted(R[i], g, right=True)
            ranks[k] = (1 + above.float() * N / n).cpu().numpy()
        res[kind] = {l: {c: round(float(np.mean([(ranks[k] <= c).mean() for k in keys if k[0] == l])), 4) for c in KS} for l in ("ar", "de")}
        print(f"{name:10s} {kind:5s}", json.dumps(res[kind]), flush=True)
    return res


path = OUT / "screen.json"
results = json.loads(path.read_text()) if path.exists() else {}
docs = load_documents(); print("corpus", len(docs), flush=True)
Q = {"orig": [D["queries"][k] for k in keys], "en": [D["trans"][k] for k in keys]}
need = np.concatenate([rand, ann])
for name in sys.argv[4:]:
    if name == "e5base":
        blocks = {int(p.stem): np.load(p, allow_pickle=False, mmap_mode="r") for p in E5.glob("*.npy")}
        starts = np.array(sorted(blocks))
        get = lambda ids: np.stack([blocks[starts[np.searchsorted(starts, i, "right") - 1]][i - starts[np.searchsorted(starts, i, "right") - 1]] for i in ids])
        from transformers import AutoModel, AutoTokenizer
        rev = "ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610"
        tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-base", revision=rev)
        model = AutoModel.from_pretrained("intfloat/multilingual-e5-base", revision=rev, dtype=torch.float32).cuda().eval()
        def enc(texts):
            out = []
            for s in range(0, len(texts), 64):
                t = tok(["query: " + x for x in texts[s:s + 64]], padding=True, truncation=True, max_length=320, return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    h = model(**t).last_hidden_state
                m = t["attention_mask"][..., None]
                out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu().numpy())
            return np.concatenate(out)
        results[name] = report(name, {k: enc(v) for k, v in Q.items()}, get(rand), get(ann))
        del model
    else:
        e = Encoder(name); t0 = time.time()
        V = e.encode([docs[i] for i in need], "d", log=5000); dt = time.time() - t0
        results[name] = report(name, {k: e.encode(v, "q") for k, v in Q.items()}, V[:n], V[n:])
        results[name]["docs_per_s"] = round(len(need) / dt, 1)
        print(name, f"{len(need)/dt:.1f} doc/s -> toàn corpus ≈ {N/(len(need)/dt)/3600:.2f} giờ; VRAM đỉnh {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
        del e
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    path.write_text(json.dumps(results, indent=1))
