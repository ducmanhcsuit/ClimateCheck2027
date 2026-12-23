"""Chấm cross-encoder cho các ứng viên thêm, cùng định dạng với ce_logits của pipeline (fp16, 512 token, claim trước, abstract sau).
Kiểm tra trên 2,000 cặp đã có điểm Kaggle. Ghi theo khối nên chạy lại được.
    python -I score_ext.py <branches.pkl> <thư mục vector> <features.parquet> <minilm_en|bge0_en|bge0_orig> <số ứng viên mỗi nhóm>"""
import site, sys
site.addsitedir(site.getusersitepackages()); sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0])
import ctypes, pickle, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from data import load_documents
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
D = pickle.load(open(sys.argv[1], "rb")); V = Path(sys.argv[2]); col, m = sys.argv[4], int(sys.argv[5])
repo, rev = {"minilm": ("cross-encoder/ms-marco-MiniLM-L12-v2", "d1ad1e3531cbdbea05902537c4c01e107f99e3d1"),
             "bge0": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e")}[col.split("_")[0]]
text = D["trans"] if col.endswith("_en") else D["queries"]
docs = load_documents(); tok = AutoTokenizer.from_pretrained(repo, revision=rev)
model = AutoModelForSequenceClassification.from_pretrained(repo, revision=rev, dtype=torch.float16).cuda().eval()


@torch.inference_mode()
def score(pairs):
    enc = tok([text[k] for k, _ in pairs], [docs[i] for _, i in pairs], truncation="only_second", max_length=512)
    n = [len(x) for x in enc["input_ids"]]; order = sorted(range(len(n)), key=lambda j: -n[j]); out = np.zeros(len(n), "float32"); s = 0
    while s < len(order):
        part = order[s:s + max(1, min(128, 24576 // n[order[s]]))]
        b = tok.pad({c: [enc[c][j] for j in part] for c in enc}, return_tensors="pt").to("cuda")
        out[part] = model(**b).logits.float()[:, 0].cpu().numpy(); s += len(part)
    assert np.isfinite(out).all()
    return out


F = pd.read_parquet(sys.argv[3], columns=["lang", "claim_id", "abstract_id", col]); row = {d: i for i, d in enumerate(D["doc_ids"])}
F = F.sample(2000, random_state=27); got = score([((l, c), row[a]) for l, c, a in zip(F["lang"], F["claim_id"], F["abstract_id"])])
dif = np.abs(got - F[col].to_numpy()); print(f"{col} so với Kaggle: tương quan {np.corrcoef(got, F[col])[0,1]:.6f}, lệch trung vị {np.median(dif):.4f}, lớn nhất {dif.max():.3f}", flush=True)
assert np.corrcoef(got, F[col])[0, 1] > .999
ext = pickle.load(open(V / "ext.pkl", "rb")); path = V / f"ext_{col}.pkl"; done = pickle.load(open(path, "rb")) if path.exists() else {}
nn = pickle.load(open(V / "ext_nn.pkl", "rb")) if (V / "ext_nn.pkl").exists() else {}  # phần NN_POOL_CLAIMS của phiên B (make_nn.py)
pairs = [(k, d) for k, e in ext.items() for d in dict.fromkeys(e["new"][:m] + e["rrf"][:m] + nn.get(k, [])) if (k, d) not in done]
t0 = time.time(); print(len(pairs), "cặp cần chấm", flush=True)
for s in range(0, len(pairs), 16384):
    part = pairs[s:s + 16384]; done.update(zip(part, score(part).tolist()))
    with open(path.with_suffix(".tmp"), "wb") as f: pickle.dump(done, f)
    path.with_suffix(".tmp").replace(path)
    e = time.time() - t0; n = s + len(part); print(f"{n}/{len(pairs)} {n/e:.0f} cặp/s, còn ≈ {(len(pairs)-n)/(n/e)/60:.0f} phút", flush=True)
