"""Top-2000 toàn corpus cho mọi claim (train + test), từ vector đã mã hóa, và cosine cho các cặp trong features.parquet.
    python -I search.py <branches.pkl> <thư mục vector model> <features.parquet>"""
import site, sys
site.addsitedir(site.getusersitepackages()); sys.stdout.reconfigure(encoding='utf-8')
import pickle
from pathlib import Path
import numpy as np, pandas as pd, torch

D = pickle.load(open(sys.argv[1], "rb")); V = Path(sys.argv[2]); F = pd.read_parquet(sys.argv[3], columns=["lang", "claim_id", "abstract_id"])
starts = list(range(0, len(D["doc_ids"]), 4096))
C = torch.from_numpy(np.concatenate([np.load(V / f"{s}.npy", allow_pickle=False) for s in starts])).cuda()
assert C.shape[0] == len(D["doc_ids"])
q = np.load(V / "queries.npz", allow_pickle=False)
keys = list(zip(q["lang"].tolist(), q["claim_id"].tolist())); at = {k: i for i, k in enumerate(keys)}
row = {d: i for i, d in enumerate(D["doc_ids"])}
qi = torch.tensor([at[k] for k in zip(F["lang"], F["claim_id"])]).cuda(); di = torch.tensor([row[d] for d in F["abstract_id"]]).cuda()
out, pairs = {}, {}
for kind in ("en", "orig"):
    Q = torch.nn.functional.normalize(torch.from_numpy(q[kind]).cuda().float(), dim=-1)
    br = {}
    for s in range(0, len(keys), 32):
        sims = torch.cat([Q[s:s + 32] @ C[c:c + 65536].float().T for c in range(0, C.shape[0], 65536)], 1)
        v, i = sims.topk(2000, dim=1)
        for k, a, b in zip(keys[s:s + 32], i.cpu().tolist(), v.cpu().tolist()):
            br[k] = (a, b)
    out[kind] = br
    pairs[kind] = torch.cat([(Q[qi[s:s + 65536]] * C[di[s:s + 65536]].float()).sum(1) for s in range(0, len(qi), 65536)]).cpu().numpy()
pickle.dump(out, open(V / "branches.pkl", "wb"))
np.savez(V / "pair_cos.npz", **pairs)
print("xong", len(keys), "claim,", len(F), "cặp")
