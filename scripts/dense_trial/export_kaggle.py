"""Đóng gói kết quả truy hồi jina (top ứng viên của mọi claim train + test) thành một tệp nhỏ để gắn vào Kaggle.
    python export_kaggle.py <branches.pkl của pool_recall> <thư mục vector có branches.pkl> <tệp .npz đích> [độ sâu]
Tệp chỉ có mã claim, abstract_id, cosine và mã băm của văn bản truy vấn (để notebook kiểm tra khớp), không có văn bản claim."""
import hashlib, json, pickle, sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
D = pickle.load(open(sys.argv[1], "rb")); X = pickle.load(open(Path(sys.argv[2]) / "branches.pkl", "rb"))
target, depth = Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1000
keys, ids = sorted(D["queries"]), np.asarray(D["doc_ids"], dtype="int64")
sha = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]
out = {"lang": np.array([k[0] for k in keys]), "claim_id": np.array([k[1] for k in keys]),
       "meta": np.array(json.dumps({"model": "jinaai/jina-embeddings-v5-text-small", "revision": "dd76d535f5447ca3897a9c893fb1e612ead98192",
                                    "adapter": "retrieval", "max_length": 512, "dtype": "bf16", "view_en": "nllb13", "depth": depth}))}
for kind, texts in (("orig", D["queries"]), ("en", D["trans"])):
    out[f"{kind}_sha"] = np.array([sha(texts[k]) for k in keys])
    out[f"{kind}_doc"] = np.stack([ids[X[kind][k][0][:depth]] for k in keys])
    out[f"{kind}_sim"] = np.array([X[kind][k][1][:depth] for k in keys], dtype="float32")
target.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(target, **out)
print(target, f"{target.stat().st_size / 2**20:.1f} MB", {k: v.shape for k, v in out.items()})
