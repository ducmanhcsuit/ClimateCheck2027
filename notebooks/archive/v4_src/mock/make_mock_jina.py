"""Tạo tệp ứng viên jina giả cho mock. Cách dùng: python make_mock_jina.py <root mock>
Hạng theo số từ chung giữa claim và abstract (bản "en" của mock trùng claim gốc), cộng nhiễu cố định."""
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
clean = lambda v: " ".join(unicodedata.normalize("NFKC", str(v)).split())
docs = pd.read_parquet(root / "input/corpus/climatecheck_publications_corpus.parquet")
words = [set(f"{t} {a}".replace(".", " ").split()) for t, a in zip(docs["title"], docs["abstract"])]
ids = docs["abstract_id"].astype("int64").to_numpy()
claims = {}
for lang in ("ar", "de"):
    for split in ("train", "test"):
        frame = pd.read_parquet(root / f"input/claims/{lang}/{split}/{split}.parquet")
        claims.update({(lang, q): clean(c) for q, c in zip(frame["claim_id"], frame["claim"])})
keys, rng, depth = sorted(claims), np.random.default_rng(0), 80
out = {"lang": np.array([k[0] for k in keys]), "claim_id": np.array([k[1] for k in keys]), "meta": np.array(json.dumps({"model": "mock"}))}
for kind in ("orig", "en"):
    doc, sim = [], []
    for k in keys:
        q = set(claims[k].split())
        s = np.array([len(q & w) for w in words]) / 10 + rng.random(len(words)) * .05
        top = np.argsort(-s, kind="stable")[:depth]
        doc.append(ids[top]); sim.append(s[top])
    out[f"{kind}_sha"] = np.array([hashlib.sha256(claims[k].encode("utf-8")).hexdigest()[:16] for k in keys])
    out[f"{kind}_doc"], out[f"{kind}_sim"] = np.stack(doc), np.array(sim, dtype="float32")
(root / "input/jina").mkdir(exist_ok=True)
np.savez_compressed(root / "input/jina/cc27-jina5s-branches.npz", **out)
print("đã ghi", len(keys), "claim")
