"""Mã hóa toàn corpus theo khối 4096 abstract, chạy lại thì tiếp tục từ khối còn thiếu. Kèm vector truy vấn train + test.
    python -I encode_full.py <branches.pkl> <thư mục ra> <model>"""
import site, sys
site.addsitedir(site.getusersitepackages()); sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0])
import pickle, time
from pathlib import Path
import numpy as np
from data import load_documents
from embed import Encoder

import ctypes
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # không cho Windows tự ngủ khi tiến trình này còn chạy
D = pickle.load(open(sys.argv[1], "rb")); name = sys.argv[3]
out = Path(sys.argv[2]) / name; out.mkdir(parents=True, exist_ok=True)
docs = load_documents(); e = Encoder(name)
keys = sorted(D["queries"])
np.savez(out / "queries.npz", lang=[k[0] for k in keys], claim_id=[k[1] for k in keys],
         orig=e.encode([D["queries"][k] for k in keys], "q"), en=e.encode([D["trans"][k] for k in keys], "q"))
starts = [s for s in range(0, len(docs), 4096) if not (out / f"{s}.npy").is_file()]
t0 = time.time(); print(len(starts), "khối cần mã hóa", flush=True)
for j, s in enumerate(starts, 1):
    v = e.encode(docs[s:s + 4096], "d")
    tmp = out / f"{s}.tmp"
    with tmp.open("wb") as f:
        np.save(f, v, allow_pickle=False)
    tmp.replace(out / f"{s}.npy")
    if j % 5 == 0 or j == len(starts):
        el = time.time() - t0
        print(f"{j}/{len(starts)} khối, {el/60:.0f} phút, còn ≈ {el/j*(len(starts)-j)/60:.0f} phút", flush=True)
