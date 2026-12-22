"""Đóng gói vector corpus đã mã hóa thành thư mục vectors/<encoder>/ mà notebook 02, 05, 07 nhận ra, để tải lên Kaggle Dataset riêng tư.

    python scripts/package_vectors.py <thư mục output notebook 00> <thư mục ra> jina=<thư mục .npy> [e5=<thư mục .npy>]

Mỗi thư mục nguồn gồm các khối {dòng bắt đầu}.npy, 4.096 abstract mỗi khối, đúng thứ tự corpus của notebook 00. Tệp được hardlink
nên không tốn thêm đĩa. Script chỉ kiểm tra kích thước; notebook 02 mã hóa lại vài abstract và so cosine trước khi dùng."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from climatecheck.common.encoders import BLOCK, ENCODERS, vector_signature  # noqa: E402
from climatecheck.common.settings import write_json  # noqa: E402
from climatecheck.common.shared import load_shared  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
shared_root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
cfg = SimpleNamespace(INPUT_ROOT=shared_root, WORK_DIR=out, LOCAL_MODELS={})
shared = load_shared(cfg, text=False)
n = len(shared.doc_ids)
for item in sys.argv[3:]:
    name, source = item.split("=", 1)
    if name not in ENCODERS:
        raise SystemExit(f"Encoder không hợp lệ: {name}; chọn trong {sorted(ENCODERS)}")
    target, widths = out / "vectors" / name, set()
    target.mkdir(parents=True, exist_ok=True)
    for start in range(0, n, BLOCK):
        path = Path(source) / f"{start}.npy"
        shape = np.load(path, mmap_mode="r").shape
        if shape[0] != min(BLOCK, n - start):
            raise SystemExit(f"{path}: {shape[0]} dòng, cần {min(BLOCK, n - start)}")
        widths.add(shape[1])
        if not (target / path.name).exists():
            os.link(path, target / path.name)
    if len(widths) != 1:
        raise SystemExit(f"{name}: các khối không cùng số chiều: {widths}")
    write_json(target / "vectors.json", vector_signature(cfg, shared, name))
    size = sum(p.stat().st_size for p in target.glob("*.npy")) / 2**30
    print(f"{name}: {n:,} vector {widths.pop()} chiều, {size:.2f} GB → {target}")
