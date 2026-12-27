"""Rút câu tiếng Đức để dịch: chỉ số dòng và câu gốc. Không ghi nhãn, bản AR hay bản NLLB."""
import json, sys, re
from pathlib import Path
import polars as pl
sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).parent; R = H.parents[2] / "data/raw/claims/de"
for s in ("train", "test"):
    f = sorted(R.glob(f"{s}*.parquet")); print(s, f)
    d = pl.concat([pl.read_parquet(x) for x in f]); print(d.columns, len(d))
    c = [x for x in d.columns if x in ("claim", "claim_text", "text")][0]
    d = d.select("claim_id", c).unique(["claim_id"]).sort("claim_id"); t = [" ".join(x.split()) for x in d[c]]
    json.dump(d["claim_id"].to_list(), open(H / f"{s}_ids.json", "w")); (H / f"{s}_src.txt").write_text("\n".join(t), encoding="utf-8", newline="\n")
    print(len(t), "claim", sum(map(len, t)), "ký tự", len(set(t)), "câu khác nhau")
