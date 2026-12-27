import json, os, sys, pickle, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]; H = ROOT / "outputs/ceiling/retrans"
sys.path.insert(0, str(ROOT / "src")); os.environ["CC27_CONFIG"] = str(H / "cfg.json"); os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, polars as pl
from climatecheck.common.settings import load_settings
from climatecheck.common.shared import load_shared
def setup():
    cfg = load_settings(); sh = load_shared(cfg, text=False)
    n = pl.scan_parquet(sh.root / "corpus.parquet").select(pl.col("document").str.len_chars()).collect()["document"].to_list()
    sh.documents = [range(x) for x in n]          # fuse_learned chỉ cần len(document)
    return cfg, sh
def views(sh):
    """{tên: {(ar, id): bản dịch}} cho 780 claim AR train."""
    ar = [k for k in sh.train if k[0] == "ar"]; out = {"nllb": {k: sh.english[k] for k in ar}}
    for name, f in (("claude", H / "ar_claude.json"), ("qwen06", H / "cache/qwen06_ar.json")):
        d = {(l, c): t for l, c, t in json.load(open(f, encoding="utf-8"))}; miss = [k for k in ar if not d.get(k)]
        print(name, "thiếu", len(miss)); out[name] = {k: d.get(k) or sh.english[k] for k in ar}
    return ar, out
