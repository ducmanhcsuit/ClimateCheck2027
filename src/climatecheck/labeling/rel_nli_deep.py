"""Notebook 32 · dl50: đúng công thức của notebook 25, chấm top 50 (dl50_pairs.json) thay vì top 20. Đăng ký trước: PROGRESS.md, 2026-12-31 (V45)."""
import json

from ..common.settings import file_hash, load_settings, run_main, write_json
from . import rel_nli_large as rel

VERSION, NAME, PAIRS = "v5.39.0", "dl50", "dl50_pairs.json"
_one = rel.one


def one(cfg, pattern, what):
    return _one(cfg, PAIRS, "danh sách top 50") if pattern == "rel27_pairs.json" else _one(cfg, pattern, what)


def main():
    cfg = load_settings(LIMIT=0, FOLDS=[0, 1, 2, 3, 4])
    rel.one = one
    rel.main()
    folder = cfg.WORK_DIR / "labeling"  # đổi tên để không lẫn với điểm của notebook 25
    manifest = json.loads((folder / "manifest_dlrel.json").read_text(encoding="utf-8"))
    (folder / "dlrel.jsonl").replace(folder / f"{NAME}.jsonl")
    write_json(folder / f"manifest_{NAME}.json", manifest | {"version": VERSION, "sha256": {f"{NAME}.jsonl": file_hash(folder / f"{NAME}.jsonl")}})
    (folder / "manifest_dlrel.json").unlink()


if __name__ == "__main__":
    run_main(main)
