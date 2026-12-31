"""Notebook 30 · dlhard: công thức của notebook 25, nhưng negative chưa nhãn lấy trong chính danh sách top 20 của claim. Đăng ký trước: PROGRESS.md, 2026-12-31 (V42)."""
import json

from ..common.settings import file_hash, load_settings, run_main, write_json
from . import rel_nli_large as rel
from .rel_blend import read_pairs

VERSION, NAME = "v5.34.0", "dlhard"
rel.RECIPE.update(neg_ranks="top20 của rel27_pairs.json")  # mỗi process con import lại module này nên cũng nhận giá trị mới


def main():
    cfg = load_settings(LIMIT=0, FOLDS=[0, 1, 2, 3, 4])
    lists = read_pairs(rel.one(cfg, "rel27_pairs.json", "notebook 22 lượt một"))[1]
    rel.pool_candidates = lambda path: {k: sorted(map(int, v)) for k, v in lists.items()}  # training_rows bỏ các bài đã có nhãn
    rel.main()
    folder = cfg.WORK_DIR / "labeling"  # đổi tên để không lẫn với điểm của notebook 25
    manifest = json.loads((folder / "manifest_dlrel.json").read_text(encoding="utf-8"))
    (folder / "dlrel.jsonl").replace(folder / f"{NAME}.jsonl")
    write_json(folder / f"manifest_{NAME}.json", manifest | {"version": VERSION, "sha256": {f"{NAME}.jsonl": file_hash(folder / f"{NAME}.jsonl")}})
    (folder / "manifest_dlrel.json").unlink()


if __name__ == "__main__":
    run_main(main)
