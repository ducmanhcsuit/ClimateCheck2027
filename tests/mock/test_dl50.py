"""Kiểm tra notebook 32 (dl50) với DeBERTa tí hon trên dữ liệu giả của test_dlrel: đọc danh sách top 50 chứ không phải top 20, cặp học giữ như dlrel, đổi tên file.
    py -3.14 tests/mock/test_dl50.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dlhard as h  # noqa: E402
from climatecheck.common.settings import file_hash  # noqa: E402
from climatecheck.labeling import rel_blend as rb, rel_nli_deep as m  # noqa: E402

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        pools, lists, label = h.t.world(folder)
        h.tiny(folder / "model")
        wide = {k: v[:50] for k, v in pools.items()}
        meta = rb.read_pairs(folder / "input/nb-22/rel27_pairs.json")[0]
        (folder / "input/ds").mkdir()
        rb.write_pairs(folder / "input/ds/dl50_pairs.json", meta | {"pool": 50}, meta["order"], wide)
        (folder / "config.json").write_text(json.dumps({"INPUT_ROOT": str(folder / "input"), "WORK_DIR": str(folder / "a"), "LOCAL_MODELS": {"dl": str(folder / "model")}, "MAX_DEVICES": 1, "LIMIT": 0}), encoding="utf-8")
        os.environ["CC27_CONFIG"] = str(folder / "config.json")
        seen, original = [], m.rel.training_rows
        m.rel.training_rows = lambda *a: (seen.append((a[3], original(*a))), seen[-1][1])[1]
        m.main()
        for fold, rows in seen:  # công thức học không đổi: negative chưa nhãn ở hạng 21-200, không có claim của fold đang giữ
            assert all(p[2] in pools[p[:2]][20:200] for p, _ in rows if p not in label) and all(int(p[1][1:]) % 5 != fold for p, _ in rows)
        assert len(seen) == 5
        where = folder / "a/labeling"
        man = json.loads((where / "manifest_dl50.json").read_text(encoding="utf-8"))
        assert man["valid"] and man["complete"] and man["version"] == m.VERSION and man["sha256"] == {"dl50.jsonl": file_hash(where / "dl50.jsonl")} and not (where / "dlrel.jsonl").exists()
        assert man["pairs_file"]["sha256"] == file_hash(folder / "input/ds/dl50_pairs.json") and man["pairs_file"]["pool"] == 50
        assert {tuple(json.loads(x)["pair"]) for x in (where / "dl50.jsonl").read_text(encoding="utf-8").splitlines()} == {(*k, d) for k, v in wide.items() for d in v}
        for f in range(5):
            s = json.loads((where / f"dlrel_fold{f}.json").read_text(encoding="utf-8"))
            assert s["recipe"] == m.rel.RECIPE and all(int(r["pair"][1][1:]) % 5 == f for r in s["oof"]), "mỗi cặp train chỉ do mô hình không học claim đó chấm"
    print("TEST DL50 ĐẠT")
