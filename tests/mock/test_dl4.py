"""Kiểm tra notebook 33 (dl4) với DeBERTa tí hon trên dữ liệu giả của test_dlrel: bốn lớp, đúng cặp học của notebook 25, đủ cặp cần chấm, không lẫn fold.
    py -3.14 tests/mock/test_dl4.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dlhard as h  # noqa: E402
from climatecheck.common.settings import file_hash  # noqa: E402
from climatecheck.labeling import rel_nli_four as m  # noqa: E402

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        pools, lists, label = h.t.world(folder)
        h.tiny(folder / "model")
        _, before, order3 = m.base.build(str(folder / "model"), {"local_files_only": True}, "cpu")
        _, after, order4 = m.build(str(folder / "model"), {"local_files_only": True}, "cpu")
        w3, w4 = before.classifier.weight.detach().numpy(), after.classifier.weight.detach().numpy()
        assert order4 == [*order3, 3] and np.array_equal(w4[:3], w3) and np.array_equal(w4[3], w3[order3[2]]), "ba lớp cũ giữ nguyên, lớp mới chép từ neutral"
        (folder / "config.json").write_text(json.dumps({"INPUT_ROOT": str(folder / "input"), "WORK_DIR": str(folder / "a"), "LOCAL_MODELS": {"dl": str(folder / "model")}, "MAX_DEVICES": 1, "LIMIT": 0}), encoding="utf-8")
        os.environ["CC27_CONFIG"] = str(folder / "config.json")
        seen, original = [], m.training_rows
        m.training_rows = lambda *a: (seen.append((a, original(*a))), seen[-1][1])[1]
        m.main()
        assert len(seen) == 5
        for (known, fold_of, cand, fold, seed), rows in seen:
            assert [p for p, _ in rows] == [p for p, _ in m.rel.training_rows(known, fold_of, cand, fold, seed)], "cùng cặp học với notebook 25"
            assert all(y == (label[p] if p in label else 3) for p, y in rows) and any(y == 3 for _, y in rows) and all(int(p[1][1:]) % 5 != fold for p, _ in rows)
        where = folder / "a/labeling"
        man = json.loads((where / "manifest_dl4.json").read_text(encoding="utf-8"))
        assert man["valid"] and man["complete"] and man["version"] == m.VERSION and man["sha256"] == {"dl4.jsonl": file_hash(where / "dl4.jsonl")} and len(man["recipe"]["classes"]) == 4
        got = {tuple(r["pair"]): r["p"] for r in map(json.loads, (where / "dl4.jsonl").read_text(encoding="utf-8").splitlines())}
        want = {(l, k[1], d) for k, v in lists.items() for l in ("ar", "de") if (l, k[1]) in lists for d in v} | set(label)
        assert set(got) == want and all(len(p) == 4 and abs(sum(p) - 1) < 1e-4 for p in got.values())
        for f in range(5):
            s = json.loads((where / f"dl4_fold{f}.json").read_text(encoding="utf-8"))
            assert s["recipe"] == m.RECIPE and all(int(r["pair"][1][1:]) % 5 == f for r in s["oof"]), "mỗi cặp train chỉ do mô hình không học claim đó chấm"
    print("TEST DL4 ĐẠT")
