"""Kiểm tra notebook 27 (srn27) với llama-server giả: đúng cặp, hết giờ, chạy tiếp.
    py -3.14 tests/mock/test_srn27.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# dùng lại server giả và dữ liệu giả; test_rel27 tự chạy khi import
import test_rel27 as base  # noqa: E402
from climatecheck.common import settings  # noqa: E402
from climatecheck.labeling import rel_srn_large as m  # noqa: E402

m.Server, m.build_server, m.model_file = base.Fake, lambda cfg: "", lambda cfg, name: ""


def go(folder, out):
    path = folder / "config.json"
    path.write_text(json.dumps({"INPUT_ROOT": str(folder / "input"), "WORK_DIR": str(folder / out), "TEMP_DIR": str(folder / "tmp"), "WORKERS": 2}), encoding="utf-8")
    os.environ["CC27_CONFIG"], base.Fake.calls = str(path), 0
    m.main()
    rows = [json.loads(x) for x in (folder / out / "labeling/srn27.jsonl").read_text(encoding="utf-8").splitlines()]
    return rows, json.loads((folder / out / "labeling/manifest_srn27.json").read_text(encoding="utf-8"))


with tempfile.TemporaryDirectory() as t:
    folder = Path(t)
    lists, train, _ = base.world(folder)
    stored = {tuple(json.loads(x)["pair"]) for x in (folder / "input/nb-17/labeling/q27c.jsonl").read_text(encoding="utf-8").splitlines()}
    want = [(l, q, d) for q in train for l in ("ar", "de") for d in lists[l, q][:15] if (l, q, d) not in stored]
    rows, man = go(folder, "a")
    assert [tuple(r["pair"]) for r in rows] == want and man["complete"] and man["claims_done"] == train and base.Fake.calls == 40 + len(want)
    real, n = m.score.__globals__["check_budget"], [0]

    def spent(cfg, what):
        n[0] += "top 15" in what
        if n[0] > 7:
            raise settings.BudgetExceeded("hết giờ")
    m.score.__globals__["check_budget"] = spent
    part, man1 = go(folder, "b")
    m.score.__globals__["check_budget"] = real
    assert 0 < len(part) < len(want) and not man1["complete"] and man1["stopped"] and man1["claims_done"] == train[:len(man1["claims_done"])] and 0 < len(man1["claims_done"]) < 10
    old = folder / "input/old/labeling"
    old.mkdir(parents=True)
    (old / "srn27.jsonl").write_bytes((folder / "b/labeling/srn27.jsonl").read_bytes())
    again, man2 = go(folder, "c")
    assert sorted(map(json.dumps, again)) == sorted(map(json.dumps, rows)) and man2["complete"] and base.Fake.calls == 40 + len(want) - len(part)
print("TEST SRN27 ĐẠT")
