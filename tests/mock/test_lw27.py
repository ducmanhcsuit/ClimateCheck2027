"""Kiểm tra notebook 31 (lw27) với llama-server giả: prompt không lộ nhãn hay thứ hạng, đọc đáp án, hai phần, hết giờ, chạy tiếp.
    py -3.14 tests/mock/test_lw27.py"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_rel27 as base  # noqa: E402  dùng lại server giả và dữ liệu giả; test_rel27 tự chạy khi import
from climatecheck.common import settings  # noqa: E402
from climatecheck.labeling import rel_list_large as m  # noqa: E402

gate = (HERE.parents[1] / "src/climatecheck/rerank/stages/rel_gate.py").read_text(encoding="utf-8")
assert f"REL_HEAD, REL_TAIL = {m.HEAD}, {m.TAIL}" in gate
assert m.parse("B A B") == ([1, 0, *range(2, 20)], 18) and m.parse(" ".join(m.LETTERS[::-1])) == (list(range(19, -1, -1)), 0)
assert len(m.clip("x" * 5000)) == 1400 + 5 and m.clip("a  b") == "a b"


class Fake(base.Fake):
    """Xếp các bài GOOD lên trước, giữ thứ tự đưa vào trong mỗi nhóm."""
    bad, prompts = False, []

    def post(self, path, body=None):
        if path != "/completion" or "grammar" not in body:
            return super().post(path, body)
        base.Fake.calls += 1
        text = body["prompt"]
        Fake.prompts.append(text)
        found = re.findall(r"^\[([A-T])\] (\w+)", text, re.M)
        assert [a for a, _ in found] == list(m.LETTERS) and text.count("English translation: en ") == 2
        order = sorted(range(20), key=lambda i: (found[i][1] != "GOOD", i))
        answer = " ".join(m.LETTERS[i] for i in order)
        top = [{"token": m.LETTERS[i], "logprob": float(-1 - n)} for n, i in enumerate(order[:15])] + [{"token": "The", "logprob": -30.}]
        return {"content": answer[:-2] + " A" if Fake.bad else answer, "completion_probabilities": [{"top_logprobs": top}], "tokens_evaluated": len(text), "truncated": False}


m.ListServer, m.build_server, m.model_file = Fake, lambda cfg: "", lambda cfg, name: ""


def go(folder, out, **config):
    path = folder / "config.json"
    path.write_text(json.dumps({"INPUT_ROOT": str(folder / "input"), "WORK_DIR": str(folder / out), "TEMP_DIR": str(folder / "tmp"), "WORKERS": 2} | config), encoding="utf-8")
    os.environ["CC27_CONFIG"], base.Fake.calls = str(path), 0
    m.main()
    rows = [json.loads(x) for x in (folder / out / "labeling/lw27.jsonl").read_text(encoding="utf-8").splitlines()]
    return rows, json.loads((folder / out / "labeling/manifest_lw27.json").read_text(encoding="utf-8"))


with tempfile.TemporaryDirectory() as t:
    folder = Path(t)
    lists, train, test = base.world(folder)
    a, man_a = go(folder, "a", PART="A")
    assert [tuple(r["list"]) for r in a] == [(l, q) for q in train[:4] for l in ("ar", "de")] and man_a["complete"] and man_a["answers_ok"] and base.Fake.calls == 40 + 8
    b, man_b = go(folder, "b", PART="B")
    assert {tuple(r["list"]) for r in a} | {tuple(r["list"]) for r in b} == set(lists) and len(a) + len(b) == len(lists) and man_b["complete"]
    for r in a + b:
        k = tuple(r["list"])
        assert sorted(r["docs"]) == sorted(lists[k]) and sorted(r["score"]) == [round(i / 19, 6) for i in range(20)]
        good = np.asarray([(d - 100) % 4 == 0 for d in r["docs"]])
        s, f = np.asarray(r["score"]), np.asarray(r["first"])
        assert not good.any() or good.all() or s[good].min() > s[~good].max()
        assert np.argmax(f) == np.argmax(s) and f.min() == -30 and r["seen"] == 15 and r["missing"] == 0
    assert any(r["docs"] != lists[tuple(r["list"])] for r in a), "phải xáo thứ tự đưa vào"
    assert all(sum(f"en {l} " in p for l in ("ar", "de")) == 1 for p in Fake.prompts), "mỗi prompt chỉ có claim của một ngôn ngữ"
    assert not any(w in p for p in Fake.prompts for w in ("Supports", "Refutes", "Not Enough"))
    real, n = m.check_budget, [0]

    def spent(cfg, what):
        n[0] += 1
        if n[0] > 5:
            raise settings.BudgetExceeded("hết giờ")
    m.check_budget = spent
    part, man = go(folder, "c", PART="A")
    m.check_budget = real
    assert 0 < len(part) < 8 and man["stopped"] and not man["complete"]
    old = folder / "input/old/labeling"
    old.mkdir(parents=True)
    (old / "lw27.jsonl").write_bytes((folder / "c/labeling/lw27.jsonl").read_bytes())
    again, man = go(folder, "d", PART="A")
    assert sorted(map(json.dumps, again)) == sorted(map(json.dumps, a)) and man["complete"] and base.Fake.calls == 40 + 8 - len(part)
    (old / "lw27.jsonl").unlink()
    Fake.bad = True
    _, man = go(folder, "e", PART="A")
    assert not man["answers_ok"] and man["bad_lists"] == 8
print("TEST LW27 ĐẠT")
