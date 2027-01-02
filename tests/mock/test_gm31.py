"""Kiểm tra notebook 34 (gm31) với llama-server giả: chỉ claim DE, khuôn prompt, hai nửa, chạy tiếp, dừng khi token đầu không phải chữ số.
    py -3.14 tests/mock/test_gm31.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_rel27 as base  # noqa: E402  dùng lại server giả và dữ liệu giả; test_rel27 tự chạy khi import
from climatecheck.labeling import rel_llm_second as m  # noqa: E402


class Fake(base.Fake):
    words = False  # True: chỉ trả chữ số khi prompt không có kênh rỗng; "luôn": không bao giờ trả chữ số

    def tokens(self, text):
        return [2] if text == m.BOS else super().tokens(text.replace(m.BOS, "\x02"))

    def post(self, path, body=None):
        if path == "/completion":
            text = "".join(map(chr, body["prompt"]))
            assert text.count("\x02") == 1 and text[0] == "\x02" and text.count(m.NO_THOUGHT) == text.endswith(m.NO_THOUGHT) and (Fake.words or text.endswith(m.NO_THOUGHT))
            assert "Claim: de " in text and "English translation: en de " in text and "ar " not in text.split("Abstract:")[0].split("Claim:")[1]
            if Fake.words == "luôn" or Fake.words and text.endswith(m.NO_THOUGHT):
                base.Fake.calls += 1
                return {"completion_probabilities": [{"top_logprobs": [{"token": "The", "logprob": -.1}] + [{"token": "7", "logprob": -3.}] * (len(body["prompt"]) % 2)}]}
        return super().post(path, body)


m.FullWindow, m.build_server, m.model_file = Fake, lambda cfg: "", lambda cfg, name: ""


def go(folder, out, **config):
    path = folder / "config.json"
    path.write_text(json.dumps({"INPUT_ROOT": str(folder / "input"), "WORK_DIR": str(folder / out), "TEMP_DIR": str(folder / "tmp"), "WORKERS": 2} | config), encoding="utf-8")
    os.environ["CC27_CONFIG"], base.Fake.calls = str(path), 0
    m.main()
    here = folder / out / "labeling"
    return [json.loads(x) for x in (here / "gm31.jsonl").read_text(encoding="utf-8").splitlines()], json.loads((here / "manifest_gm31.json").read_text(encoding="utf-8"))


with tempfile.TemporaryDirectory() as t:
    folder = Path(t)
    lists, train, test = base.world(folder)
    a, man_a = go(folder, "a", PART="A")
    assert base.Fake.calls == 40 + 7 * 20 and man_a["complete"] and man_a["answers_ok"]
    b, man_b = go(folder, "b", PART="B")
    assert base.Fake.calls == 40 + 6 * 20 and man_b["complete"]
    assert [r["pair"][1] for r in (a + b)[::20]] == train + test and {r["pair"][0] for r in a + b} == {"de"}
    assert sorted((r["pair"][1], r["pair"][2]) for r in a + b) == sorted((q, d) for (l, q), v in lists.items() if l == "de" for d in v)
    assert all(abs(r["score"] - (8.2 if (r["pair"][2] - 100) % 4 == 0 else 2.2)) < 1e-4 for r in a + b)
    one, two = ((folder / x / "labeling/gm31_check.jsonl").read_text(encoding="utf-8") for x in "ab")
    assert one == two and len(one.splitlines()) == 40
    old = folder / "input/old/labeling"
    old.mkdir(parents=True)
    (old / "gm31.jsonl").write_text("".join(json.dumps(r) + "\n" for r in a[:60]), encoding="utf-8")
    again, man = go(folder, "c", PART="A")
    assert sorted(map(json.dumps, again)) == sorted(map(json.dumps, a)) and man["complete"] and base.Fake.calls == 40 + 80
    Fake.words = True
    (old / "gm31.jsonl").unlink()
    swapped, man = go(folder, "e", PART="A")
    assert man["no_thought"] is False and man_a["no_thought"] is True and base.Fake.calls == 80 + 140 and [r["score"] for r in swapped] == [r["score"] for r in a]
    Fake.words = "luôn"
    try:
        go(folder, "d", PART="A")
        raise AssertionError("phải dừng")
    except RuntimeError as e:
        assert "không phải chữ số" in str(e) and base.Fake.calls == 80
print("TEST GM31 ĐẠT")
