"""Kiểm tra notebook 22 và 23 (rel27): công thức, đường chấm với llama-server giả, điểm dừng, chạy tiếp.
    py -3.14 tests/mock/test_rel27.py"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")
from climatecheck.common import settings  # noqa: E402
from climatecheck.labeling import rel_blend as rb  # noqa: E402
from climatecheck.labeling import rel_llm_large as m  # noqa: E402

rng = np.random.default_rng(0)

# 1. t1 đúng bằng t1_report của stage pool, trên 3.000 claim ngẫu nhiên.
code = (ROOT / "src/climatecheck/rerank/stages/pool.py").read_text(encoding="utf-8")
space = {"np": np, "TOP_K": 10, "LANGUAGES": ("ar",), "LABELS": m.LABELS, "judgments": {}}
for a, b in (("def gold(", "# ---------- Prior"), ("def t1_report(", "def paired_bootstrap(")):
    exec(code[code.index(a):code.index(b)], space)
ranks = {}
for i in range(3000):
    k = ("ar", i)
    space["judgments"][k] = {int(d): m.LABELS[rng.integers(3)] for d in rng.choice(25, rng.integers(1, 12), replace=False)}
    ranks[k] = rng.permutation(25)[:20].tolist()
_, per = space["t1_report"](list(ranks), ranks)
for k, r in per.items():
    assert abs(rb.t1(ranks[k], space["gold"](k), space["judged_nonrelevant"](k)) - r["mean"]) < 1e-12
print("t1 trùng t1_report:", len(per), "claim")

# 2. mixed: alpha 0 giữ nguyên, alpha 1 theo LLM (hòa giữ thứ tự cũ), thành phần không đổi. Ghi rồi đọc danh sách ra y nguyên.
order, s = [7, 3, 9, 1], {7: 1., 3: 5., 9: 5., 1: 0.}
assert rb.mixed(order, s, 0) == order and rb.mixed(order, s, 1) == [3, 9, 7, 1] and sorted(rb.mixed(order, s, .5)) == sorted(order)
assert rb.percentile([1, 1, 3]).tolist() == [.5, .5, 1.]

# 3. nested: alpha của một fold không phụ thuộc nhãn của fold đó.
ids = [f"q{i}" for i in range(60)]
fold = {q: i % 5 for i, q in enumerate(ids)}
lists = {(l, q): rng.permutation(20).tolist() for l in rb.LANGUAGES for q in ids}
rel = {k: set(rng.choice(20, 3, replace=False).tolist()) for k in lists}
non = {k: set(range(20)) - v - {0, 1, 2} for k, v in rel.items()}
good = {k: {d: float(d in rel[k]) * 5 + rng.normal() for d in v} for k, v in lists.items()}
found = rb.nested(lists, good, rel, non, fold)
gain = rb.delta(found["mix"], found["base"])
assert gain["delta"]["avg"] > .2 and gain["ci"]["avg"][0] > 0
flipped = {k: ({19 - d for d in v} if fold[k[1]] == 2 else v) for k, v in rel.items()}
assert rb.nested(lists, good, flipped, non, fold)["alphas"][2] == found["alphas"][2]
print("nested:", found["alphas"], rb.show(gain))


# 4. Cả lượt chấm với server giả.
class Fake:
    """Trả lời theo văn bản abstract: "GOOD" được điểm cao; prompt A/B/C trả xác suất cố định theo độ dài."""
    quality, calls = 1, 0

    def __init__(self, cfg, binary, model, log):
        log.write_text("fake", encoding="utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def tokens(self, text):
        return [ord(c) for c in text]

    prompt, rate = m.Server.prompt, m.Server.rate

    def post(self, path, body=None):
        if path == "/apply-template":
            return {"prompt": "|".join(x["content"] for x in body["messages"])}
        Fake.calls += 1
        text = "".join(map(chr, body["prompt"]))
        if "single digit" in text:
            assert "English translation: en " in text
            top = 8 if ("GOOD" in text) == (Fake.quality > 0) else 2
            p = {str(top): .6, str(top + 1): .3, "x": .1 if "LOW" in text else 1e-6, str(top - 1): .1}
        else:
            p = {"A": .7, "B": .2, "C": .1}
        return {"completion_probabilities": [{"top_logprobs": [{"token": t, "logprob": float(np.log(v))} for t, v in p.items()]}]}


def world(folder, n_train=10, n_test=3, depth=20):
    shared = folder / "input/nb-00/shared"
    shared.mkdir(parents=True)
    docs = list(range(100, 100 + 80))
    train, test = [f"t{i:02d}" for i in range(n_train)], [f"z{i:02d}" for i in range(n_test)]
    claims = [{"lang": l, "claim_id": q, "claim": f"{l} {q}", "claim_en": q, "split": "train" if q in train else "test", "fold": train.index(q) % 5 if q in train else None}
              for l in rb.LANGUAGES for q in train + test]
    lists = {(c["lang"], c["claim_id"]): [int(x) for x in rng.choice(docs, depth, replace=False)] for c in claims}
    good = set(docs[::4])
    labels = []
    for q in train:
        common = set(lists["ar", q]) | set(lists["de", q])
        for l in rb.LANGUAGES:
            labels += [{"lang": l, "claim_id": q, "abstract_id": d, "label": m.LABELS[0] if d in good else m.LABELS[2]} for d in sorted(common)[::2]]
    text = [("GOOD " if d in good else "bad ") + "nội dung " * 20 + str(d) for d in docs]
    pq.write_table(pa.table({"abstract_id": docs, "title": ["t"] * len(docs), "document": text}), shared / "corpus.parquet")
    pq.write_table(pa.Table.from_pylist(claims), shared / "claims.parquet")
    pq.write_table(pa.Table.from_pylist(labels), shared / "judgments.parquet")
    (shared / "shared_manifest.json").write_text(json.dumps({"shared_key": "k" * 20, "contract": settings.CONTRACT}), encoding="utf-8")
    (folder / "input/nb-22").mkdir()
    rb.write_pairs(folder / "input/nb-22/rel27_pairs.json", {"pool": depth, "shared_key": "k" * 20}, {"train": train[::-1], "test": test}, lists)
    (folder / "input/nb-17/labeling").mkdir(parents=True)
    rows = [{"pair": [r["lang"], r["claim_id"], r["abstract_id"]], "p": [.7, .2, .1]} for r in labels] + [{"pair": ["ar", "z00", lists["ar", "z00"][0]], "p": [.7, .2, .1]}]
    (folder / "input/nb-17/labeling/q27c.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    fake_rerank = folder / "rerank"
    (fake_rerank / "data").mkdir(parents=True)
    for l in rb.LANGUAGES:
        (fake_rerank / f"data/claims_{l}_mt2.json").write_text(json.dumps({"texts": [[q, f"en {l} {q}"] for q in train + test]}), encoding="utf-8")
    m.RERANK = fake_rerank
    return lists, train[::-1], test


def go(folder, out, **config):
    path = folder / "config.json"
    path.write_text(json.dumps({"INPUT_ROOT": str(folder / "input"), "WORK_DIR": str(folder / out), "TEMP_DIR": str(folder / "tmp"), "WORKERS": 2} | config), encoding="utf-8")
    os.environ["CC27_CONFIG"], Fake.calls = str(path), 0
    m.main()
    rows = [json.loads(x) for x in (folder / out / "labeling/rel27.jsonl").read_text(encoding="utf-8").splitlines()]
    return rows, json.loads((folder / out / "labeling/manifest_rel27.json").read_text(encoding="utf-8"))


m.Server, m.build_server, m.model_file = Fake, lambda cfg: "", lambda cfg, name: ""
with tempfile.TemporaryDirectory() as t:
    folder = Path(t)
    lists, train, test = world(folder)
    rows, man = go(folder, "a")
    pairs = [tuple(r["pair"]) for r in rows]
    assert len(pairs) == len(set(pairs)) == 26 * 20 and man["complete"] and man["answers_ok"] and man["interim"]["continue"] and man["interim"]["claims"] == 4
    assert [p[1] for p in pairs[:160:40]] == train[:4], "40% đầu theo đúng thứ tự xáo, AR và DE đi cùng nhau"
    assert all(abs(r["score"] - (8.2 if (r["pair"][2] - 100) % 4 == 0 else 2.2)) < 1e-4 for r in rows)
    extra = [json.loads(x) for x in (folder / "a/labeling/q27c_rel27.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(extra) == 3 * 40 - 1 == man["labelled"] and ["ar", "z00", lists["ar", "z00"][0]] not in [r["pair"] for r in extra]
    assert Fake.calls == 40 + 520 + 119

    # Chạy tiếp: bỏ 200 dòng cuối và một nửa số cặp S/R/N, kết quả phải như cũ và chỉ chấm phần thiếu.
    old = folder / "input/old/labeling"
    old.mkdir(parents=True)
    (old / "rel27.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:-200]), encoding="utf-8")
    (old / "q27c_rel27.jsonl").write_text("".join(json.dumps(r) + "\n" for r in extra[:60]), encoding="utf-8")
    again, man2 = go(folder, "b")
    assert sorted(map(json.dumps, again)) == sorted(map(json.dumps, rows)) and man2["complete"] and Fake.calls == 40 + 200 + 59
    assert man2["interim"] == man["interim"]

    # Hai nửa A và B: không chồng nhau, hợp lại đúng bằng lượt đủ.
    for p in old.iterdir():
        p.unlink()
    a, man_a = go(folder, "pa", PART="A")
    assert Fake.calls == 40 + 7 * 40 and man_a["interim"] == man["interim"] and man_a["complete"] and man_a["labelled"] == 0
    b, man_b = go(folder, "pb", PART="B")
    assert Fake.calls == 40 + 6 * 40 + 119 and man_b["interim"] is None and man_b["complete"] and man_b["labelled"] == 119
    assert [r["pair"][1] for r in b[::40]] == train[7:] + test
    assert sorted(map(json.dumps, a + b)) == sorted(map(json.dumps, rows))

    # LLM kém: dừng sau 40%, không chấm test, manifest ghi chưa đủ.
    for p in old.iterdir():
        p.unlink()
    Fake.quality = -1
    rows, man = go(folder, "c")
    assert len(rows) == 4 * 40 and not man["complete"] and not man["interim"]["continue"] and Fake.calls == 40 + 160

    # Hết ngân sách giữa chừng: BudgetExceeded, phần đã chấm còn trong output.
    Fake.quality = 1
    real, n = m.score.__globals__["check_budget"], [0]

    def spent(cfg, what):
        n[0] += "train tiếp theo" in what
        if n[0] > 1:
            raise settings.BudgetExceeded("hết giờ")
    m.score.__globals__["check_budget"] = spent
    try:
        go(folder, "d")
        raise AssertionError("phải dừng vì hết ngân sách")
    except settings.BudgetExceeded:
        pass
    m.score.__globals__["check_budget"] = real
    kept = (folder / "d/labeling/rel27.jsonl").read_text(encoding="utf-8").splitlines()
    assert 160 <= len(kept) < 240 and len(kept) % 20 == 0

assert re.search(r"0 to 9", m.REL_PROMPT) and m.REL_SYSTEM.startswith("You are a careful")
print("TEST REL27 ĐẠT")
