"""Kiểm tra notebook 25 (dlrel): chọn cặp học, ranh giới fold, đường học và chấm với DeBERTa tí hon, chạy tiếp.
    py -3.14 tests/mock/test_dlrel.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from climatecheck.common import settings  # noqa: E402
from climatecheck.labeling import rel_blend as rb  # noqa: E402
from climatecheck.labeling import rel_nli_large as m  # noqa: E402

KEY = "k" * 20


def tiny_model(folder):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification, PreTrainedTokenizerFast
    vocab = {w: i for i, w in enumerate(["[PAD]", "[CLS]", "[SEP]", "[UNK]", "GOOD", "bad", "noi", "dung", "en", *map(str, range(300))])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]").save_pretrained(folder)
    DebertaV2ForSequenceClassification(DebertaV2Config(
        vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, relative_attention=True, position_buckets=8,
        pos_att_keys=["p2c", "c2p"], id2label={0: "entailment", 1: "neutral", 2: "contradiction"}, label2id={"entailment": 0, "neutral": 1, "contradiction": 2})).save_pretrained(folder)


def world(folder):
    rng = np.random.default_rng(0)
    shared = folder / "input/nb-00/shared"
    shared.mkdir(parents=True)
    docs, train, test = list(range(100, 400)), [f"t{i:02d}" for i in range(10)], ["z00", "z01"]
    good = set(docs[::4])
    claims = [{"lang": l, "claim_id": q, "claim": f"{l} {q}", "claim_en": q, "split": "train" if q in train else "test", "fold": train.index(q) % 5 if q in train else None}
              for l in rb.LANGUAGES for q in train + test]
    pools = {(c["lang"], c["claim_id"]): [int(x) for x in rng.choice(docs, 250, replace=False)] for c in claims}
    lists = {k: v[:20] for k, v in pools.items()}
    labels = [{"lang": l, "claim_id": q, "abstract_id": d, "label": m.LABELS[int(rng.integers(2))] if d in good else m.LABELS[2]} for l in rb.LANGUAGES for q in train for d in pools[l, q][5:30:2]]
    pq.write_table(pa.table({"abstract_id": docs, "title": ["t"] * len(docs), "document": [("GOOD " if d in good else "bad ") + "noi dung " * 5 for d in docs]}), shared / "corpus.parquet")
    pq.write_table(pa.Table.from_pylist(claims), shared / "claims.parquet")
    pq.write_table(pa.Table.from_pylist(labels), shared / "judgments.parquet")
    (shared / "shared_manifest.json").write_text(json.dumps({"shared_key": KEY, "contract": settings.CONTRACT}), encoding="utf-8")
    (folder / "input/nb-22").mkdir()
    rb.write_pairs(folder / "input/nb-22/rel27_pairs.json", {"pool": 20, "shared_key": KEY}, {"train": train, "test": test}, lists)
    (folder / "input/nb-08").mkdir()
    rows = [(l, q, d, q in test, np.float32(np.log1p(i + 1))) for (l, q), v in pools.items() for i, d in enumerate(v)]
    table = pa.table(dict(zip(("lang", "claim_id", "abstract_id", "is_test", "pool_rank"), map(list, zip(*rows)))))
    pq.write_table(table.set_column(0, "lang", table["lang"].dictionary_encode()), folder / "input/nb-08/features.parquet")
    (folder / "rerank/data").mkdir(parents=True)
    for l in rb.LANGUAGES:
        (folder / f"rerank/data/claims_{l}_mt2.json").write_text(json.dumps({"texts": [[q, f"en {q}"] for q in train + test]}), encoding="utf-8")
    m.RERANK = folder / "rerank"
    return pools, lists, {(r["lang"], r["claim_id"], r["abstract_id"]): m.LABELS.index(r["label"]) for r in labels}


def go(folder, out, **config):
    path = folder / "config.json"
    path.write_text(json.dumps({"INPUT_ROOT": str(folder / "input"), "WORK_DIR": str(folder / out), "LOCAL_MODELS": {"dl": str(folder / "model")}, "MAX_DEVICES": 1} | config), encoding="utf-8")
    os.environ["CC27_CONFIG"] = str(path)
    m.main()
    rows = [json.loads(x) for x in (folder / out / "labeling/dlrel.jsonl").read_text(encoding="utf-8").splitlines()]
    return {tuple(r["pair"]): r for r in rows}, json.loads((folder / out / "labeling/manifest_dlrel.json").read_text(encoding="utf-8"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    assert m.base.RECIPE["epochs"] == 2 and m.RECIPE["epochs"] == 2 and m.RECIPE["length"] == 512
    assert m.evidence([.5, .3, .2]) > m.evidence([.1, .1, .8]) and np.isfinite(m.evidence([0, 0, 1]))
    with tempfile.TemporaryDirectory() as t:
        folder = Path(t)
        pools, lists, label = world(folder)
        tiny_model(folder / "model")
        found = m.pool_candidates(folder / "input/nb-08/features.parquet")
        assert found == {k: sorted(v[20:200]) for k, v in pools.items() if k[1].startswith("t")}, "đúng hạng 21-200, chỉ claim train"
        fold_of = {f"t{i:02d}": i % 5 for i in range(10)}
        for f in range(5):
            rows = m.training_rows(label, fold_of, found, f, 27)
            assert rows == m.training_rows(label, fold_of, found, f, 27) and len({p for p, _ in rows}) == len(rows)
            assert all(fold_of[p[1]] != f for p, _ in rows), "không học claim của fold đang giữ lại"
            extra = [p for p, _ in rows if p not in label]
            assert all(y == label.get(p, 2) for p, y in rows) and all(p[2] in pools[p[:2]][20:200] for p in extra)
            assert len(extra) == 2 * sum(y != 2 for p, y in rows if p in label)
        a, man = go(folder, "a")
        assert set(a) == {(*k, d) for k, v in lists.items() for d in v} and man["valid"] and man["complete"]
        folds = {f: json.loads((folder / f"a/labeling/dlrel_fold{f}.json").read_text(encoding="utf-8")) for f in range(5)}
        assert all(fold_of[r["pair"][1]] == f for f, s in folds.items() for r in s["oof"]), "claim train chỉ được chấm bởi mô hình không học nó"
        k = ("ar", "z00", lists["ar", "z00"][3])
        mean = np.mean([next(r["p"] for r in s["test"] if tuple(r["pair"]) == k) for s in folds.values()], axis=0)
        assert np.allclose(mean, a[k]["p"]) and abs(a[k]["score"] - m.evidence(mean)) < 1e-9
        old = folder / "input/old"  # chạy tiếp: dùng lại 3 fold, chỉ học 2 fold còn thiếu
        old.mkdir()
        for f in (0, 1, 2):
            folds[f]["info"]["minutes"] = -1
            (old / f"dlrel_fold{f}.json").write_text(json.dumps(folds[f]), encoding="utf-8")
        b, man2 = go(folder, "b")
        assert [man2["folds"][str(f)]["minutes"] == -1 for f in range(5)] == [True] * 3 + [False] * 2
        assert all(np.allclose(a[k]["p"], b[k]["p"], atol=1e-4) for k in a)
    print("TEST DLREL ĐẠT")


if __name__ == "__main__":
    main()
