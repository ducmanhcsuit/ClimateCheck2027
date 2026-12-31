"""Kiểm tra notebook 30 (dlhard) với DeBERTa tí hon trên dữ liệu giả của test_dlrel: negative chỉ lấy trong danh sách của chính claim, chạy trọn, đổi tên file.
    py -3.14 tests/mock/test_dlhard.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dlrel as t  # noqa: E402
from climatecheck.common.settings import file_hash  # noqa: E402
from climatecheck.labeling import rel_nli_hard as m  # noqa: E402


def tiny(folder):
    from transformers import AutoTokenizer, DebertaV2Config, DebertaV2ForSequenceClassification
    t.tiny_model(folder)
    names = {0: "entailment", 1: "neutral", 2: "contradiction"}
    DebertaV2ForSequenceClassification(DebertaV2Config(
        vocab_size=len(AutoTokenizer.from_pretrained(folder)), hidden_size=256, num_hidden_layers=2, num_attention_heads=4, intermediate_size=512, relative_attention=True, position_buckets=8,
        pos_att_keys=["p2c", "c2p"], id2label=names, label2id={v: k for k, v in names.items()})).save_pretrained(folder)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        _, lists, label = t.world(folder)
        tiny(folder / "model")
        (folder / "config.json").write_text(json.dumps({"INPUT_ROOT": str(folder / "input"), "WORK_DIR": str(folder / "a"), "LOCAL_MODELS": {"dl": str(folder / "model")}, "MAX_DEVICES": 1, "LIMIT": 0}), encoding="utf-8")
        os.environ["CC27_CONFIG"] = str(folder / "config.json")
        seen, original = [], m.rel.training_rows
        m.rel.training_rows = lambda *a: (seen.append((a[3], original(*a))), seen[-1][1])[1]
        m.main()
        for fold, rows in seen:
            extra = [p for p, _ in rows if p not in label]
            assert extra and all(p[2] in lists[p[:2]] and y == 2 for p, y in rows if p not in label) and all(int(p[1][1:]) % 5 != fold for p, _ in rows)
        assert len(seen) == 5
        where = folder / "a/labeling"
        man = json.loads((where / "manifest_dlhard.json").read_text(encoding="utf-8"))
        assert man["valid"] and man["complete"] and man["version"] == m.VERSION and man["sha256"] == {"dlhard.jsonl": file_hash(where / "dlhard.jsonl")} and not (where / "dlrel.jsonl").exists()
        assert all("top20" in json.loads((where / f"dlrel_fold{f}.json").read_text(encoding="utf-8"))["recipe"]["neg_ranks"] for f in range(5)), "process con phải dùng công thức mới"
        assert {tuple(json.loads(x)["pair"]) for x in (where / "dlhard.jsonl").read_text(encoding="utf-8").splitlines()} == {(*k, d) for k, v in lists.items() for d in v}
    print("TEST DLHARD ĐẠT")
