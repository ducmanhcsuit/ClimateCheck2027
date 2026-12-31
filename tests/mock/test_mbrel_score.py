"""Kiểm tra notebook 29 (mbrel) với ModernBERT tí hon trên dữ liệu giả của test_dlrel: chạy trọn đường học và chấm, đổi tên file, chạy tiếp.
    py -3.14 tests/mock/test_mbrel_score.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dlrel as t  # noqa: E402
from climatecheck.common.settings import file_hash  # noqa: E402
from climatecheck.labeling import rel_nli_modern as m  # noqa: E402


def tiny(folder):
    from transformers import AutoTokenizer, ModernBertConfig, ModernBertForSequenceClassification
    t.tiny_model(folder)  # lấy tokenizer
    (folder / "config.json").unlink()
    (folder / "model.safetensors").unlink()
    names = {0: "entailment", 1: "neutral", 2: "contradiction"}
    ModernBertForSequenceClassification(ModernBertConfig(
        vocab_size=len(AutoTokenizer.from_pretrained(folder)), hidden_size=256, num_hidden_layers=2, num_attention_heads=4, intermediate_size=512, pad_token_id=0, cls_token_id=1, sep_token_id=2,
        bos_token_id=1, eos_token_id=2, classifier_pooling="mean", id2label=names, label2id={v: k for k, v in names.items()})).save_pretrained(folder)


def run(folder, out):
    (folder / "config.json").write_text(json.dumps({"INPUT_ROOT": str(folder / "input"), "WORK_DIR": str(folder / out), "LOCAL_MODELS": {"dl": str(folder / "model")}, "MAX_DEVICES": 1, "LIMIT": 0}), encoding="utf-8")
    os.environ["CC27_CONFIG"] = str(folder / "config.json")
    m.main()
    where = folder / out / "labeling"
    assert not (where / "dlrel.jsonl").exists() and not (where / "manifest_dlrel.json").exists()
    man = json.loads((where / "manifest_mbrel.json").read_text(encoding="utf-8"))
    assert man["sha256"] == {"mbrel.jsonl": file_hash(where / "mbrel.jsonl")} and man["version"] == m.VERSION and man["complete"] and man["valid"]
    return {tuple(r["pair"]): r["score"] for r in map(json.loads, (where / "mbrel.jsonl").read_text(encoding="utf-8").splitlines())}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        _, lists, _ = t.world(folder)
        tiny(folder / "model")
        a = run(folder, "a")
        assert set(a) == {(*k, d) for k, v in lists.items() for d in v}
        (folder / "input/old").mkdir()
        for f in range(5):
            (folder / f"input/old/dlrel_fold{f}.json").write_bytes((folder / f"a/labeling/dlrel_fold{f}.json").read_bytes())
        assert run(folder, "b") == a  # chạy tiếp từ đủ 5 fold: không học lại
    print("TEST MBREL SCORE ĐẠT")
