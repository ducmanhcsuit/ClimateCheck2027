"""Kiểm tra thí nghiệm mt2_de trên output của một lượt mock notebook 08 chạy với RUN_MT2_DE=true (dưới một phút):
  1. nhóm "mt2de" có đủ 13 cột ghép cặp với 13 cột "mt2"; dòng AR trùng hoàn toàn, dòng DE khác;
  2. điểm MiniLM của dòng DE khớp cách tính trực tiếp từ checkpoint với bản dịch DE thứ hai;
  3. ltr_mt2_de và logreg_mt2_de dùng đúng feature của mt2, chỉ đổi tên nhóm;
  4. prior ghép (PriorMt2De): dòng AR lấy từ prior của mt2, dòng DE lấy từ prior của bản dịch DE thứ hai;
  5. quy tắc nhận chọn đúng ở các tình huống dựng sẵn, và quy tắc trong manifest khớp phép tính lại.
    py -3.14 tests/mock/test_mt2_de.py <root mock> <tên lượt chạy>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1]).resolve()
run = root / sys.argv[2]
STAGES = Path(__file__).resolve().parents[2] / "src/climatecheck/rerank/stages"
out = run / "output/08"
manifest = json.loads(sorted((out / "submissions").glob("manifest-*.json"))[-1].read_text(encoding="utf-8"))
frame = pd.read_parquet(out / "v5_store/features.parquet")
ar, de = (frame["lang"] == l for l in ("ar", "de"))

# ---- 1. Bảng feature ----
new = [c for c in frame.columns if "mt2de" in c]
pairs = {c: c.replace("mt2de", "mt2") for c in new}
assert len(new) == 13 and set(pairs.values()) <= set(frame.columns), new
for c, old in pairs.items():
    assert np.array_equal(frame.loc[ar, c], frame.loc[ar, old], equal_nan=True), f"{c}: dòng AR khác mt2"
    assert not np.array_equal(frame.loc[de, c], frame.loc[de, old], equal_nan=True), f"{c}: dòng DE không đổi"
print("1. 13 cột, dòng AR trùng mt2, dòng DE khác")

# ---- 2. MiniLM trên bản dịch DE thứ hai, tính lại từ checkpoint ----
source = {q: t for q, t in json.loads((run / "claims_de_mt2.json").read_text(encoding="utf-8"))["texts"]}
corpus = pd.read_parquet(next((run / "output/00").rglob("corpus.parquet"))).set_index("abstract_id")
space = {}
exec((STAGES / "config.py").read_text(encoding="utf-8"), space)
device = "cpu" if manifest["devices"] == ["cpu"] else "cuda:0"  # đúng thiết bị và kiểu số của notebook 08
path = json.loads((root / "models.json").read_text(encoding="utf-8"))["rank_en"]
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32 if device == "cpu" else torch.float16).to(device).eval()
# Model tí hon cho điểm gần như hằng số: sai số phải nhỏ hơn hẳn độ lệch khi dùng nhầm bản NLLB, không dùng ngưỡng tuyệt đối.
error, wrong = [], []
with torch.inference_mode():
    for row in frame[de].sample(40, random_state=27).to_dict("records"):
        tokens = tokenizer([source[row["claim_id"]]], [corpus.at[row["abstract_id"], "document"]], truncation="only_second", max_length=space["RANK_LENGTH"], return_tensors="pt")
        value = float(model(**tokens.to(device)).logits[0, 0])
        error.append(abs(value - row["minilm_mt2de"]))
        wrong.append(abs(value - row["minilm_en"]))
ratio = float(np.median(error) / np.median(wrong))
assert ratio < .5, ratio
print(f"2. 40 điểm MiniLM khớp cách tính trực tiếp: sai số trung vị bằng {ratio:.3f} lần độ lệch khi dùng nhầm bản NLLB")

# ---- 3. Feature của các ranker ----
spec = space["EXPERIMENTS"]
for a, b in (("ltr_mt2_de", "ltr_mt2"), ("logreg_mt2_de", "logreg_mt2")):
    assert [f.replace("mt2de", "mt2") for f in spec[a]["features"]] == spec[b]["features"]
    assert {k: v for k, v in spec[a].items() if k not in ("features", "base")} == {k: v for k, v in spec[b].items() if k not in ("features", "base")}
print("3. Cùng cấu hình với mt2, chỉ đổi nhóm feature")

# ---- 4. Prior ghép ----
code = (STAGES / "mt2.py").read_text(encoding="utf-8")
code = code[code.index("class PriorMt2De:"):code.index("MT2_DE_FEATURES = {}")]


class FakePrior:
    COLUMNS = ("p",)

    def __init__(self, knn=None, texts=None):
        self.value = 2.0 if texts == "de" else 1.0

    def columns(self, rows, outer):
        return {"p": np.full(len(rows), self.value + 10 * outer)}


fake = {"np": np, "PRIOR_MT2": FakePrior(), "PriorIndex": FakePrior, "PRIOR_KNN": 5, "VIEW_TEXT": {"mt2de": "de"}}
exec(code, fake)
got = fake["PriorMt2De"]().columns([(("ar", "x"), 0), (("de", "x"), 0), (("ar", "y"), 1)], 1)["p"]
assert got.tolist() == [11.0, 12.0, 11.0], got
print("4. Prior ghép đúng theo ngôn ngữ và fold")

# ---- 5. Quy tắc nhận ----
code = (STAGES / "experiments.py").read_text(encoding="utf-8")
ci = code[code.index("def ci95_t1"):code.index("# v5.3.1: phép so phụ")]
rule_code = code[code.index("def mt2_de_rule"):code.index('if "mt2_de" in RESULTS')]


def decide(de_shift, ar_shift, noise=0.0):
    rng = np.random.default_rng(0)
    base = {(l, f"q{i}"): {"mean": 0.4} for l in ("ar", "de") for i in range(200)}
    shifted = {k: {"mean": 0.4 + (de_shift if k[0] == "de" else ar_shift) + noise * rng.standard_normal()} for k in base}
    delta = {l: {"delta": float(np.mean([shifted[k]["mean"] - 0.4 for k in base if k[0] == l]))} for l in ("ar", "de")}
    s = {"np": np, "SEED": 27, "MT2_DE_MAX_AR_DROP": space["MT2_DE_MAX_AR_DROP"],
         "RESULTS": {"mt2": {"per_claim_A": base}, "mt2_de": {"per_claim_A": shifted, "vs_base": delta}}}
    exec(ci + rule_code, s)
    return s["mt2_de_rule"]()["accepted"]


assert decide(.01, 0) and decide(.01, -.002)
assert not decide(.01, -.004) and not decide(-.01, .02) and not decide(.0, .02) and not decide(.002, 0, noise=.1)
rule, exps = manifest["validation"]["mt2_de_rule"], manifest["experiments"]
assert rule["accepted"] == bool(rule["de_ci95"][0] > 0 and rule["ar_delta"] >= -.003) and exps["mt2_de"]["vs_base"]["base"] == "mt2"
assert exps["mt2_de"]["archive"] and exps["mt2"]["archive"]
print("5. Quy tắc đúng ở 6 tình huống, khớp manifest\nĐẠT")
