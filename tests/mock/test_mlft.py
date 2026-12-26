"""Kiểm tra thí nghiệm mlft trên output của một lượt mock notebook 08 chạy với RUN_MLFT=true (dưới một phút):
  1. nhóm "mlft" có đúng 4 cột, phủ mọi dòng của pool ở cả train và test;
  2. điểm train là OOF: mỗi claim train được chấm bằng đúng model của fold chứa nó, claim test lấy trung bình 5 model;
     điểm khớp cách tính trực tiếp từ checkpoint đã lưu với bản dịch thứ hai của cả AR và DE;
  3. nhóm huấn luyện của fold f không có claim nào của fold f, và không có claim test;
  4. ltr_mlft và logreg_mlft chỉ thêm nhóm "mlft" so với mt2_de;
  5. quy tắc nhận chọn đúng ở các tình huống dựng sẵn, và quy tắc trong manifest khớp phép tính lại từ điểm từng claim.
    py -3.14 tests/mock/test_mlft.py <root mock> <tên lượt chạy>"""
import json
import random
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
space = {}
exec((STAGES / "config.py").read_text(encoding="utf-8"), space)
N = space["N_FOLDS"]

# ---- 1. Bảng feature ----
columns = [c for c in frame.columns if c.startswith("mlft")]
assert sorted(columns) == ["mlft_en", "mlft_en__gap", "mlft_en__rk", "mlft_en__z"], columns
assert frame[columns].notna().all().all()
print(f"1. 4 cột, phủ đủ {len(frame):,} dòng (train và test)")

# ---- 2. Điểm OOF, tính lại từ checkpoint ----
texts = {(l, q): t for l in ("ar", "de") for q, t in json.loads((run / f"claims_{l}_mt2.json").read_text(encoding="utf-8"))["texts"]}
corpus = pd.read_parquet(next((run / "output/00").rglob("corpus.parquet"))).set_index("abstract_id")
device = "cpu" if manifest["devices"] == ["cpu"] else "cuda:0"
dtype = torch.float32 if device == "cpu" else torch.float16
path = json.loads((root / "models.json").read_text(encoding="utf-8"))["rank_en"]
tokenizer = AutoTokenizer.from_pretrained(path)
states = {}
for f in range(N):
    file, = (out / "cc27-cache/finetune").glob(f"mlft-*-fold{f}.pt")
    states[f] = torch.load(file, map_location="cpu")
base = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32)
names = {n for n, _ in base.named_parameters()}
assert all(set(s) == names for s in states.values()), "phải lưu mọi tham số"
assert all(any(not torch.equal(states[f][n], states[0][n]) for n in names) for f in range(1, N)), "các fold phải học ra trọng số khác nhau"
rows = pd.concat([frame[(frame["fold"] == f) & (frame["lang"] == l)].sample(6, random_state=27) for f in range(-1, N) for l in ("ar", "de")]).to_dict("records")
score = np.zeros((N, len(rows)))
for f in range(N):
    model = AutoModelForSequenceClassification.from_pretrained(path, dtype=dtype)
    model.load_state_dict(states[f], strict=False)
    model.to(device).eval()
    with torch.inference_mode():
        for j, r in enumerate(rows):
            tokens = tokenizer([texts[r["lang"], r["claim_id"]]], [corpus.at[r["abstract_id"], "document"]], truncation="only_second",
                               max_length=space["RANK_LENGTH"], return_tensors="pt").to(device)
            score[f, j] = float(model(**tokens).logits.float()[0, 0])
stored = np.asarray([r["mlft_en"] for r in rows])
fold = np.asarray([r["fold"] for r in rows])
train = fold >= 0
right = np.where(train, score[np.maximum(fold, 0), np.arange(len(rows))], score.mean(0))
wrong = np.where(train, score[(np.maximum(fold, 0) + 1) % N, np.arange(len(rows))], score[0])
# Model tí hon cho điểm gần như hằng số, nên so với độ lệch khi dùng nhầm fold thay vì ngưỡng tuyệt đối.
for name, mask in (("train", train), ("test", ~train)):
    error, other = np.abs(right - stored)[mask], np.abs(wrong - stored)[mask]
    ratio = float(np.median(error) / np.median(other))
    assert ratio < .5, (name, ratio, error.max(), np.median(other))
    print(f"2. {name}: sai số trung vị bằng {ratio:.3f} lần độ lệch khi dùng nhầm fold ({mask.sum()} cặp)")

# ---- 3. Nhóm huấn luyện ----
code = (STAGES / "finetune.py").read_text(encoding="utf-8")
code = code[code.index("def bge_steps"):code.index("def train_bge")]
labels = space["LABELS"]
known = frame[["lang", "claim_id", "fold"]].drop_duplicates()
folds = {q: f for q, f in zip(known["claim_id"], known["fold"]) if f >= 0}
keys = [(l, q) for l, q, f in known.itertuples(index=False) if f >= 0]
fake = {k: space[k] for k in space if k.startswith("FT_")} | {
    "LABELS": labels, "train_keys": keys, "FOLD": folds, "judgments": {k: {0: labels[0], 1: labels[2]} for k in keys},
    "CASCADE": {k: list(range(300)) for k in keys}}
exec(code, fake)
for f in range(N):
    used = {k for k, _ in fake["bge_steps"](f, random.Random(1))}
    assert used == {k for k in keys if folds[k[1]] != f}
print("3. Nhóm huấn luyện loại đúng claim của fold đang chấm")

# ---- 4. Feature của các ranker ----
spec = space["EXPERIMENTS"]
for a, b in (("ltr_mlft", "ltr_mt2_de"), ("logreg_mlft", "logreg_mt2_de")):
    assert spec[a]["features"] == spec[b]["features"] + ["mlft"]
    assert {k: v for k, v in spec[a].items() if k not in ("features", "base")} == {k: v for k, v in spec[b].items() if k not in ("features", "base")}
    used, old = (set(manifest["experiments"][n]["info"]["features"]) for n in (a, b))
    assert used - old == set(columns) and not old - used
print("4. Chỉ thêm 4 cột mlft so với mt2_de")

# ---- 5. Quy tắc nhận ----
code = (STAGES / "experiments.py").read_text(encoding="utf-8")
code = code[code.index("def ci95_t1_avg"):code.index('if "mlft" in RESULTS')]


def rule_of(results):
    s = {"np": np, "SEED": space["SEED"], "MLFT_MAX_LANG_DROP": space["MLFT_MAX_LANG_DROP"], "RESULTS": results}
    exec(code, s)
    return s["mlft_rule"]()


def decide(ar, de, mt2_de=0.0, noise=0.0):
    """mlft hơn mt2_de đúng (ar, de); mt2_de hơn mt2 đúng mt2_de ở cả hai ngôn ngữ."""
    rng = np.random.default_rng(0)
    keys = [(l, f"q{i}") for l in ("ar", "de") for i in range(200)]
    make = lambda f: {"per_claim_A": {k: {"mean": f(k)} for k in keys}}  # noqa: E731
    return rule_of({"mt2": make(lambda k: .4), "mt2_de": make(lambda k: .4 + mt2_de),
                    "mlft": make(lambda k: .4 + mt2_de + (ar if k[0] == "ar" else de) + noise * rng.standard_normal())})["accepted"]


assert decide(.01, .01) and decide(-.002, .01)
assert not decide(-.004, .02) and not decide(.02, -.004) and not decide(0, 0) and not decide(.002, .002, noise=.1)
assert not decide(.01, .01, mt2_de=-.02)  # hơn mt2_de nhưng kém mt2: không nhận
got = manifest["validation"]["mlft_rule"]
per = {n: {"per_claim_A": {tuple(k.split(":", 1)): {"mean": v} for k, v in manifest["experiments"][n]["per_claim_t1_A"].items()}} for n in ("mlft", "mt2_de", "mt2")}
again = rule_of(per)
assert got["accepted"] == again["accepted"]
for b in ("mt2_de", "mt2"):
    assert np.allclose(got["against"][b]["avg_ci95"], again["against"][b]["avg_ci95"], atol=2e-5)
assert manifest["experiments"]["mlft"]["vs_base"]["base"] == "mt2_de" and manifest["experiments"]["mlft"]["archive"]
print("5. Quy tắc đúng ở 7 tình huống, khớp manifest\nĐẠT")
