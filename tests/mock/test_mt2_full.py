"""Kiểm tra thí nghiệm mt2_full trên output của một lượt mock notebook 08 chạy với RUN_MT2_FULL=true (dưới một phút):
  1. nhóm feature có đủ 32 cột; claim DE lặp lại đúng điểm cũ; claim AR có điểm khác bản NLLB; ô trống trùng với ô trống của tập được chọn;
  2. điểm AR khớp cách tính trực tiếp từ checkpoint: claim train dùng model ngoài fold của nó, claim test lấy trung bình 5 fold;
  3. ltr_mt2_full và logreg_mt2_full dùng đúng feature của mt2 cộng nhóm mới;
  4. quy tắc nhận chọn đúng ở các tình huống dựng sẵn, và quy tắc trong manifest khớp phép tính lại.
    py -3.14 tests/mock/test_mt2_full.py <root mock> <tên lượt chạy>"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
root, run = Path(sys.argv[1]).resolve(), Path(sys.argv[1]).resolve() / sys.argv[2]
STAGES = Path(__file__).resolve().parents[2] / "src/climatecheck/rerank/stages"
out = run / "output/08"
manifest = json.loads(sorted((out / "submissions").glob("manifest-*.json"))[-1].read_text(encoding="utf-8"))
frame = pd.read_parquet(out / "v5_store/features.parquet")
models = json.loads((root / "models.json").read_text(encoding="utf-8"))
NLI = [f"{part}_{tag}" for part in ("full", "win") for tag in "SRN"]
ar, de = frame["lang"] == "ar", frame["lang"] == "de"

# ---- 1. Bảng feature ----
pairs = {"bge0_mt2": "bge0_en", "bgeft_mt2": "bgeft_en", "qwen4_mt2": "qwen4_orig"} | {
    f"{s}_mt2_{c}": f"{s}_{c}" for s in ("nli0", "nliFT") for c in NLI + ["evid"]}
new = [f"{c}{x}" for c in pairs if not re.search("_(full|win)_", c) for x in ("", "__z", "__rk", "__gap")] + [c for c in pairs if re.search("_(full|win)_", c)]
assert len(new) == 32 and set(new) <= set(frame.columns), sorted(set(new) - set(frame.columns))
chosen = {"bge": frame["bgeft_en"].notna(), "nli": frame["nli0_full_S"].notna()}
for column, old in pairs.items():
    has = frame[column].notna()
    if column == "qwen4_mt2":  # top 30, hẹp hơn tập Qwen cũ (top 60)
        assert (frame.loc[has, old].notna()).all() and has.sum() < frame[old].notna().sum()
    else:
        assert (has == chosen["bge" if column.startswith("bge") else "nli"]).all(), column
    assert np.allclose(frame.loc[de & has, column], frame.loc[de & has, old], atol=1e-6), f"{column}: claim DE phải lặp lại điểm cũ"
    assert (frame.loc[ar & has, column] != frame.loc[ar & has, old]).mean() > .5, f"{column}: claim AR chưa đổi theo bản dịch mới"
    rate = has.groupby(frame["is_test"]).mean()
    assert abs(rate[True] - rate[False]) <= .02, column
print("1. bảng feature: đạt")

# ---- 2. Tính trực tiếp ----
texts = dict(json.loads((run / "claims_ar_mt2.json").read_text(encoding="utf-8"))["texts"])
corpus = pd.read_parquet(next((run / "output/00").rglob("corpus.parquet"))).set_index("abstract_id")
torch.set_grad_enabled(False)


# Đúng thiết bị và kiểu số của notebook 08: trên GPU mọi model chạy fp16, trừ NLI. Tính lại bằng fp32 thì BGE lệch cỡ độ lệch giữa hai bản dịch.
device = "cpu" if manifest["devices"] == ["cpu"] else "cuda:0"


def load(kind, role, state=None):
    model = kind.from_pretrained(models[role], dtype=torch.float32 if device == "cpu" or role == "nli" else torch.float16).to(device).eval()
    if state:
        model.load_state_dict(torch.load(state), strict=False)
    return AutoTokenizer.from_pretrained(models[role]), model


def window(document, title, claim):
    """Cửa sổ ba câu quanh câu trùng từ nhiều nhất với claim; viết lại độc lập với stage scorers."""
    stop = set(re.search(r'stopwords = set\("([^"]+)"', (STAGES / "retrieval.py").read_text(encoding="utf-8")).group(1).split())
    words = lambda text: [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in stop]
    parts = re.split(r"(?<=[.!?])\s+", document[len(title) + 2:] if title else document)
    share = [len(set(words(claim)) & set(words(p))) / max(1, len(words(p))) ** .5 for p in parts]
    if len(parts) <= 3 or max(share) == 0:
        return document
    at = share.index(max(share))
    return " ".join(([title] if title else []) + parts[max(0, at - 1):at + 2])


def ce(tok, model, claim, document):
    return float(model(**tok([claim], [document], truncation="only_second", max_length=512, return_tensors="pt").to(device)).logits[0, 0])


def nli(tok, model, claim, document, title):
    order = [{v.lower(): int(k) for k, v in model.config.id2label.items()}[n] for n in ("entailment", "contradiction", "neutral")]
    return [p for text in (document, window(document, title, claim)) for p in
            model(**tok([text], [claim], truncation="only_first", max_length=512, return_tensors="pt").to(device)).logits[0, order].softmax(-1).tolist()]


def states(name):
    return [next((out / "cc27-cache/finetune").glob(f"{name}-*-fold{f}.pt")) for f in range(5)]


rank, zero = load(AutoModelForSequenceClassification, "rank"), load(AutoModelForSequenceClassification, "nli")
rank_ft = [load(AutoModelForSequenceClassification, "rank", p) for p in states("bgeft")]
nli_ft = [load(AutoModelForSequenceClassification, "nli", p) for p in states("nliFT")]
tok_q, qwen = load(AutoModelForCausalLM, "rerank_qwen")
instruction = re.search(r"QWEN_INSTRUCTION = \((.+?)\)\n", (STAGES / "config.py").read_text(encoding="utf-8") + "\n", re.S).group(1)
instruction = "".join(re.findall(r'"([^"]*)"', instruction))


def qwen_score(claim, document):
    text = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. '
            'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'), \
        f"<Instruct>: {instruction}\n<Query>: {claim}\n<Document>: {document}", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    logits = qwen(torch.tensor([[t for part in text for t in tok_q.encode(part, add_special_tokens=False)]], device=device)).logits[0, -1].float()
    return float(logits[tok_q.convert_tokens_to_ids("yes")] - logits[tok_q.convert_tokens_to_ids("no")])


scored = frame[ar & frame["qwen4_mt2"].notna() & frame["nli0_mt2_full_S"].notna() & frame["bge0_mt2"].notna()]
sample = pd.concat([scored[scored["is_test"]].sample(12, random_state=0), scored[~scored["is_test"]].sample(28, random_state=0)])
# Model tí hon cho điểm gần như hằng số, nên không dùng ngưỡng tuyệt đối: sai số của từng cột phải nhỏ hơn hẳn độ lệch khi dùng nhầm
# bản dịch cũ, và (với scorer tinh chỉnh) khi dùng nhầm model của fold khác.
error, wrong_text, wrong_fold = {}, {}, {}
for row in sample.to_dict("records"):
    claim, title = texts[row["claim_id"]], corpus.at[row["abstract_id"], "title"] or ""
    document = corpus.at[row["abstract_id"], "document"]

    def tuned(folds):
        nli_mean = np.mean([nli(*nli_ft[f], claim, document, title) for f in folds], axis=0)
        return {"bgeft_mt2": np.mean([ce(*rank_ft[f], claim, document) for f in folds])} | dict(zip([f"nliFT_mt2_{c}" for c in NLI], nli_mean))

    want = {"bge0_mt2": ce(*rank, claim, document), "qwen4_mt2": qwen_score(claim, document)}
    want |= dict(zip([f"nli0_mt2_{c}" for c in NLI], nli(*zero, claim, document, title))) | tuned(range(5) if row["is_test"] else [row["fold"]])
    for c, v in want.items():
        error.setdefault(c, []).append(abs(row[c] - v))
        wrong_text.setdefault(c, []).append(abs(row[pairs[c]] - v))
    if not row["is_test"]:
        for c, v in tuned([(row["fold"] + 1) % 5]).items():
            wrong_fold.setdefault(c, []).append(abs(row[c] - v))
assert set(error) == {c for c in pairs if not c.endswith("_evid")}
ratios = {}
for name, wrong in (("bản dịch", wrong_text), ("fold", wrong_fold)):
    ratios[name] = {c: float(np.median(error[c]) / np.median(v)) for c, v in wrong.items()}
    assert max(ratios[name].values()) < .5, (name, ratios[name])  # dùng nhầm thì tỷ lệ gần 1; nhiễu fp16 của bgeft khoảng .2, cột bgeft_en cũ cũng vậy
print(f"2. điểm khớp cách tính trực tiếp trên {len(sample)} cặp, {len(error)} cột: đạt (sai số tối đa {max(map(max, error.values())):.1e}; "
      + "; ".join(f"so với dùng nhầm {n}: tối đa {max(v.values()):.1%}" for n, v in ratios.items()) + ")")

# ---- 3. Feature của ranker ----
exps = manifest["experiments"]
for kind in ("ltr", "logreg"):
    base, full = (exps[f"{kind}_{n}"]["info"]["features"] for n in ("mt2", "mt2_full"))
    assert set(full) - set(base) == set(new) and not set(base) - set(full), set(full) ^ set(base) ^ set(new)
    assert exps[f"{kind}_mt2"]["info"]["seeds"] == exps[f"{kind}_mt2_full"]["info"]["seeds"]
assert exps["mt2_full"]["archive"] and exps["mt2_full"]["vs_base"]["base"] == "mt2"
print("3. ranker chỉ thêm nhóm mới: đạt")

# ---- 4. Quy tắc nhận ----
source = (STAGES / "experiments.py").read_text(encoding="utf-8")
code = source[source.index("def ci95_t1"):source.index("# v5.3.1: phép so phụ")] + source[source.index("def mt2_full_rule"):source.index('if "mt2_full" in RESULTS')]


def rule(delta_ar, noise, delta_de):
    rng = np.random.default_rng(0)
    base = {("ar", f"q{i}"): {"mean": .4} for i in range(400)}
    full = {k: {"mean": .4 + delta_ar + noise * e} for k, e in zip(base, rng.permutation(np.linspace(-1, 1, 400)))}
    space = dict(np=np, SEED=27, MT2_FULL_MAX_DE_DROP=.003, RESULTS={
        "mt2": {"per_claim_A": base}, "mt2_full": {"per_claim_A": full, "vs_base": {"ar": {"delta": delta_ar}, "de": {"delta": delta_de}}}})
    exec(code, space)
    return space["mt2_full_rule"]()


# Nhiễu .1 cho CI 95% rộng khoảng ±.0057 và CI 90% khoảng ±.0047: Δ = .0052 đạt ở mức 90% nhưng phải trượt ở mức 95%.
for args, want in (((.02, .1, .0), True), ((.0052, .1, .0), False), ((.02, .1, -.0029), True), ((.02, .1, -.0031), False), ((-.02, .1, .01), False)):
    assert rule(*args)["accepted"] is want, (args, rule(*args))
got, full, base = manifest["validation"]["mt2_full_rule"], exps["mt2_full"]["per_claim_t1_A"], exps["mt2"]["per_claim_t1_A"]
diff = np.asarray([full[k] - base[k] for k in sorted(full) if k.startswith("ar:")])
assert abs(diff.mean() - got["ar_delta"]) < 1e-4 and got["ar_ci95"][0] <= got["ar_delta"] <= got["ar_ci95"][1]
print("4. quy tắc nhận đúng ở 5 tình huống: đạt")
