"""Bước 0 của t2_ctx (KC3): điểm của các abstract khác cùng claim có chỉ đúng hướng S/R không. Đăng ký trước trong PROGRESS.md (2026-12-27).
    py -3.14 scripts/llm_gate/t2_context.py
Chỉ đọc tệp có sẵn: dự đoán OOF của phiên F và điểm q9c. Không chạy mô hình nào."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
RUN = "cc27-v5.12.0-E4-20261226T210230152232Z"
S, R, N = "Supports", "Refutes", "Not Enough Information"
HELP_MIN, HARM_MAX = .50, .10

folder = ROOT / f"outputs/submissions-{RUN}"
gold = pd.read_parquet(folder / f"oof_gold-{RUN}.parquet").query("experiment == 'final_full'")
top = pd.read_parquet(folder / f"oof_top10-{RUN}.parquet")
margin = defaultdict(dict)  # (ngôn ngữ, claim) -> {abstract: P(S) − P(R)}
for line in (ROOT / "outputs/llm_gate/t2/q9c.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    lang, claim, doc = row["pair"]
    margin[lang, claim][doc] = row["p"][0] - row["p"][1]
if {(a, b, c) for (a, b), d in margin.items() for c in d} != set(zip(gold["lang"], gold["claim_id"], gold["abstract_id"])):
    raise ValueError("q9c không phủ đúng các cặp có nhãn")
votes = defaultdict(dict)  # cùng phép đếm với nhãn NLI tinh chỉnh trên đủ top 10
for lang, claim, doc, label in top.query("experiment == 'ltr_mlft_full'")[["lang", "claim_id", "abstract_id", "label"]].itertuples(index=False):
    votes[lang, claim][doc] = {S: 1, R: -1, N: 0}[label]


def direction(source, lang, claim, doc):
    others = [v for d, v in source[lang, claim].items() if d != doc]
    return int(np.sign(np.mean(others))) if others else 0


pairs = gold[(gold["rank"] <= 10) & gold["gold"].isin([S, R])].copy()
if pairs["label"].isna().any():
    raise ValueError("Thiếu nhãn của final_full trong top 10")
pairs["truth"] = pairs["gold"].map({S: 1, R: -1})
pairs["guess"] = pairs["label"].map({S: 1, R: -1, N: 0})
print(f"Cặp gold S/R trong top 10: {len(pairs)} · đoán đúng {(pairs.guess == pairs.truth).sum()} · đảo S/R {(pairs.guess == -pairs.truth).sum()} · đoán NEI {(pairs.guess == 0).sum()}")


def report(name, source):
    d = np.asarray([direction(source, *k) for k in zip(pairs["lang"], pairs["claim_id"], pairs["abstract_id"])])
    truth, guess, lang = pairs["truth"].to_numpy(), pairs["guess"].to_numpy(), pairs["lang"].to_numpy()
    wrong, right = guess == -truth, guess == truth
    helps, harms = wrong & (d == truth), right & (d == -truth)
    ids, claim = np.unique(pairs["claim_id"], return_inverse=True)  # claim AR và DE song song đi cùng nhau
    count = lambda mask: np.bincount(claim, weights=mask, minlength=len(ids))  # noqa: E731
    draws = np.random.default_rng(27).integers(0, len(ids), size=(10000, len(ids)))
    out = {}
    for label, some, base in (("giúp h", helps, wrong), ("hại g", harms, right)):
        boot = count(some)[draws].sum(1) / count(base)[draws].sum(1)
        out[label] = some.sum() / base.sum()
        low, high = np.percentile(boot, [2.5, 97.5])
        each = " · ".join(f"{l} {some[lang == l].sum()}/{base[lang == l].sum()} = {some[lang == l].sum() / base[lang == l].sum():.3f}" for l in ("ar", "de"))
        print(f"{name} · {label}: {some.sum()}/{base.sum()} = {out[label]:.3f} [{low:.3f}, {high:.3f}] · {each}")
    silent = " · ".join(f"{t} {(d[m] == 0).sum()}" for t, m in (("lỗi đảo", wrong), ("đúng", right)))
    print(f"{name} · không chỉ hướng: {silent} · đổi nhãn máy móc: sửa {helps.sum()}, làm sai {harms.sum()}")
    for t, n in ((1, "S"), (-1, "R")):
        w, r = wrong & (truth == t), right & (truth == t)
        print(f"{name} · gold {n}: h {helps[w].sum()}/{w.sum()} = {helps[w].mean():.3f} · g {harms[r].sum()}/{r.sum()} = {harms[r].mean():.3f}")
    return out["giúp h"], out["hại g"]


h, g = report("CHÍNH (q9c, cặp có nhãn)", margin)
passed = h >= HELP_MIN and g <= HARM_MAX
print(f"CỔNG t2_ctx: {'QUA' if passed else 'KHÔNG QUA'} (h {h:.3f}, cần ≥ {HELP_MIN}; g {g:.3f}, cần ≤ {HARM_MAX})")
report("MÔ TẢ (NLI, đủ top 10)", votes)
