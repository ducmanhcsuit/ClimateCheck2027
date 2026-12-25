"""Kiểm tra thí nghiệm t2_strong trên output của hai lượt mock notebook 08 chạy với RUN_T2_STRONG=true (dưới một phút):
  lượt <giống>: model llm_t2s trùng llm_t2, nên xác suất phải trùng (trừ sai số fp16) và quy tắc KHÔNG ĐẠT;
  lượt <khác>: model llm_t2s khác llm_t2 (--set 08.LOCAL_MODELS), để thấy cột mới thật sự được dùng.
  1. cùng thứ hạng với mt2, xuất ZIP; 2. xác suất và nhãn trùng / khác đúng như trên; 3. quy tắc trong manifest khớp phép tính lại từ
  parquet OOF; 4. quy tắc chọn đúng ở các tình huống dựng sẵn, kể cả khi thứ hạng bị đổi.
    py -3.14 tests/mock/test_t2_strong.py <root mock> <giống> <khác>"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1]).resolve()
STAGES = Path(__file__).resolve().parents[2] / "src/climatecheck/rerank/stages"
LABELS = ["Supports", "Refutes", "Not Enough Information"]


def macro(y, p):
    return float(np.mean([2 * ((y == c) & (p == c)).sum() / max(1, (y == c).sum() + (p == c).sum()) for c in range(3)]))


def load(run):
    out = root / run / "output/08/submissions"
    path = sorted(out.glob("manifest-*.json"))[-1]
    m = json.loads(path.read_text(encoding="utf-8"))
    return out, m, pd.read_parquet(out / f"oof_gold-{m['run_id']}.parquet")


def probability_noise(folder):
    """Trung vị |llm_t2s − llm_t2| trên các shard cùng danh sách cặp, chia cho độ trải giữa các cặp của llm_t2."""
    shards = {n: {tuple(z["doc_id"]): z["score"] for z in map(np.load, (folder / n).glob("*.npz"))} for n in ("llm_t2", "llm_t2s")}
    common = shards["llm_t2"].keys() & shards["llm_t2s"].keys()
    assert len(common) >= 10
    a, b = (np.concatenate([shards[n][k] for k in sorted(common)]) for n in ("llm_t2", "llm_t2s"))
    return float(np.median(np.abs(a - b)) / a.std(0).mean())


def e2e(gold, name):
    """Nhãn e2e từng cặp: cặp ngoài top 10 tính là NEI."""
    g = gold[gold["experiment"] == name].sort_values(["lang", "claim_id", "abstract_id"]).reset_index(drop=True)
    pred = np.where(g["rank"].fillna(999).astype(int) <= 10, g["label"].map(LABELS.index), 2).astype(int)
    return g, g["gold"].map(LABELS.index).to_numpy(), pred


for kind, run in (("giống", sys.argv[2]), ("khác", sys.argv[3])):
    out, m, gold = load(run)
    new, base, rule = m["experiments"]["t2_strong"], m["experiments"]["mt2"], m["validation"]["t2_strong_rule"]
    assert new["per_claim_t1_A"] == base["per_claim_t1_A"] and new["archive"] and base["archive"]
    rows = {n: {l: pd.read_csv(zipfile.ZipFile(out / m["experiments"][n]["archive"]["archive"]).open(f"predictions_{l}.csv")) for l in ("ar", "de")}
            for n in ("t2_strong", "mt2")}
    keys = ["claim_id", "abstract_id", "rank"]
    assert all(rows["t2_strong"][l][keys].equals(rows["mt2"][l][keys]) for l in ("ar", "de"))
    (g, y, a), (h, _, b) = e2e(gold, "t2_strong"), e2e(gold, "mt2")
    assert g[["lang", "claim_id", "abstract_id", "rank"]].equals(h[["lang", "claim_id", "abstract_id", "rank"]])
    changed = float((g["label"] != h["label"]).mean())
    noise = probability_noise(root / run / "output/08/cc27-cache/scores")
    # Model tí hon cho xác suất gần như hằng số, nên sai số fp16 giữa hai lần chấm cũng lật được vài nhãn: ngưỡng đặt trên xác suất gốc.
    assert (noise < .05 and changed <= .01) if kind == "giống" else (noise > .5 and changed > .01), f"{run}: xác suất lệch {noise:.3f}, nhãn khác {changed:.1%}"
    delta = np.mean([macro(y[g["lang"] == l], a[g["lang"] == l]) - macro(y[g["lang"] == l], b[g["lang"] == l]) for l in ("ar", "de")])
    assert abs(delta - rule["avg_delta"]) < 1e-9, (delta, rule)
    # Bootstrap viết cách khác (lấy mẫu từng claim, 1,500 lần): CI phải gần bằng.
    claims = sorted(set(g["claim_id"]))
    of = {(l, q): np.flatnonzero((g["lang"] == l) & (g["claim_id"] == q)) for l in ("ar", "de") for q in claims}
    rng, draws = np.random.default_rng(1), []
    for _ in range(1500):
        pick = rng.integers(0, len(claims), len(claims))
        ix = {l: np.concatenate([of[l, claims[j]] for j in pick]) for l in ("ar", "de")}
        draws.append(np.mean([macro(y[ix[l]], a[ix[l]]) - macro(y[ix[l]], b[ix[l]]) for l in ix]))
    ci = np.percentile(draws, [2.5, 97.5])
    assert np.abs(ci - rule["avg_ci95"]).max() <= .1 * max(np.ptp(ci), 1e-9), (ci, rule["avg_ci95"])
    assert rule["accepted"] == (rule["avg_ci95"][0] > 0) and not (kind == "giống" and rule["accepted"])
    print(f"1-3. {run}: cùng thứ hạng, xác suất lệch {noise:.3f} độ trải, nhãn khác {changed:.1%}, Δ {delta:+.4f}, CI {np.round(ci, 4)} so với {np.round(rule['avg_ci95'], 4)}")

code = (STAGES / "task2.py").read_text(encoding="utf-8")
code = code[code.index("def t2_strong_rule"):code.index('if "t2_strong" in RESULTS')]


def decide(good, bad, reorder=False):
    """good/bad: tỷ lệ cặp mà bản mới sửa đúng / làm sai so với mốc."""
    rng, n = np.random.default_rng(0), 300
    keys = [(l, f"q{i}") for l in ("ar", "de") for i in range(n)]
    y = rng.integers(0, 3, n * 4)
    claim = np.repeat(np.arange(n), 4)
    old = np.where(rng.random(len(y)) < .6, y, (y + 1) % 3)
    new = np.where((old != y) & (rng.random(len(y)) < good), y, np.where((old == y) & (rng.random(len(y)) < bad), (y + 1) % 3, old))
    detail = lambda p: {l: (claim, y, p) for l in ("ar", "de")}
    s = {"np": np, "SEED": 27, "LANGUAGES": ("ar", "de"), "train_keys": keys, "judgments": {k: {1: "x"} for k in keys},
         "by_lang": lambda ks, l: [k for k in ks if k[0] == l],
         "RESULTS": {"mt2": {"train_rank": 1, "test_rank": 1, "t2_e2e_detail": detail(old)},
                     "t2_strong": {"train_rank": 2 if reorder else 1, "test_rank": 1, "t2_e2e_detail": detail(new)}}}
    exec(code, s)
    return s["t2_strong_rule"]()["accepted"]


assert decide(.4, 0) and not decide(0, .4) and not decide(0, 0) and not decide(.03, .02)
try:
    decide(.4, 0, reorder=True)
except ValueError:
    print("4. Quy tắc đúng ở 5 tình huống\nĐẠT")
else:
    raise AssertionError("đổi thứ hạng mà không báo lỗi")
