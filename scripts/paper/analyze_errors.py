"""Phân tích OOF cho paper: ablation prior (V1), CI Task 2 (V2), phân tích lỗi (V3).

python scripts/paper/analyze_errors.py <thư mục có oof_top10-*.parquet và oof_gold-*.parquet> <file .md ra> "<mô tả nguồn>" [cấu hình phân tích lỗi, mặc định v4_ens]
Dùng được cho outputs/paper/local (pool A) và cho gói tải về của notebook v4.3. Mọi CI là 95%, bootstrap theo claim_id:
AR và DE của cùng claim luôn được lấy mẫu cùng nhau.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["Supports", "Refutes", "Not Enough Information"]
SHORT = ["S", "R", "NEI"]
SAMPLES = 10_000
source, target, note = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
only = lambda stem: next(iter(sorted(source.glob(f"{stem}-*.parquet"))))  # noqa: E731
top, gold = pd.read_parquet(only("oof_top10")), pd.read_parquet(only("oof_gold"))
experiments = list(dict.fromkeys(gold["experiment"]))
claim_ids = sorted(gold["claim_id"].unique())
index_of = {c: i for i, c in enumerate(claim_ids)}
rng = np.random.default_rng(27)
WEIGHTS = rng.multinomial(len(claim_ids), np.full(len(claim_ids), 1 / len(claim_ids)), size=SAMPLES).astype("float64")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def ci(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return f"{point:+.4f} [{lo:+.4f}, {hi:+.4f}]" + (" *" if lo > 0 or hi < 0 else "")


def task1(name):
    """(claim x ngôn ngữ) điểm Task 1; NaN nếu claim không có cặp Supports/Refutes."""
    out = np.full((len(claim_ids), 2), np.nan)
    g, t = gold[gold["experiment"] == name], top[top["experiment"] == name].sort_values("rank")
    tops = {k: v.tolist() for k, v in t.groupby(["lang", "claim_id"])["abstract_id"]}
    for (lang, claim), rows in g.groupby(["lang", "claim_id"]):
        evident = rows["gold"] != LABELS[2]
        rel, non = set(rows["abstract_id"][evident]), set(rows["abstract_id"][~evident])
        if not rel:
            continue
        order, m, seen, total = tops[lang, claim], min(len(rel), len(non)), 0, 0.0
        for d in order:
            if d in rel:
                total += 1 if m == 0 else 1 - min(seen, m) / m
            elif d in non:
                seen += 1
        parts = [len(set(order[:c]) & rel) / min(len(rel), c) for c in (2, 5, 10)] + [total / len(rel)]
        out[index_of[claim], ["ar", "de"].index(lang)] = np.mean(parts)
    return out


def mean_diff(diff, mask=None):
    """Δ trung bình (AR, DE, TB) với CI; diff: claim x 2."""
    diff = np.column_stack([diff, diff.mean(1)])
    valid = ~np.isnan(diff[:, 2]) & (True if mask is None else mask)
    w = WEIGHTS[:, valid]
    boot = w @ diff[valid] / w.sum(1, keepdims=True)
    return [ci(diff[valid, j].mean(), boot[:, j]) for j in range(3)], int(valid.sum())


def confusion(name):
    """claim x ngôn ngữ x 9 (gold*3 + dự đoán e2e: ngoài top 10 tính là NEI)."""
    g = gold[gold["experiment"] == name]
    y = g["gold"].map(LABELS.index).to_numpy()
    pred = g["label"].map(LABELS.index, na_action="ignore").fillna(2).astype(int).to_numpy()
    pred = np.where(g["rank"].fillna(10**6).to_numpy(dtype="int64") <= 10, pred, 2)
    out = np.zeros((len(claim_ids), 2, 9))
    np.add.at(out, (g["claim_id"].map(index_of).to_numpy(), (g["lang"] == "de").to_numpy(int), y * 3 + pred), 1)
    return out


def class_f1(cm):
    cm = cm.reshape(*cm.shape[:-1], 3, 3)
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    return 2 * diag / np.maximum(1, cm.sum(-1) + cm.sum(-2))


def t2_diff(a, b):
    cells, boots, points = [], [], []
    for lang in (0, 1):
        ca, cb = CM[a][:, lang], CM[b][:, lang]
        boots.append(class_f1(WEIGHTS @ ca).mean(-1) - class_f1(WEIGHTS @ cb).mean(-1))
        points.append(class_f1(ca.sum(0)).mean() - class_f1(cb.sum(0)).mean())
        cells.append(ci(points[-1], boots[-1]))
    return cells + [ci(np.mean(points), np.mean(boots, 0))]


T1 = {n: task1(n) for n in experiments}
CM = {n: confusion(n) for n in experiments}
main = sys.argv[4] if len(sys.argv) > 4 else "v4_ens"
out = ["# Phân tích OOF: ablation prior, Task 2 và lỗi", "",
       f"> Sinh tự động bởi `scripts/paper/analyze_errors.py`. Nguồn: {note}. Không sửa tay.", "",
       f"Số trên train theo OOF 5 fold. CI 95%, bootstrap theo claim, {SAMPLES:,} mẫu, chưa hiệu chỉnh so sánh nhiều lần. `*` = CI không chứa 0.", ""]

out += ["## P1. Điểm từng cấu hình", "", table(["Cấu hình", "T1 AR", "T1 DE", "T1 TB", "T2 e2e AR", "T2 e2e DE"], [
    [f"`{n}`", *[f"{v:.4f}" for v in (*np.nanmean(T1[n], 0), np.nanmean(T1[n]))],
     *[f"{class_f1(CM[n][:, l].sum(0)).mean():.4f}" for l in (0, 1)]] for n in experiments]), ""]

T1_PAIRS = [("Cả nhóm prior, ensemble", "v4_ens", "v4_ens_np"), ("Cả nhóm prior, LightGBM", "ltr_v4", "ltr_v4_np"),
            ("Cả nhóm prior, LogReg", "logreg_v4", "logreg_v4_np"), ("Cả nhóm prior, ensemble, bộ seed khác", "v4_ens@seed2", "v4_ens_np@seed2"),
            ("Chỉ prior phổ biến (`prior_*`)", "v4_ens_pop", "v4_ens_np"), ("Chỉ láng giềng (`nn_*`)", "v4_ens_nn", "v4_ens_np"),
            ("Thêm láng giềng khi đã có phổ biến", "v4_ens", "v4_ens_pop"),
            ("5 seed, không prior", "ltr_v4_np", "ltr_ft_nliFT"), ("Ensemble so với LightGBM, không prior", "v4_ens_np", "ltr_v4_np"),
            ("Ensemble so với LightGBM, có prior", "v4_ens", "ltr_v4"), ("Cả tầng v4", "v4_ens", "ltr_ft_nliFT"),
            ("LLM rerank (qwenft)", "v4_ens_qft", "v4_ens"), ("Lượt gộp cuối so với `mt2`", "final", "mt2"), ("Lượt gộp cuối so với `br_s10`", "final", "br_s10"),
            ("`mlft_full` so với `mlft`", "mlft_full", "mlft")]
out += ["## P2. Task 1: so sánh ghép cặp", "", table(["So sánh", "Mới − mốc", "Δ AR", "Δ DE", "Δ TB"], [
    [label, f"`{a}` − `{b}`", *mean_diff(T1[a] - T1[b])[0]] for label, a, b in T1_PAIRS if a in T1 and b in T1]), ""]

if main == "v4_ens" and "v4_ens_np" in T1:
    g = gold[(gold["experiment"] == main) & (gold["lang"] == "ar")]
    folds = g.groupby("abstract_id")["fold"].agg(set)
    evident = g[g["gold"] != LABELS[2]]
    seen = evident.apply(lambda r: len(folds[r["abstract_id"]] - {r["fold"]}) > 0, axis=1)
    has = np.zeros(len(claim_ids), bool)
    has[[index_of[c] for c in evident["claim_id"][seen]]] = True
    rows = []
    for label, mask in (("Có ít nhất một abstract S/R đã được gán nhãn ở claim thuộc fold khác", has), ("Không có", ~has)):
        cells, n = mean_diff(T1["v4_ens"] - T1["v4_ens_np"], mask)
        rows.append([label, n, *cells])
    out += ["## P3. Prior giúp claim nào", "",
            f"{seen.mean():.1%} cặp S/R có abstract từng được gán nhãn với một claim ở fold khác. Δ = `v4_ens` − `v4_ens_np`.", "",
            table(["Nhóm claim", "Số claim", "Δ AR", "Δ DE", "Δ TB"], rows), ""]

T2_PAIRS = [("`stack` so với `nliFT` (hiệu chỉnh trên train)", "v4_ens", "v4_ens_nliFT"),
            ("`stack` so với `nliFT` (hiệu chỉnh lồng fold)", "v4_ens", "v4_ens_nliFT_nested"),
            ("NLI fine-tune so với zero-shot (lồng fold)", "v4_ens_nliFT_nested", "v4_ens_nli0_nested"),
            ("Thêm LLM vào `stack`", "v4_ens_llm", "v4_ens"), ("Prior, cùng `stack`", "v4_ens", "v4_ens_np"),
            ("qwenft, cùng `stack`", "v4_ens_qft", "v4_ens"), ("Nhãn từ Qwen3.5-9B, cùng thứ hạng `mlft`", "final", "mlft"),
            ("Lượt gộp cuối so với `mt2`", "final", "mt2")]
out += ["## P4. Task 2 e2e: so sánh ghép cặp", "", table(["So sánh", "Δ AR", "Δ DE", "Δ TB"], [
    [label, *t2_diff(a, b)] for label, a, b in T2_PAIRS if a in CM and b in CM]), ""]

out += [f"## P5. Cặp gold bị mất ở đâu (`{main}`)", ""]
g = gold[gold["experiment"] == main].copy()
g["stage"] = pd.cut(g["rank"].fillna(10**6).astype("int64"), [0, 10, 30, 10**5, 10**7], labels=["Top 10", "Hạng 11–30", "Hạng > 30", "Ngoài pool"])
rows = []
for lang in ("ar", "de"):
    for label, short in zip(LABELS, SHORT):
        part = g[(g["lang"] == lang) & (g["gold"] == label)]
        rows.append([f"{lang.upper()} {short}", len(part), *[f"{v:.1%}" for v in part["stage"].value_counts(normalize=True, sort=False)]])
out += [table(["Nhóm", "Số cặp", "Top 10", "Hạng 11–30", "Hạng > 30", "Ngoài pool"], rows), ""]

out += [f"## P6. Task 2: lỗi theo nhãn (`{main}`, chỉ các cặp gold đã vào top 10)", ""]
rows = []
for lang in ("ar", "de"):
    for label, short in zip(LABELS, SHORT):
        part = g[(g["lang"] == lang) & (g["gold"] == label) & (g["stage"] == "Top 10")]
        rows.append([f"{lang.upper()} gold {short}", len(part), *[f"{(part['label'] == p).mean():.1%}" for p in LABELS]])
out += [table(["Nhóm", "Số cặp", "Đoán S", "Đoán R", "Đoán NEI"], rows), ""]
out += [table(["F1 e2e theo lớp", "S", "R", "NEI"], [[l, *[f"{v:.3f}" for v in class_f1(CM[main][:, j].sum(0))]] for j, l in enumerate(("AR", "DE"))]), ""]
perfect = []
for j, l in enumerate(("AR", "DE")):
    part = g[g["lang"] == ("ar", "de")[j]]
    y = part["gold"].map(LABELS.index).to_numpy()
    p = np.where((part["stage"] == "Top 10").to_numpy(), y, 2)
    perfect.append([l, f"{class_f1(np.bincount(y * 3 + p, minlength=9).astype(float)).mean():.3f}"])
out += ["Trần của bộ gán nhãn: macro-F1 e2e nếu mọi cặp trong top 10 được gán đúng nhãn.", "", table(["Ngôn ngữ", "Trần"], perfect), ""]

s = T1[main]
valid = ~np.isnan(s[:, 0])
out += [f"## P7. AR so với DE trên cùng claim (`{main}`)", "",
        f"Δ T1 (AR − DE): {ci(np.mean(s[valid, 0] - s[valid, 1]), WEIGHTS[:, valid] @ (s[valid, 0] - s[valid, 1]) / WEIGHTS[:, valid].sum(1))}", ""]
wide = g[g["gold"] != LABELS[2]].pivot(index=["claim_id", "abstract_id"], columns="lang", values="stage").astype(str)
tab = pd.crosstab(wide["ar"], wide["de"])
order = [c for c in ("Top 10", "Hạng 11–30", "Hạng > 30", "Ngoài pool") if c in tab.index]
out += ["Số cặp S/R theo tầng mất, hàng = AR, cột = DE:", "", table(["AR \\ DE", *order], [[r, *[int(tab.loc[r].get(c, 0)) for c in order]] for r in order]), ""]
out += ["Tỷ lệ claim có T1 = 0: " + ", ".join(f"{l} {np.mean(s[valid, j] == 0):.1%}" for j, l in enumerate(("AR", "DE")))
        + f"; cả hai cùng bằng 0: {np.mean((s[valid] == 0).all(1)):.1%}.", ""]
target.write_text("\n".join(out), encoding="utf8", newline="\n")
print("\n".join(out))
