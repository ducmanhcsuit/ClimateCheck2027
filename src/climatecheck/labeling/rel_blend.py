"""Trộn thứ hạng của ranker với điểm mức bằng chứng của LLM trong danh sách top 20, và T1 của kết quả (V36, PROGRESS.md 2026-12-28).

Dùng chung cho điểm dừng giữa kỳ của notebook 23 (GPU) và quy tắc nhận ở notebook 22 (CPU). Chỉ cần NumPy."""
import base64
import gzip
import json
from pathlib import Path

import numpy as np

ALPHAS = tuple(round(.1 * i, 1) for i in range(11))  # trọng số của LLM
LANGUAGES = ("ar", "de")


def write_pairs(path, meta, order, pairs):
    """order: {"train": [claim_id], "test": [claim_id]}; pairs: {(lang, claim_id): [abstract_id theo thứ hạng]}."""
    lists = {l: {q: list(map(int, v)) for (lang, q), v in sorted(pairs.items()) if lang == l} for l in LANGUAGES}
    packed = base64.b64encode(gzip.compress(json.dumps(lists).encode(), mtime=0)).decode()
    Path(path).write_text(json.dumps(meta | {"order": order, "pairs_gz": packed}, ensure_ascii=False), encoding="utf-8")


def read_pairs(path):
    found = json.loads(Path(path).read_text(encoding="utf-8"))
    lists = json.loads(gzip.decompress(base64.b64decode(found.pop("pairs_gz"))))
    return found, {(l, q): docs for l, by_claim in lists.items() for q, docs in by_claim.items()}


def t1(order, relevant, nonrelevant):
    """T1 một claim, đúng công thức của t1_report (stage pool), scheme A."""
    top, R, low = list(order)[:10], len(relevant), min(len(relevant), len(nonrelevant))
    recall = [len(relevant.intersection(top[:c])) / min(R, c) for c in (2, 5, 10)]
    seen, total = 0, 0.
    for doc in top:
        if doc in relevant:
            total += 1 - min(seen, low) / low if low else 1.
        elif doc in nonrelevant:
            seen += 1
    return (sum(recall) + total / R) / 4


def percentile(values):
    """Hạng phần trăm trong claim, cao là tốt; hòa thì lấy trung bình."""
    v = np.asarray(values, dtype="float64")
    return ((v[:, None] > v).sum(1) + ((v[:, None] == v).sum(1) + 1) / 2) / len(v)


def mixed(order, scores, alpha):
    """Xếp lại danh sách `order` theo (1 − alpha) × hạng cũ + alpha × hạng của LLM; hòa thì giữ thứ tự cũ."""
    old, new = percentile(-np.arange(len(order))), percentile([scores[d] for d in order])
    value = (1 - alpha) * old + alpha * new
    return [order[i] for i in np.lexsort((np.arange(len(order)), -value.round(12)))]


def best_alpha(table):
    """Chỉ số alpha có T1 trung bình cao nhất; hòa thì lấy alpha nhỏ."""
    return int(np.argmax(table.mean(0).round(12)))


def nested(lists, scores, relevant, nonrelevant, fold):
    """alpha chọn trên các fold khác rồi áp cho fold đang xét.

    lists: {(lang, claim_id): danh sách top 20}; chỉ tính claim đủ cả hai ngôn ngữ và có ít nhất một nhãn S/R.
    Trả về {"claims", "alphas": {fold: alpha}, "all_alpha", "base"/"mix"/"llm": {(lang, claim_id): T1}}."""
    ids = sorted({q for _, q in lists if all((l, q) in lists and relevant.get((l, q)) for l in LANGUAGES)})
    keys = [(l, q) for q in ids for l in LANGUAGES]
    table = np.asarray([[t1(mixed(lists[k], scores[k], a), relevant[k], nonrelevant[k]) for a in ALPHAS] for k in keys])
    folds = np.asarray([fold[q] for _, q in keys])
    chosen = {int(f): best_alpha(table[folds != f]) for f in sorted(set(folds.tolist()))}
    columns = np.asarray([chosen[f] for f in folds.tolist()])
    by_key = lambda values: dict(zip(keys, map(float, values)))  # noqa: E731
    return {"claims": len(ids), "alphas": {f: ALPHAS[a] for f, a in chosen.items()}, "all_alpha": ALPHAS[best_alpha(table)],
            "curve": dict(zip(ALPHAS, table.mean(0).round(5).tolist())),
            "base": by_key(table[:, 0]), "mix": by_key(table[np.arange(len(keys)), columns]), "llm": by_key(table[:, -1])}


def delta(new, old, level=95., seed=27):
    """Δ T1 ghép cặp theo claim_id và CI, như paired_t1: AR và DE của một claim luôn được lấy mẫu cùng nhau."""
    ids = sorted({q for _, q in new if all((l, q) in new and (l, q) in old for l in LANGUAGES)})  # dữ liệu thật: hai ngôn ngữ luôn có cùng nhãn
    diff = {l: np.asarray([new[l, q] - old[l, q] for q in ids]) for l in LANGUAGES}
    draws = np.random.default_rng(seed).integers(0, len(ids), size=(10000, len(ids)))
    means = {l: d[draws].mean(1) for l, d in diff.items()}
    means["avg"] = (means["ar"] + means["de"]) / 2
    value = {l: float(d.mean()) for l, d in diff.items()}
    value["avg"] = (value["ar"] + value["de"]) / 2
    tail = (100 - level) / 2
    return {"level": level, "delta": value, "ci": {l: [float(x) for x in np.percentile(m, [tail, 100 - tail])] for l, m in means.items()}}


def show(result):
    return " · ".join(f"{name} {result['delta'][l]:+.4f} [{result['ci'][l][0]:+.4f}, {result['ci'][l][1]:+.4f}]" for l, name in (("ar", "AR"), ("de", "DE"), ("avg", "TB")))
