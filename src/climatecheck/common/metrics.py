"""Thước đo truy hồi trên claim train. Liên quan = Supports hoặc Refutes, trung bình theo claim."""
import numpy as np

from .shared import LANGUAGES


def claim_recall(shared, ranks, cut=None):
    """{claim train có gold: recall của top `cut`}. ranks: {claim: danh sách dòng corpus}."""
    out = {}
    for k in shared.train:
        gold = shared.gold(k)
        if gold:
            out[k] = len(gold.intersection(ranks.get(k, [])[:cut])) / len(gold)
    return out


def mean_by_lang(values):
    out = {}
    for lang in LANGUAGES:
        found = [v for k, v in values.items() if k[0] == lang]
        out[lang] = float(np.mean(found)) if found else float("nan")
    return out


def recall_table(shared, ranks, cuts=(50, 100, 280, 600)):
    return {lang: {f"recall@{c}": round(mean_by_lang(claim_recall(shared, ranks, c))[lang], 4) for c in cuts} for lang in LANGUAGES}


def paired_delta(a, b, seed=27, samples=5000):
    """Chênh lệch trung bình a - b ghép cặp theo claim_id, CI 90% bootstrap: ar, de và avg (trung bình hai ngôn ngữ)."""
    ids = sorted({k[1] for k in a if all((lang, k[1]) in a and (lang, k[1]) in b for lang in LANGUAGES)})
    diff = np.asarray([[a[lang, q] - b[lang, q] for lang in LANGUAGES] for q in ids])
    if not len(diff):
        return {}
    diff = np.column_stack([diff, diff.mean(1)])
    rng = np.random.default_rng(seed)
    boot = np.stack([diff[rng.integers(0, len(diff), len(diff))].mean(0) for _ in range(samples)])
    lo, hi = np.percentile(boot, [5, 95], axis=0)
    return {name: {"delta": float(diff[:, j].mean()), "ci90": [float(lo[j]), float(hi[j])], "n": len(ids)}
            for j, name in enumerate((*LANGUAGES, "avg"))}


def show_delta(delta):
    return " · ".join(f"{name} {d['delta']:+.4f} [{d['ci90'][0]:+.4f}, {d['ci90'][1]:+.4f}]" for name, d in delta.items())
