"""Gộp min-max có trọng số (BM25 + một nhánh dense) so với RRF và logistic regression ngoài fold, đo ở tầng truy hồi.

Phép đo thăm dò, không đăng ký trước, không đo Task 1. Ý tưởng và cách gộp theo arXiv 2612.01982: chuẩn hóa min-max từng nhánh,
abstract vắng mặt ở một nhánh nhận 0, S = alpha * BM25 + (1 - alpha) * dense. Khác bài đó: chuẩn hóa trên top 600, không phải top 100.

Chạy từ thư mục gốc repo, chỉ cần CPU, khoảng một phút:
  py -3.14 scripts/pool_recall/minmax_fusion.py [outputs/v5_local] [outputs/ClimateCheck_06.zip]
Đầu vào: output notebook 00, 01, 02 đã giải nén (`00/shared`, `01/branches`, `02/branches`) và ZIP output notebook 06.
Kết quả: scripts/pool_recall/results/minmax_fusion.json"""
import io
import json
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

LANGS, METRICS = ("ar", "de"), ("recall@100", "recall@400", "ndcg@10")
DENSE = ("jina_orig", "jina_en")
ALPHAS = [round(x / 10, 1) for x in range(11)]
DEPTH, SEED, SAMPLES = 600, 27, 4000


def load_gold(root):
    """({(ngôn ngữ, claim): abstract S/R}, claim có S/R, {claim: fold của notebook 00})"""
    table, gold = pd.read_parquet(root / "00/shared/judgments.parquet"), defaultdict(set)
    label = next(c for c in table.columns if c in ("annotation", "label"))
    for lang, claim, doc, y in zip(table["lang"].astype(str), table["claim_id"], table["abstract_id"], table[label].astype(str)):
        if y in ("Supports", "Refutes"):
            gold[lang, claim].add(int(doc))
    claims = pd.read_parquet(root / "00/shared/claims.parquet", columns=["claim_id", "fold"])
    return dict(gold), sorted({k[1] for k in gold}), dict(zip(claims["claim_id"], claims["fold"]))


def load_branch(path, claims):
    table = pd.read_parquet(path, columns=["lang", "claim_id", "abstract_id", "score", "rank"])
    table = table[table["claim_id"].isin(claims)].assign(lang=lambda t: t["lang"].astype(str)).sort_values(["lang", "claim_id", "rank"])
    return {k: (g["abstract_id"].tolist(), g["score"].tolist()) for k, g in table.groupby(["lang", "claim_id"])}


def evaluate(ranking, gold, claims):
    """claim x ngôn ngữ x chỉ số"""
    out = np.zeros((len(claims), 2, 3))
    for i, claim in enumerate(claims):
        for j, lang in enumerate(LANGS):
            relevant = gold[lang, claim]
            hits = [doc in relevant for doc in ranking[lang, claim]]
            ideal = sum(1 / np.log2(n + 2) for n in range(min(10, len(relevant))))
            out[i, j] = (sum(hits[:100]) / len(relevant), sum(hits[:400]) / len(relevant),
                         sum(h / np.log2(n + 2) for n, h in enumerate(hits[:10])) / ideal)
    return out


def by_score(score):
    return sorted(score, key=lambda doc: (-score[doc], doc))


def min_max(docs, scores):
    if not docs:
        return {}
    s = np.asarray(scores, dtype=float)
    span = s.max() - s.min()
    return dict(zip(docs, (s - s.min()) / span if span else np.ones(len(s))))


def rrf(lists, k=60):
    score = defaultdict(float)
    for docs in lists:
        for r, doc in enumerate(docs, start=1):
            score[doc] += 1 / (k + r)
    return by_score(score)


def learned(branches, gold, fold):
    """Logistic regression ngoài fold trên 5 feature mỗi nhánh, như fuse_learned() của notebook 06 (không có độ dài abstract)."""
    feats = {}
    for key in gold:
        found = [b.get(key, ([], [])) for b in branches]
        docs, columns = sorted(set().union(*(d for d, _ in found))), []
        for ranked, scores in found:
            at = {doc: i for i, doc in enumerate(ranked)}
            low, high = (scores[-1], scores[0]) if scores else (0., 0.)
            value = [scores[at[d]] if d in at else low for d in docs]
            columns += [[np.log1p(at.get(d, DEPTH) + 1) for d in docs], [d in at for d in docs], value, [v - high for v in value],
                        [1 / (41 + at[d]) if d in at else 0 for d in docs]]
        feats[key] = docs, np.array(columns + [[float(key[0] == "ar")] * len(docs)], dtype="float32").T
    out = {}
    for f in sorted({fold[k[1]] for k in gold}):
        fit = [k for k in feats if fold[k[1]] != f]
        X = np.concatenate([feats[k][1] for k in fit])
        y = np.concatenate([[d in gold[k] for d in feats[k][0]] for k in fit])
        mean, std = X.mean(0), X.std(0) + 1e-6
        model = LogisticRegression(max_iter=1000).fit((X - mean) / std, y)
        for k in feats:
            if fold[k[1]] == f:
                docs, x = feats[k]
                out[k] = [docs[i] for i in np.argsort(-model.decision_function((x - mean) / std), kind="stable")]
    return out


def summary(values):
    return {m: {lang: round(float(values[:, j, i].mean()), 4) for j, lang in enumerate(LANGS)} for i, m in enumerate(METRICS)}


def interval(diff):
    """Δ trung bình hai ngôn ngữ, CI 95%, bootstrap theo claim"""
    index = np.random.default_rng(SEED).integers(0, len(diff), (SAMPLES, len(diff)))
    low, high = np.percentile(diff[index].mean(1), [2.5, 97.5])
    return [round(float(v), 4) for v in (diff.mean(), low, high)]


def run(root, name):
    gold, claims, fold = load_gold(root)
    bm25, dense = (load_branch(root / p, claims) for p in ("01/branches/bm25.parquet", f"02/branches/{name}.parquet"))
    weighted = {}
    norm = {k: (min_max(*bm25.get(k, ([], []))), min_max(*dense[k])) for k in gold}
    for a in ALPHAS:
        ranking = {k: by_score({d: a * s.get(d, 0) + (1 - a) * t.get(d, 0) for d in s.keys() | t.keys()}) for k, (s, t) in norm.items()}
        weighted[a] = evaluate(ranking, gold, claims)
    base = {"rrf60": evaluate({k: rrf([bm25.get(k, ([], []))[0], dense[k][0]]) for k in gold}, gold, claims),
            "logreg": evaluate(learned([bm25, dense], gold, fold), gold, claims)}
    folds, tuned = np.array([fold[c] for c in claims]), {}
    for i, metric in enumerate(METRICS):  # A4: chọn alpha trên 4 fold, đo trên fold còn lại
        separate, shared, chosen = np.zeros((len(claims), 2)), np.zeros((len(claims), 2)), []
        for f in sorted(set(folds)):
            fit, held = folds != f, folds == f
            own = [max(ALPHAS, key=lambda a: weighted[a][fit][:, j, i].mean()) for j in (0, 1)]
            one = max(ALPHAS, key=lambda a: weighted[a][fit][:, :, i].mean())
            for j in (0, 1):
                separate[held, j] = weighted[own[j]][held][:, j, i]
            shared[held] = weighted[one][held][:, :, i]
            chosen.append({"ar": own[0], "de": own[1], "chung": one})
        tuned[metric] = {
            "alpha_tung_fold": chosen, "rieng": dict(zip(LANGS, separate.mean(0).round(4).tolist())),
            "chung": dict(zip(LANGS, shared.mean(0).round(4).tolist())),
            "delta_TB_ci95": {"rieng - chung": interval((separate - shared).mean(1)),
                              **{f"rieng - {n}": interval((separate - v[:, :, i]).mean(1)) for n, v in base.items()}}}
    return {"co_dinh": {f"bm25={a}": summary(v) for a, v in weighted.items()}, **{n: summary(v) for n, v in base.items()}, "A4": tuned}


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/v5_local")
    archive = Path(sys.argv[2] if len(sys.argv) > 2 else "outputs/ClimateCheck_06.zip")
    with ProcessPoolExecutor(len(DENSE)) as workers:
        jobs = {name: workers.submit(run, root, name) for name in DENSE}
        gold, claims, _ = load_gold(root)
        with zipfile.ZipFile(archive) as z:
            fused = pd.read_parquet(io.BytesIO(z.read("fusion/fused-E4.parquet")))
        ranking = {(str(l), c): list(d) for l, c, d in zip(fused["lang"], fused["claim_id"], fused["abstract_ids"])}
        out = {"n_claims": len(claims), "n_pairs": sum(map(len, gold.values())), "E4_logreg_16_nhanh": summary(evaluate(ranking, gold, claims)),
               **{f"bm25+{name}": job.result() for name, job in jobs.items()}}
    text = json.dumps(out, ensure_ascii=False, indent=1)
    target = Path(__file__).parent / "results/minmax_fusion.json"
    target.write_text(text + "\n", encoding="utf8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
