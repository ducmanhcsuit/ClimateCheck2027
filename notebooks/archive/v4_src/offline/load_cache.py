"""Dựng lại score store của một lần chạy v3/v4 từ thư mục cc27-cache, chỉ dùng CPU, không cần model.

Dùng cho phân tích offline (đo OOF của các thay đổi ở tầng CPU trước khi tốn phiên Kaggle).
Shard điểm không lưu claim key; key được khôi phục theo cách notebook lập kế hoạch shard:
claim theo CLAIM_ORDER, mỗi shard SHARD_CLAIMS claim, cặp của từng claim nằm liền nhau.

Cách dùng (trong Python có pandas, pyarrow, numpy):
    from load_cache import load_store
    store = load_store(cache_dir, data_dir)
"""
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

LABELS = ("Supports", "Refutes", "Not Enough Information")
SHARD_CLAIMS, N_FOLDS, SEED = 32, 5, 27
POOL_K, QWEN_POOL, NLI_POOL, FT_POOL = 280, 60, 30, 100


def clean(value):
    return "" if value is None else " ".join(unicodedata.normalize("NFKC", str(value)).split())


def load_claims(data_dir):
    claims, judgments, split = {}, defaultdict(dict), {}
    for lang in ("ar", "de"):
        for part in ("train", "test"):
            df = pd.read_parquet(Path(data_dir) / "claims" / lang / f"{part}.parquet")
            for row in df.itertuples():
                key = (lang, row.claim_id)
                claims[key] = clean(row.claim)
                split[key] = part
                if part == "train":
                    judgments[key][int(row.abstract_id)] = clean(row.annotation)
    return claims, dict(judgments), split


def load_corpus_meta(data_dir):
    """doc_id -> (độ dài 'title. abstract', độ dài title, citation_count). Thứ tự corpus = thứ tự file."""
    ids, doc_len, title_len, cites = [], [], [], []
    for path in sorted((Path(data_dir) / "publications" / "train").glob("data-*.arrow")):
        with pa.memory_map(str(path)) as source:
            reader = pa.ipc.open_stream(source)
            for batch in reader:
                cols = batch.select(["abstract_id", "title", "abstract", "citation_count"]).to_pydict()
                for aid, t, a, c in zip(cols["abstract_id"], cols["title"], cols["abstract"], cols["citation_count"]):
                    t, a = clean(t), clean(a)
                    ids.append(int(aid))
                    doc_len.append(len(f"{t}. {a}" if t else a))
                    title_len.append(len(t))
                    cites.append(np.nan if c is None else float(c))
    meta = pd.DataFrame({"doc_len": doc_len, "title_len": title_len, "cites": cites}, index=pd.Index(ids, name="doc_id"))
    return meta, {d: i for i, d in enumerate(ids)}


def shards_of(cache_dir, name):
    out = []
    for path in sorted((Path(cache_dir) / "scores" / name).glob("*.npz")):
        data = np.load(path, allow_pickle=False)
        out.append((data["score"], data["doc_id"].astype("int64")))
    return out


def assign(shards, keys, sizes, check):
    """Tìm vị trí j của mỗi shard trong kế hoạch (keys chia lô SHARD_CLAIMS). sizes[k] = số cặp của claim k.
    check(k, doc_ids) -> bool xác nhận block thuộc claim k. Trả về {key: (score_rows, doc_ids)}."""
    plan = [keys[s:s + SHARD_CLAIMS] for s in range(0, len(keys), SHARD_CLAIMS)]
    lengths = {j: sum(sizes[k] for k in group) for j, group in enumerate(plan)}
    result, used = {}, set()
    for score, docs in shards:
        found = None
        for j, group in enumerate(plan):
            if j in used or lengths[j] != len(docs):
                continue
            pos, ok = 0, True
            for k in group:
                block = docs[pos:pos + sizes[k]]
                pos += sizes[k]
                if not check(k, block):
                    ok = False
                    break
            if ok:
                found = j
                break
        if found is None:
            raise ValueError(f"Không ghép được shard ({len(docs)} cặp) vào kế hoạch")
        used.add(found)
        pos = 0
        for k in plan[found]:
            result[k] = (score[pos:pos + sizes[k]], docs[pos:pos + sizes[k]])
            pos += sizes[k]
    missing = len(plan) - len(used)
    return result, missing


def rrf(views, k):
    scores = defaultdict(float)
    for weight, ranking in views:
        for rank, d in enumerate(ranking, start=1):
            scores[d] += weight / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))


def load_store(cache_dir, data_dir, verbose=True):
    cache_dir, data_dir = Path(cache_dir), Path(data_dir)
    claims, judgments, split = load_claims(data_dir)
    claim_order = sorted(claims)
    train_keys = [k for k in claim_order if split[k] == "train"]
    test_keys = [k for k in claim_order if split[k] == "test"]
    group_ids = sorted({k[1] for k in train_keys})
    random.Random(SEED).shuffle(group_ids)
    fold = {qid: i % N_FOLDS for i, qid in enumerate(group_ids)}
    meta, id_to_row = load_corpus_meta(data_dir)

    # 1. Pool: shard bge0_orig, mỗi claim POOL_K cặp theo thứ tự pool. Ghép shard bằng phiếu từ annotation train.
    pool_shards = shards_of(cache_dir, "bge0_orig")
    sizes = {k: POOL_K for k in claim_order}
    plan = [claim_order[s:s + SHARD_CLAIMS] for s in range(0, len(claim_order), SHARD_CLAIMS)]
    pool, by_docs = {}, {}
    for score, docs in pool_shards:
        votes = defaultdict(int)
        n = len(docs) // POOL_K
        for b in range(n):
            block = set(docs[b * POOL_K:(b + 1) * POOL_K].tolist())
            for j, group in enumerate(plan):
                if b < len(group) and len(group) == n and split[group[b]] == "train" and set(judgments[group[b]]) & block:
                    votes[j] += 1
        j = max(votes, key=votes.get)
        by_docs[docs.tobytes()] = j
        for b, k in enumerate(plan[j]):
            pool[k] = docs[b * POOL_K:(b + 1) * POOL_K].tolist()
    if set(pool) != set(claim_order):
        raise ValueError("Pool không phủ đủ claim")

    scores = {}

    def load_pool_scorer(name):
        col = {}
        for score, docs in shards_of(cache_dir, name):
            j = by_docs[docs.tobytes()]
            for b, k in enumerate(plan[j]):
                for d, v in zip(docs[b * POOL_K:(b + 1) * POOL_K].tolist(), score[b * POOL_K:(b + 1) * POOL_K, 0].tolist()):
                    col[k, d] = v
        return col

    for name in ("bge0_orig", "bge0_en", "minilm_en"):
        scores[name] = load_pool_scorer(name)

    # 2. Cascade zero-shot (RRF k=20 của bge0 x2, minilm, pool), giống 07_scorers.
    def order_by(k, column):
        if column == "pool":
            return pool[k]
        return sorted(pool[k], key=lambda d: (-scores[column][k, d], d))

    v2 = [("bge0_orig", .35), ("bge0_en", .35), ("minilm_en", .20), ("pool", .10)]
    cascade = {}
    for k in claim_order:
        order = rrf([(w, order_by(k, c)) for c, w in v2], k=20)
        cascade[k] = order + [d for d in pool[k] if d not in set(order)]

    # 3. Qwen: top QWEN_POOL của cascade, đúng thứ tự cascade -> xác nhận cascade tái dựng khớp Kaggle.
    q, missing = assign(shards_of(cache_dir, "qwen4_orig"), claim_order, {k: QWEN_POOL for k in claim_order},
                        lambda k, block: block.tolist() == cascade[k][:QWEN_POOL])
    if missing:
        raise ValueError(f"Thiếu {missing} shard qwen hoặc cascade tái dựng không khớp")
    scores["qwen4_orig"] = {(k, d): v for k, (s, docs) in q.items() for d, v in zip(docs.tolist(), s[:, 0].tolist())}

    # 4. NLI zero-shot: top NLI_POOL của cascade + mọi cặp train có annotation (sắp theo chỉ số corpus).
    nli_pairs = {k: list(dict.fromkeys(cascade[k][:NLI_POOL] + sorted(judgments.get(k, {}), key=id_to_row.get)))
                 for k in claim_order}
    nli_cols = [f"{p}_{t}" for p in ("full", "win") for t in ("S", "R", "N")]

    def load_multi(name, keys, pairs_of, columns, prefix):
        found, missing = assign(shards_of(cache_dir, name), keys, {k: len(pairs_of[k]) for k in keys},
                                lambda k, block: block.tolist() == pairs_of[k])
        out = {f"{prefix}_{c}": {} for c in columns}
        for k, (s, docs) in found.items():
            for j, c in enumerate(columns):
                out[f"{prefix}_{c}"].update(zip(((k, d) for d in docs.tolist()), s[:, j].tolist()))
        return out, missing, set(found)

    found, missing, _ = load_multi("nli0", claim_order, nli_pairs, nli_cols, "nli0")
    if missing:
        raise ValueError(f"Thiếu {missing} shard nli0")
    scores.update(found)

    # 5. BGE fine-tune OOF: fold f chấm claim train của fold f + mọi claim test (top FT_POOL của cascade).
    ft_pairs = {k: cascade[k][:FT_POOL] for k in claim_order}
    test_ids = {k[1] for k in test_keys}
    for suffix in ("orig", "en"):
        merged, test_sum = {}, defaultdict(list)
        complete = True
        for f in range(N_FOLDS):
            keys = [k for k in claim_order if k[1] in test_ids or fold.get(k[1]) == f]
            name = f"bgeft_{suffix}_f{f}"
            if not (cache_dir / "scores" / name).is_dir():
                complete = False
                break
            part, missing, _ = load_multi(name, keys, ft_pairs, ["score"], "x")
            if missing:
                complete = False
                break
            for (k, d), v in part["x_score"].items():
                if k[1] in test_ids:
                    test_sum[k, d].append(v)
                else:
                    merged[k, d] = v
        if complete:
            merged.update({p: float(np.mean(v)) for p, v in test_sum.items()})
            scores[f"bgeft_{suffix}"] = merged
        elif verbose:
            print(f"bgeft_{suffix}: chưa đủ shard, bỏ qua")

    # 6. NLI fine-tune OOF (có thể chưa đủ fold).
    nliFT_ok = True
    nliFT, test_sum = {f"nliFT_{c}": {} for c in nli_cols}, defaultdict(lambda: defaultdict(list))
    for f in range(N_FOLDS):
        keys = [k for k in claim_order if k[1] in test_ids or fold.get(k[1]) == f]
        name = f"nliFT_f{f}"
        if not (cache_dir / "scores" / name).is_dir():
            nliFT_ok = False
            break
        part, missing, _ = load_multi(name, keys, nli_pairs, nli_cols, "nliFT")
        if missing:
            nliFT_ok = False
            if verbose:
                print(f"{name}: thiếu {missing} shard")
            break
        for c, values in part.items():
            for (k, d), v in values.items():
                if k[1] in test_ids:
                    test_sum[c][k, d].append(v)
                else:
                    nliFT[c][k, d] = v
    if nliFT_ok:
        for c in nliFT:
            nliFT[c].update({p: float(np.mean(v)) for p, v in test_sum[c].items()})
        scores.update(nliFT)

    if verbose:
        print("Cột điểm:", sorted(scores))
    return dict(claims=claims, judgments=judgments, split=split, claim_order=claim_order, train_keys=train_keys,
                test_keys=test_keys, fold=fold, meta=meta, id_to_row=id_to_row, pool=pool, cascade=cascade,
                scores=scores, nli_pairs=nli_pairs)


def load_translations(cache_dir):
    out = {}
    for path in Path(cache_dir).glob("translations-*.json"):
        out[path.name] = {(lang, qid): text for lang, qid, text in json.loads(path.read_text(encoding="utf-8"))}
    return out
