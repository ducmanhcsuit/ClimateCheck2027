"""Gộp các nhánh thành pool ứng viên. Dùng chung cho notebook 06 và 07.

Pool = pool gốc của V4 (280 ứng viên, RRF trên 4 nhánh V4) + phần mở rộng do logistic regression ngoài fold chọn từ các nhánh
của thí nghiệm. Giữ nguyên pool gốc để notebook 08 dùng lại được điểm đã cache của V4, và để mọi thí nghiệm khác nhau đúng ở
phần mở rộng."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..common.settings import CONTRACT, find_inputs

BASE = ("bm25", "bm25_rare", "e5_en", "e5_orig")  # 4 nhánh truy hồi của V3/V4
V44 = (*BASE, "jina_en", "jina_orig")             # đúng thứ tự nhánh của V4.4
POOL_K, RRF_K = 280, 40
SOURCES = {"base": 0, "fusion": 1, "agent": 2}


def base_pool(shared, branches, size=POOL_K):
    """{claim: 280 ứng viên} đúng công thức fuse() của V4: RRF có trọng số, mỗi nhánh giữ chắc một quota (35) ứng viên đầu."""
    out, quota = {}, round(size / 2 / len(BASE))
    for k in shared.keys:
        e5_orig, full = branches["e5_orig"][k][0], branches["bm25"][k][0]
        rare, e5_en = branches["bm25_rare"][k][0], branches["e5_en"][k][0]
        views = [(.33, e5_orig)] + ([(.30, full), (.10, rare)] if rare else [(.40, full)]) + [(.27, e5_en)]
        score = {}
        for w, ranking in views:
            for r, i in enumerate(ranking, start=1):
                score[i] = score.get(i, 0.) + w / (RRF_K + r)
        order = sorted(score, key=lambda i: (-score[i], shared.doc_ids[i]))
        chosen = {i for _, ranking in views for i in ranking[:quota]}
        for i in order:
            if len(chosen) >= size:
                break
            chosen.add(i)
        out[k] = [i for i in order if i in chosen]
    return out


def features(shared, key, ranked, depth, doc_length):
    """Ứng viên = hợp các nhánh. Mỗi nhánh cho: log hạng, có mặt, điểm, khoảng cách tới điểm đầu, nghịch đảo hạng (như V4.4)."""
    candidates = np.asarray(sorted(set().union(*(rows for rows, _ in ranked))), dtype="int64")
    columns = []
    for rows, scores in ranked:
        position = np.full(len(candidates), -1)
        position[np.searchsorted(candidates, rows)] = np.arange(len(rows))
        s, hit = np.asarray(scores if len(scores) else [0.], dtype="float64"), position >= 0
        value = np.where(hit, s[np.clip(position, 0, len(s) - 1)], s[-1])
        columns += [np.log1p(np.where(hit, position, depth) + 1), hit, value, value - s[0], np.where(hit, 1 / (RRF_K + 1 + position), 0)]
    columns += [np.full(len(candidates), float(not all(rows for rows, _ in ranked))), np.log1p(doc_length[candidates]),
                np.full(len(candidates), float(key[0] == "ar"))]
    return candidates, np.stack(columns, 1).astype("float32")


def fuse_learned(cfg, shared, branches, names):
    """{claim: mọi ứng viên xếp theo logistic regression}. Claim train do model không học fold của nó chấm; claim test lấy tổng
    điểm của mọi model fold. Không dùng nhãn test."""
    from sklearn.linear_model import LogisticRegression
    doc_length = np.asarray([len(d) for d in shared.documents], dtype="float64")
    feats = {k: features(shared, k, [branches[b][k] for b in names], cfg.DEPTH, doc_length) for k in shared.keys}
    total = {k: np.zeros(len(feats[k][0])) for k in shared.keys}
    for f in sorted(set(shared.fold.values())):
        fit = [k for k in shared.train if shared.fold[k[1]] != f and shared.gold(k)]
        X = np.concatenate([feats[k][1] for k in fit])
        y = np.concatenate([np.isin(feats[k][0], list(shared.gold(k))) for k in fit])
        mean, std = X.mean(0), X.std(0) + 1e-6
        X -= mean
        X /= std
        model = LogisticRegression(max_iter=1000).fit(X, y)
        for k in shared.keys:
            if shared.split[k] == "test" or shared.fold[k[1]] == f:
                total[k] += model.decision_function((feats[k][1] - mean) / std)
    return {k: feats[k][0][np.argsort(-total[k], kind="stable")].tolist() for k in shared.keys}


def label_free_order(shared, branches, names, key, rows):
    """Sắp phần mở rộng theo hạng tốt nhất trong các nhánh mới của thí nghiệm. Vị trí trong pool là feature của notebook 08, nên
    không được mang thông tin của logistic regression đã học từ nhãn."""
    added = [b for b in names if b not in BASE] or list(names)
    best = {}
    for b in added:
        for r, i in enumerate(branches[b][key][0]):
            best[i] = min(best.get(i, r), r)
    return sorted(rows, key=lambda i: (best.get(i, 10**6), shared.doc_ids[i]))


def extend(shared, branches, names, base, fused, add):
    """{claim: add(claim) ứng viên fusion tốt nhất ngoài pool gốc}, theo thứ tự không dùng nhãn."""
    out = {}
    for k in shared.keys:
        known = set(base[k])
        out[k] = label_free_order(shared, branches, names, k, [i for i in fused[k] if i not in known][:add(k)])
    return out


def write_pool(cfg, shared, name, parts, **info):
    """pools/<name>.parquet: lang, claim_id, abstract_id, position, source. parts: [(nguồn, {claim: dòng corpus})] theo thứ tự."""
    rows = {"lang": [], "claim_id": [], "abstract_id": [], "position": [], "source": []}
    for k in shared.keys:
        seen = {}
        for source, found in parts:
            for i in found.get(k, ()):
                seen.setdefault(int(i), SOURCES[source])
        rows["lang"] += [k[0]] * len(seen)
        rows["claim_id"] += [k[1]] * len(seen)
        rows["abstract_id"] += [int(shared.doc_ids[i]) for i in seen]
        rows["position"] += range(1, len(seen) + 1)
        rows["source"] += seen.values()
    meta = {"contract": CONTRACT, "shared_key": shared.key, "pool": name, "run_id": cfg.RUN_ID, **info}
    table = pa.table(rows).replace_schema_metadata({"cc27_pool": json.dumps(meta, ensure_ascii=False, default=str)})
    path = cfg.WORK_DIR / "pools" / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return path


def read_pool(cfg, shared, name):
    """({nguồn: {claim: dòng corpus theo thứ tự trong pool}}, metadata) của pools/<name>.parquet trong Input hoặc WORK_DIR."""
    found = find_inputs(cfg, f"pools/{name}.parquet")
    if len(found) != 1:
        raise FileNotFoundError(f"Cần đúng một tệp pools/{name}.parquet (output notebook 06 hoặc 07); tìm thấy: {[str(p) for p in found]}")
    meta = json.loads(pq.read_schema(found[0]).metadata[b"cc27_pool"])
    if meta["shared_key"] != shared.key:
        raise ValueError(f"{found[0]} được tạo trên dữ liệu dùng chung khác")
    table, names = pq.read_table(found[0]), {v: k for k, v in SOURCES.items()}
    parts = {name: {k: [] for k in shared.keys} for name in SOURCES}
    for lang, qid, aid, source in zip(*(table[c].to_pylist() for c in ("lang", "claim_id", "abstract_id", "source"))):
        parts[names[source]][lang, qid].append(shared.row_of[aid])
    return parts, meta
