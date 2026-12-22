"""Hợp đồng output của một retriever: branches/<retriever>.parquet

Cột: claim_id, lang, abstract_id, score, rank, retriever. Hạng bắt đầu từ 1, điểm không tăng theo hạng.
Metadata của tệp có shared_key, nên notebook gộp từ chối nhánh được tính trên dữ liệu hoặc bản dịch khác."""
import json
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .metrics import recall_table
from .settings import CONTRACT, find_inputs, write_json

COLUMNS = ["claim_id", "lang", "abstract_id", "score", "rank", "retriever"]
FAMILIES = ("sparse", "dense", "graph", "colbert", "generative", "agent")


def write_branch(cfg, shared, retriever, family, results, allow_empty=False, uses_train_labels=False, oof=False, **info):
    """results: {claim: (dòng corpus theo hạng, điểm)}. Kiểm tra hợp đồng, ghi Parquet, in recall trên train."""
    if family not in FAMILIES:
        raise ValueError(f"family không hợp lệ: {family}")
    if uses_train_labels and not oof:
        raise ValueError(f"{retriever}: nhánh học từ nhãn train phải xuất dự đoán OOF đúng fold.")
    if set(results) != set(shared.keys):
        raise ValueError(f"{retriever}: thiếu hoặc thừa claim ({len(results)}/{len(shared.keys)})")
    table, empty = defaultdict(list), 0
    for key in shared.keys:
        rows, scores = results[key]
        rows, scores = np.asarray(rows, dtype="int64")[:cfg.DEPTH], np.asarray(scores, dtype="float64")[:cfg.DEPTH]
        empty += not len(rows)
        if len(rows) != len(scores) or len(set(rows.tolist())) != len(rows) or not np.isfinite(scores).all():
            raise ValueError(f"{retriever} {key}: abstract lặp, lệch độ dài hoặc điểm không hữu hạn")
        if len(rows) and (rows.min() < 0 or rows.max() >= len(shared.doc_ids) or (np.diff(scores) > 1e-9).any()):
            raise ValueError(f"{retriever} {key}: dòng ngoài corpus hoặc điểm tăng theo hạng")
        table["claim_id"] += [key[1]] * len(rows)
        table["lang"] += [key[0]] * len(rows)
        table["abstract_id"].append(shared.doc_ids[rows])
        table["score"].append(scores)
        table["rank"].append(np.arange(1, len(rows) + 1, dtype="int32"))
    if empty and not allow_empty:
        raise ValueError(f"{retriever}: {empty} claim không có ứng viên nào")
    n = len(table["claim_id"])
    meta = {"contract": CONTRACT, "shared_key": shared.key, "retriever": retriever, "family": family, "depth": cfg.DEPTH,
            "uses_train_labels": uses_train_labels, "oof": oof, "empty_claims": empty, "run_id": cfg.RUN_ID, **info}
    data = pa.table({"claim_id": table["claim_id"], "lang": pa.array(table["lang"]).dictionary_encode(),
                     "abstract_id": np.concatenate(table["abstract_id"]), "score": np.concatenate(table["score"]),
                     "rank": np.concatenate(table["rank"]), "retriever": pa.array([retriever] * n).dictionary_encode()})
    path = cfg.WORK_DIR / "branches" / f"{retriever}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    pq.write_table(data.replace_schema_metadata({"cc27": json.dumps(meta, ensure_ascii=False, default=str)}), temp, compression="zstd")
    temp.replace(path)
    recall = recall_table(shared, {k: list(map(int, v[0])) for k, v in results.items()})
    write_json(path.with_suffix(".json"), meta | {"rows": n, "recall_train": recall})
    print(f"{retriever:<14} {n:>9,} dòng · " + " · ".join(
        f"{lang} " + " ".join(f"@{c.split('@')[1]}={v:.3f}" for c, v in r.items()) for lang, r in recall.items())
          + (f" · {empty} claim trống" if empty else ""), flush=True)
    return path


def branch_meta(path):
    raw = (pq.read_schema(path).metadata or {}).get(b"cc27")
    return json.loads(raw) if raw else None


def read_branches(cfg, shared):
    """Đọc mọi branches/*.parquet trong Input. Trả về ({retriever: {claim: (dòng corpus, điểm)}}, {retriever: metadata})."""
    paths = {}
    for path in find_inputs(cfg, "branches/*.parquet"):
        meta = branch_meta(path)
        if meta is None:
            continue
        name = meta["retriever"]
        if meta["contract"] != CONTRACT or meta["shared_key"] != shared.key:
            raise ValueError(f"{path} được tính trên dữ liệu dùng chung khác ({meta['shared_key'][:12]}, cần {shared.key[:12]}): "
                             "chạy lại nhánh đó với đúng output của notebook 00.")
        if meta["uses_train_labels"] and not meta["oof"]:
            raise ValueError(f"{path} học từ nhãn train nhưng không phải OOF")
        if name in paths:
            raise ValueError(f"Hai tệp cho cùng retriever {name}: {paths[name][0]} và {path}. Gỡ bớt một Input.")
        paths[name] = (path, meta)
    branches = {}
    for name, (path, _) in paths.items():
        frame = pq.read_table(path, columns=["claim_id", "lang", "abstract_id", "score"]).to_pandas()
        rows = np.fromiter((shared.row_of[d] for d in frame["abstract_id"].tolist()), dtype="int64", count=len(frame))
        scores, found = frame["score"].to_numpy(), {k: ([], []) for k in shared.keys}
        # Các dòng của một claim luôn liền nhau và theo thứ tự hạng (write_branch ghi như vậy).
        codes = (frame["lang"].astype(str) + "\t" + frame["claim_id"].astype(str)).to_numpy()
        cuts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1], True]) if len(codes) else np.array([0])
        for a, b in zip(cuts[:-1], cuts[1:]):
            found[tuple(codes[a].split("\t", 1))] = (rows[a:b].tolist(), scores[a:b].tolist())
        branches[name] = found
    return branches, {name: meta for name, (_, meta) in paths.items()}
