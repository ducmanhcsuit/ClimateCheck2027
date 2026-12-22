"""Notebook 06 · Candidate Fusion (chỉ cần CPU): đọc Parquet của các nhánh, chẩn đoán từng nhánh và dựng pool cho E0-E4.

pools/<thí nghiệm>.parquet   pool để notebook 07 và 08 đọc
fusion/fused-<thí nghiệm>.parquet  thứ hạng fusion đầy đủ hơn, cho agent ở notebook 07
fusion/report.json, fusion/branches.csv, fusion/experiments.csv  số liệu để so sánh"""
import csv

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..common.contract import read_branches
from ..common.metrics import claim_recall, mean_by_lang, paired_delta, show_delta
from ..common.settings import check_budget, load_settings, run_main, write_json
from ..common.shared import load_shared
from .pooling import BASE, POOL_K, V44, base_pool, extend, fuse_learned, write_pool

DEFAULTS = dict(
    # Thí nghiệm = các họ nhánh được gộp. "V44" luôn được dựng: đúng 6 nhánh của V4.4, làm mốc so sánh.
    EXPERIMENTS={
        "E0": ["sparse", "dense"],
        "E1": ["sparse", "dense", "graph"],
        "E2": ["sparse", "dense", "colbert"],
        "E3": ["sparse", "dense", "generative"],
        "E4": ["sparse", "dense", "graph", "colbert", "generative"],
    },
    POOL_K=POOL_K,      # pool gốc; phải bằng POOL_K của notebook 08
    EXTEND=120,         # số ứng viên thêm vào pool gốc, bằng V4.4 nên so sánh được ở cùng kích thước
    EXCLUDE=[],         # bỏ retriever theo tên, ví dụ ["hyde"]
    FUSED_DEPTH=800,    # độ sâu thứ hạng fusion lưu cho agent
)


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def branch_report(shared, branches, metas, base):
    """Recall từng nhánh, và số cặp gold mà chỉ nhánh đó tìm được (so với mọi nhánh khác ở cùng độ sâu)."""
    gold = {(k, i) for k in shared.train for i in shared.gold(k)}
    hits = {b: {(k, i) for k in shared.train for i in found[k][0] if (k, i) in gold} for b, found in branches.items()}
    in_base = {(k, i) for k in shared.train for i in base[k]} & gold
    rows = []
    for b in branches:
        others = set().union(*(hits[o] for o in branches if o != b))
        row = {"family": metas[b]["family"], "retriever": b}
        for cut in (100, 600):
            row |= {f"{lang}@{cut}": round(v, 4) for lang, v in
                    mean_by_lang(claim_recall(shared, {k: v[0] for k, v in branches[b].items()}, cut)).items()}
        rows.append(row | {"gold_pairs": len(hits[b]), "gold_outside_base": len(hits[b] - in_base), "gold_only_here": len(hits[b] - others)})
    return sorted(rows, key=lambda r: (r["family"], -r["gold_outside_base"]))


def main():
    cfg = load_settings(**DEFAULTS)
    shared = load_shared(cfg)
    branches, metas = read_branches(cfg, shared)
    for name in cfg.EXCLUDE:
        branches.pop(name, None)
    missing = [b for b in V44 if b not in branches]
    if missing:
        raise FileNotFoundError(f"Thiếu nhánh bắt buộc {missing}: cần output notebook 01 (bm25, bm25_rare) và 02 (e5, jina).")
    base = base_pool(shared, branches, cfg.POOL_K)
    rows = branch_report(shared, branches, metas, base)
    save_csv(cfg.WORK_DIR / "fusion" / "branches.csv", rows)
    print(f"\n{'họ':<11}{'retriever':<15}{'ar@100':>8}{'de@100':>8}{'ar@600':>8}{'de@600':>8}{'gold ngoài pool gốc':>21}{'chỉ nhánh này có':>18}")
    for r in rows:
        print(f"{r['family']:<11}{r['retriever']:<15}{r['ar@100']:>8.3f}{r['de@100']:>8.3f}{r['ar@600']:>8.3f}{r['de@600']:>8.3f}"
              f"{r['gold_outside_base']:>21,}{r['gold_only_here']:>18,}")

    present = {m["family"] for b, m in metas.items() if b in branches}
    plan, skipped = {"V44": list(V44)}, {}
    for name, families in cfg.EXPERIMENTS.items():
        absent = sorted(set(families) - present)
        if absent:
            skipped[name] = absent
            print(f"Bỏ {name}: chưa có nhánh {absent}", flush=True)
            continue
        plan[name] = list(BASE) + sorted(b for b in branches if b not in BASE and metas[b]["family"] in families)
    recalls = {"base": claim_recall(shared, base)}
    pools, report = {}, {}
    for name, used in plan.items():
        check_budget(cfg, f"dựng pool {name}")
        fused = fuse_learned(cfg, shared, branches, used)
        extra = extend(shared, branches, used, base, fused, lambda k: cfg.EXTEND)
        pools[name] = {k: base[k] + extra[k] for k in shared.keys}
        recalls[name] = claim_recall(shared, pools[name])
        free = {f"free@{n}": mean_by_lang(claim_recall(shared, fused, n)) for n in (cfg.POOL_K, cfg.POOL_K + cfg.EXTEND)}
        write_pool(cfg, shared, name, [("base", base), ("fusion", extra)], branches=used, extend=cfg.EXTEND)
        pq.write_table(pa.table({
            "lang": [k[0] for k in shared.keys], "claim_id": [k[1] for k in shared.keys],
            "abstract_ids": [shared.doc_ids[fused[k][:cfg.FUSED_DEPTH]].tolist() for k in shared.keys]}),
            cfg.WORK_DIR / "fusion" / f"fused-{name}.parquet", compression="zstd")
        report[name] = {"branches": used, "mean_size": float(np.mean([len(p) for p in pools[name].values()])),
                        "recall": mean_by_lang(recalls[name]), "recall_without_base_pool": free,
                        "vs_V44": paired_delta(recalls[name], recalls["V44"], cfg.SEED) if name != "V44" else None}
        r = report[name]
        print(f"{name:<5} {len(used):>2} nhánh · pool {r['mean_size']:.0f} · recall ar {r['recall']['ar']:.4f} de {r['recall']['de']:.4f}"
              + (f" · Δ so với V44: {show_delta(r['vs_V44'])}" if r["vs_V44"] else " (mốc)"), flush=True)
    save_csv(cfg.WORK_DIR / "fusion" / "experiments.csv", [
        {"experiment": n, "n_branches": len(r["branches"]), "pool_size": round(r["mean_size"], 1), "recall_ar": round(r["recall"]["ar"], 4),
         "recall_de": round(r["recall"]["de"], 4), "delta_avg_vs_V44": round(r["vs_V44"]["avg"]["delta"], 4) if r["vs_V44"] else 0,
         "ci90_low": round(r["vs_V44"]["avg"]["ci90"][0], 4) if r["vs_V44"] else 0,
         "ci90_high": round(r["vs_V44"]["avg"]["ci90"][1], 4) if r["vs_V44"] else 0} for n, r in report.items()])
    write_json(cfg.WORK_DIR / "fusion" / "report.json", {
        "shared_key": shared.key, "run_id": cfg.RUN_ID, "branch_runs": {b: m["run_id"] for b, m in metas.items()}, "branches": rows,
        "base_recall": mean_by_lang(recalls["base"]), "experiments": report, "skipped": skipped, "settings": {"POOL_K": cfg.POOL_K, "EXTEND": cfg.EXTEND, "EXCLUDE": cfg.EXCLUDE}})
    print("\nRecall của pool là chẩn đoán trên train (fusion học ngoài fold). Chọn cấu hình nộp theo T1 OOF ở notebook 08.")


if __name__ == "__main__":
    run_main(main)
