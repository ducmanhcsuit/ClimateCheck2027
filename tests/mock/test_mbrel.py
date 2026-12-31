"""Kiểm tra bảng và quy tắc của mbrel (V41) trên bảng feature thật, thay bước học ranker bằng xếp hạng theo cột điểm (dưới một phút).
    py -3.14 tests/mock/test_mbrel.py <thư mục input có notebook 25 ba seed và notebook 29> <thư mục làm việc> <dlrel|dlrel3> <kem|tot> [dlhard|lw27|dl50]"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")
from climatecheck.labeling.rel_blend import read_pairs  # noqa: E402
from climatecheck.rerank.run import apply_overrides  # noqa: E402
from climatecheck.rerank import run_dl50, run_dlhard, run_lw27, run_mbrel  # noqa: E402

new = next((n for n in ("dlhard", "lw27", "dl50") if n in sys.argv[5:]), "mbrel")
STAGES, last = {"dlhard": run_dlhard, "lw27": run_lw27, "dl50": run_dl50, "mbrel": run_mbrel}[new].STAGES, f"{new}_config"
folder, base, better = ROOT / "src/climatecheck/rerank/stages", sys.argv[3], sys.argv[4] == "tot"
space = {"__name__": "climatecheck_rerank", "RUN_START": time.time(), "STAGE_SECONDS": {}, "DATA_DIR": ROOT / "src/climatecheck/rerank/data"}
ran = []


def fake(name, spec):
    ran.append(name)
    f, col = space["FEATURES"], name.removeprefix("ltr_").removeprefix("logreg_").removesuffix("_free")
    score = f["pool_rrf"].fillna(0).to_numpy() + (f[col].fillna(-50).to_numpy() * 10 if col in f else 0)
    if better and col == new:
        score = score + space["LABEL_OF"]["A"] * 1e4
    order = {k: [] for k in [*space["train_keys"], *space["test_keys"]]}
    for i in np.lexsort((np.arange(len(score)), -score)):
        order[space["row_keys"][i][0]].append(space["row_keys"][i][1])
    return {k: order[k] for k in space["train_keys"]}, {k: order[k] for k in space["test_keys"]}, {"features": space["FULL_FEATURES"]}


for stage in STAGES:
    if stage == "source_experiments":
        space["run_learned"] = space["run_ens"] = fake
    exec(compile((folder / f"{stage}.py").read_text(encoding="utf-8"), stage, "exec"), space)
    if stage == last:
        apply_overrides(space, {"INPUT_ROOT": str(Path(sys.argv[1]).resolve()), "WORK_DIR": str(Path(sys.argv[2]).resolve()), "SOURCE_SEEDS": 1, "SOURCE_TOLERANCE": 1.,
                                "MBREL_BASE": base, "MBREL_BASE_REFERENCE": {"ar": .4, "de": .4}})
assert ran == [p + n for n in ("mlft_full", "rel27_free", f"{base}_free", f"{new}_free") for p in ("ltr_", "logreg_", "")], ran
cols, plain = (set(space["EXPERIMENTS"][f"ltr_{n}_free"]["features"]) for n in (new, base))
added = {"lw27", "lw27_first", "lw27_first__z", "lw27_first__gap"} if new == "lw27" else {new, f"{new}__z", f"{new}__rk", f"{new}__gap"}
assert cols - plain == added and plain < cols
r, R = space["VALIDATION"][f"{new}_rule"]["against_base"], space["RESULTS"]
by = {l: np.mean([R[new]["per_claim_A"][k]["mean"] - R[base]["per_claim_A"][k]["mean"] for k in R[base]["per_claim_A"] if k[0] == l]) for l in ("ar", "de")}
assert all(abs(by[l] - r["delta"][l]) < 1e-9 for l in by)
assert r["passed"] == (np.mean(list(by.values())) >= .003 and min(by.values()) >= -.003) == better
out = space["OUTPUT_DIR"] / "rel27_ranking.json"
assert out.exists() == better
if better:
    meta, ranking = read_pairs(out)
    within = {k: {int(space["doc_ids"][i]) for i in v} for k, v in (space["NEW_LISTS"] if new == "dl50" else space["REL27_LISTS"]).items()}
    assert meta["name"] == new and all(len(set(v)) == 20 and set(v) <= within[k] for k, v in ranking.items()) and set(ranking) == set(within)
if new == "dl50":
    full = space["VALIDATION"]["dl50_rule"]
    assert full["submit"] == better and (not better or full["against_top20_only"]["delta"]["avg"] > 0 and full["promoted_labels"].get("Supports", 0) > 0)
print("ĐẠT mọi kiểm tra", new, *sys.argv[3:])
