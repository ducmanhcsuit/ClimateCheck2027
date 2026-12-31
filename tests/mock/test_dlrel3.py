"""Kiểm tra bảng và quy tắc của dlrel3 (V40) trên bảng feature thật, thay bước học ranker bằng xếp hạng theo cột điểm (dưới một phút).
    py -3.14 tests/mock/test_dlrel3.py <thư mục input có ba lượt notebook 25> <thư mục làm việc> <kem|tot>"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")
from climatecheck.labeling.rel_blend import read_pairs  # noqa: E402
from climatecheck.rerank.run import apply_overrides  # noqa: E402
from climatecheck.rerank.run_dlrel3 import STAGES  # noqa: E402

folder, better = ROOT / "src/climatecheck/rerank/stages", sys.argv[3] == "tot"
space = {"__name__": "climatecheck_rerank", "RUN_START": __import__("time").time(), "STAGE_SECONDS": {}, "DATA_DIR": ROOT / "src/climatecheck/rerank/data"}
run = lambda s: exec(compile((folder / f"{s}.py").read_text(encoding="utf-8"), s, "exec"), space)  # noqa: E731


def fake(name, spec):
    """Xếp theo cột điểm của cấu hình, rồi theo hạng gộp; bản 'tot' cho dlrel3 biết nhãn, để thử nhánh ĐẠT."""
    f, col = space["FEATURES"], name.split("_", 1)[1].removesuffix("_free") if name.startswith(("ltr_", "logreg_")) else name.removesuffix("_free")
    score = f["pool_rrf"].fillna(0).to_numpy() + (f[col].fillna(-50).to_numpy() * 10 if col in f else 0)
    if better and col == "dlrel3":
        score = score + space["LABEL_OF"]["A"] * 1e4
    order = {k: [] for k in [*space["train_keys"], *space["test_keys"]]}
    for i in np.lexsort((np.arange(len(score)), -score)):
        k, row = space["row_keys"][i]
        order[k].append(row)
    return {k: order[k] for k in space["train_keys"]}, {k: order[k] for k in space["test_keys"]}, {"features": space["FULL_FEATURES"]}


for stage in STAGES:
    if stage == "source_experiments":
        space["run_learned"] = space["run_ens"] = fake
    run(stage)
    if stage == "dlrel3_config":
        apply_overrides(space, {"INPUT_ROOT": str(Path(sys.argv[1]).resolve()), "WORK_DIR": str(Path(sys.argv[2]).resolve()), "SOURCE_SEEDS": 1, "SOURCE_TOLERANCE": 1.})
R, V = space["RESULTS"], space["VALIDATION"]["dlrel3_rule"]
files = {json.loads(p.with_name("manifest_dlrel.json").read_text(encoding="utf-8"))["seed"]: p for p in Path(sys.argv[1]).rglob("labeling/dlrel.jsonl")}
raw = {s: {tuple(r["pair"]): r["score"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())} for s, p in files.items()}
assert set(raw) == {27, 127, 227}
for k, v in space["REL27_LISTS"].items():
    ids = [int(space["doc_ids"][i]) for i in R["dlrel3"]["train_rank" if k in R["dlrel3"]["train_rank"] else "test_rank"][k][:len(v)]]
    assert sorted(ids) == sorted(int(space["doc_ids"][i]) for i in v)  # chỉ đổi thứ tự trong danh sách
    if not better:
        mean = [np.mean([raw[s][(*k, d)] for s in raw]) for d in ids]
        assert all(a >= b - 1e-2 for a, b in zip(mean, mean[1:])), k
r = V["against_dlrel"]
per = {n: {k: m["mean"] for k, m in R[n]["per_claim_A"].items()} for n in ("dlrel", "dlrel3")}
by = {l: np.mean([per["dlrel3"][k] - per["dlrel"][k] for k in per["dlrel"] if k[0] == l]) for l in ("ar", "de")}
assert all(abs(by[l] - r["delta"][l]) < 1e-9 for l in by) and abs(np.mean(list(by.values())) - r["delta"]["avg"]) < 1e-9
assert r["passed"] == (r["delta"]["avg"] > 0 and min(by.values()) >= -.003) and r["claim"] == (r["ci"]["avg"][0] > 0 and min(by.values()) >= -.003)
out = space["OUTPUT_DIR"] / "rel27_ranking.json"
assert out.exists() == r["passed"] and (not better or r["passed"])
if out.exists():
    meta, ranking = read_pairs(out)
    assert meta["name"] == "dlrel3" and len(ranking) == len(space["REL27_LISTS"]) and all(len(v) == 20 for v in ranking.values())
print("ĐẠT mọi kiểm tra dlrel3", sys.argv[3])
