"""V49 `bi_refold`: học lại ranker của dlrel3 và bi trên cách chia fold mới, chỉ CPU. Đăng ký trước: PROGRESS.md, 2027-01-01.
    python scripts/rerank_trial/bi_refold.py run <seed chia fold> [số seed LightGBM]    ghi outputs/bi_refold/s<seed>.json
    python scripts/rerank_trial/bi_refold.py rule                                      gộp ba cách chia, áp quy tắc"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
HOME, PARTITIONS, MIN_GAIN = ROOT / "outputs/bi_refold", (1, 2, 3), .003


def run(part, seeds):
    from climatecheck.rerank.run import apply_overrides
    from climatecheck.rerank.run_bi import STAGES
    folder = ROOT / "src/climatecheck/rerank"
    s = {"__name__": "climatecheck_rerank", "RUN_START": time.time(), "STAGE_SECONDS": {}, "DATA_DIR": folder / "data"}
    config = json.loads((ROOT / "outputs/bi/config.json").read_text(encoding="utf-8")) | {"WORK_DIR": str(HOME / f"work{part}"), "SOURCE_SEEDS": seeds}
    for stage in STAGES[:STAGES.index("bi_table") + 1]:
        exec(compile((folder / f"stages/{stage}.py").read_text(encoding="utf-8"), stage, "exec"), s)
        if stage == "bi_config":
            apply_overrides(s, config)
    if part:  # 0: giữ cách chia cũ, để kiểm mã
        ids = sorted(s["FOLD"])
        order = np.random.default_rng(part).permutation(len(ids))
        s["FOLD"].update({ids[j]: pos % s["N_FOLDS"] for pos, j in enumerate(order)})
        s["FOLDS_ARR"] = np.asarray([-1 if t else s["FOLD"][k[1]] for t, (k, _) in zip(s["IS_TEST"], s["row_keys"])], dtype="int8")
        s["PRIOR_MT2"] = s["PriorIndex"](s["PRIOR_KNN"], s["VIEW_TEXT"]["mt2"])
        s["PRIOR"] = s["PriorIndex"](s["PRIOR_KNN"], s["english"])
        s["PRIOR_INDEX"].update({"prior": s["PRIOR"], "prior_mt2de": s["PriorMt2De"](), "prior_pop": s["PriorPopularity"]()})
    lists, doc = s["REL27_LISTS"], s["doc_ids"]
    out = {"partition": part, "lgbm_seeds": seeds, "t1": {}, "per_claim": {}, "test": {}}
    for name in ("dlrel3_free", "bi_rows"):
        s["RUN_EXPERIMENTS"][:] = [f"ltr_{name}", f"logreg_{name}", name]
        exec(compile((folder / "stages/source_experiments.py").read_text(encoding="utf-8"), "source_experiments", "exec"), s)
        score = dict(zip(s["row_keys"], s["claim_pct"](s["RESULTS"][name]["info"]["row_scores"])))
        docs = {k: set(lists[k]) | (set(lists["ar", k[1]]) if name == "bi_rows" else set()) for k in lists if k[0] == "de"}
        rank = {k: sorted(v, key=lambda i: (-score.get((k, i), 0.), doc[i])) for k, v in docs.items()}
        per = {k[1]: float(s["rel_blend"].t1(rank[k], s["gold"](k), s["judged_nonrelevant"](k))) for k in s["train_keys"] if k[0] == "de" and s["gold"](k)}
        out["t1"][name], out["per_claim"][name] = float(np.mean(list(per.values()))), per
        out["test"][name] = {k[1]: [[int(doc[i]), round(float(score.get((k, i), 0.)), 6)] for i in rank[k]] for k in s["test_keys"] if k[0] == "de"}
        print(part, name, round(out["t1"][name], 4), flush=True)
    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / f"s{part}.json").write_text(json.dumps(out), encoding="utf-8")


def rule():
    got, rng, deltas = [json.loads((HOME / f"s{p}.json").read_text(encoding="utf-8")) for p in PARTITIONS], np.random.default_rng(27), []
    for g in got:
        base, new = g["per_claim"]["dlrel3_free"], g["per_claim"]["bi_rows"]
        deltas.append([new[q] - base[q] for q in sorted(base)])
        print(f"cách chia {g['partition']}: dlrel3 {g['t1']['dlrel3_free']:.4f}, bi_de {g['t1']['bi_rows']:.4f}, Δ {np.mean(deltas[-1]):+.4f}")
    d = np.asarray(deltas)
    low, high = np.quantile(d.mean(0)[rng.integers(0, d.shape[1], (5000, d.shape[1]))].mean(1), [.025, .975])
    ok = d.mean() >= MIN_GAIN and (d.mean(1) > 0).all()
    print(f"Δ trung bình {d.mean():+.4f} [{low:+.4f}, {high:+.4f}] trên {d.shape[1]} claim\nQUY TẮC V49 (gói DE nộp thử): {'ĐẠT' if ok else 'KHÔNG ĐẠT'}")


if __name__ == "__main__":
    run(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 5) if sys.argv[1] == "run" else rule()
