"""V38 `stage2`: ranker tầng hai chỉ học trên 20 bài của danh sách rel27. Đăng ký trước: PROGRESS.md, 2026-12-30.
    py -3.14 scripts/rerank_trial/stage2.py table                    dựng bảng feature của 38.240 cặp (chỉ CPU), lưu outputs/stage2/table.npz
    py -3.14 scripts/rerank_trial/stage2.py run <rel27_ranking.json>  học, áp quy tắc; tệp là thứ hạng nền (của notebook 22 hoặc 26)"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from climatecheck.labeling import rel_blend as rb  # noqa: E402

HOME, SEEDS, C, LEVEL, MAX_DROP = ROOT / "outputs/stage2", 10, .01, 95., .003
LANGS = rb.LANGUAGES


def table():
    """Chạy đúng các stage của notebook 26 tới hết dlrel_table, rồi giữ các dòng nằm trong danh sách."""
    from climatecheck.rerank.run import apply_overrides
    from climatecheck.rerank.run_dlrel import STAGES
    folder = ROOT / "src/climatecheck/rerank"
    s = {"__name__": "climatecheck_rerank", "RUN_START": time.time(), "STAGE_SECONDS": {}, "DATA_DIR": folder / "data"}
    for stage in STAGES[:STAGES.index("dlrel_table") + 1]:
        exec(compile((folder / f"stages/{stage}.py").read_text(encoding="utf-8"), stage, "exec"), s)
        if stage == "dlrel_config":
            apply_overrides(s, {"INPUT_ROOT": str(HOME / "input"), "WORK_DIR": str(HOME / "work"), "SOURCE_SEEDS": 1})
        print(stage, "xong", flush=True)
    keys = s["row_keys"]
    rows = np.asarray([i for i, p in enumerate(keys) if p in s["listed"]])
    spec = s["EXPERIMENTS"]["ltr_dlrel_free"]
    cols = s["columns_for"](spec)
    groups = [g for g in s["PRIOR_INDEX"] if g in spec["features"]]
    priors = np.stack([np.hstack([s["prior_matrix"](f, g)[rows] for g in groups]) for f in range(5)]).astype("float32")
    names = cols + [c + g.removeprefix("prior") for g in groups for c in s["PriorIndex"].COLUMNS]
    np.savez_compressed(HOME / "table.npz", X=s["FEATURES"][cols].to_numpy("float32")[rows], priors=priors, names=np.asarray(names), y=s["LABEL_OF"]["A"][rows],
                        fold=s["FOLDS_ARR"][rows], test=s["IS_TEST"][rows].astype(bool), gid=s["GIDS"][rows], lang=np.asarray([keys[i][0][0] for i in rows]),
                        claim=np.asarray([keys[i][0][1] for i in rows]), doc=np.asarray([int(s["doc_ids"][keys[i][1]]) for i in rows]))
    gold = {f"{k[0]}:{k[1]}": [[int(s["doc_ids"][i]) for i in sorted(s["gold"](k))], [int(s["doc_ids"][i]) for i in sorted(s["judged_nonrelevant"](k))]] for k in s["train_keys"]}
    (HOME / "gold.json").write_text(json.dumps(gold), encoding="utf-8")
    print(f"{len(rows):,} dòng × {len(names)} cột, {len(gold)} claim train")


def pct(values, gid):
    import pandas as pd
    return pd.Series(values).groupby(gid).rank(pct=True).to_numpy()


def learn(X_of, y, fold, test, gid, logreg_matrix):
    """Điểm OOF (train) và trung bình 5 fold (test) của hai ranker, đều là hạng phần trăm trong claim."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    space = {}
    exec("LGBM = " + (ROOT / "src/climatecheck/rerank/stages/config.py").read_text(encoding="utf-8").split("LGBM_PARAMS = ")[1].split("LGBM_ROUNDS")[0], space)
    sizes = lambda m: np.unique(gid[m], return_counts=True)[1]  # noqa: E731  gid tăng dần
    out = {"lgbm": np.zeros(len(y)), "logreg": np.zeros(len(y))}
    for f in range(5):
        X, held = X_of(f), fold == f
        use = held | test
        weight = np.where(test, 1 / 5, 1.)[use]
        inner = (fold == (f + 1) % 5) & ~test
        fit = ~test & ~held & ~inner
        for seed in range(27, 27 + SEEDS):
            data = lgb.Dataset(X[fit], y[fit], group=sizes(fit), free_raw_data=False)
            model = lgb.train(space["LGBM"] | {"seed": seed, "deterministic": True, "num_threads": 6}, data, 1000,
                              valid_sets=[lgb.Dataset(X[inner], y[inner], group=sizes(inner), reference=data)], callbacks=[lgb.early_stopping(50, verbose=False)])
            out["lgbm"][use] += weight * pct(model.predict(X[use], num_iteration=model.best_iteration), gid[use]) / SEEDS
        fit = ~test & ~held
        Z, target = logreg_matrix(X, fit), (y == 2).astype(int)
        model = LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=27).fit(Z[fit], target[fit])
        out["logreg"][use] += weight * pct(model.decision_function(Z[use]), gid[use])
    return out


def run(ranking):
    import ast
    t = np.load(HOME / "table.npz")
    meta, base = rb.read_pairs(ranking)
    names, gid, test, fold, y = t["names"].tolist(), t["gid"], t["test"], t["fold"], t["y"]
    keys, docs = list(zip(t["lang"].tolist(), t["claim"].tolist())), t["doc"].tolist()
    with_dl = meta["name"] == "dlrel"
    cols = [i for i, n in enumerate(names[:t["X"].shape[1]]) if with_dl or not n.startswith("dlrel")]
    X0, priors = t["X"][:, cols], t["priors"]
    space = {"np": np}
    code = (ROOT / "src/climatecheck/rerank/stages/experiments.py").read_text(encoding="utf-8")
    exec(compile(ast.Module([n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == "logreg_matrix"], []), "logreg", "exec"), space)
    place = {(k, d): i for k, v in base.items() for i, d in enumerate(v)}
    first = np.asarray([place[k, d] for k, d in zip(keys, docs)])  # KeyError nếu danh sách khác thành phần
    parts = learn(lambda f: np.hstack([X0, priors[f]]), y, fold, test, gid, space["logreg_matrix"]) | {"base": pct(-first, gid)}
    gold = {tuple(k.split(":", 1)): (set(a), set(b)) for k, (a, b) in json.loads((HOME / "gold.json").read_text(encoding="utf-8")).items()}

    def ranks(score):
        found = {}
        for i in np.lexsort((first, -np.round(score, 12), gid)):
            found.setdefault(keys[i], []).append(docs[i])
        return found
    t1 = lambda r: {k: rb.t1(r[k], *gold[k]) for k in gold if gold[k][0]}  # noqa: E731
    mean = lambda v: " / ".join(f"{np.mean([x for k, x in v.items() if k[0] == l]):.4f}" for l in LANGS)  # noqa: E731
    old = t1({k: v for k, v in base.items()})
    print(f"NỀN {meta['name']}: T1 {mean(old)}, {len(old) // 2} claim, {len(cols) + priors.shape[2]} feature")
    for n in ("lgbm", "logreg"):
        v = t1(ranks(parts[n]))
        print(f"MÔ TẢ tầng hai {n} đứng riêng: T1 {mean(v)}; {rb.show(rb.delta(v, old, LEVEL))}")
    final = ranks((parts["base"] + parts["lgbm"] + parts["logreg"]) / 3)
    new = t1(final)
    r = rb.delta(new, old, LEVEL)
    r["passed"] = r["ci"]["avg"][0] > 0 and min(r["delta"][l] for l in LANGS) >= -MAX_DROP
    of = dict(zip(t["claim"].tolist(), fold.tolist()))
    print("MÔ TẢ Δ TB theo fold:", {f: round(float(np.mean([new[k] - old[k] for k in new if of[k[1]] == f])), 4) for f in range(5)})
    print(f"QUY TẮC STAGE2: {'ĐẠT' if r['passed'] else 'KHÔNG ĐẠT'} (T1 {mean(new)}; {rb.show(r)})")
    (HOME / "result.json").write_text(json.dumps({"base": meta["name"], "t1": mean(new), "base_t1": mean(old), "rule": r, "C": C, "seeds": SEEDS}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    if r["passed"]:
        rb.write_pairs(HOME / "rel27_ranking.json", {k: v for k, v in meta.items() if k not in ("order", "name")} | {"name": "stage2"}, {}, final)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    table() if sys.argv[1] == "table" else run(sys.argv[2])
