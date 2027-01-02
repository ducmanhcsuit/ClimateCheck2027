"""V51 `gm31`: thêm điểm 0-9 của Gemma 4 31B vào ranker dlrel3 cho claim DE. Đăng ký trước: PROGRESS.md, 2027-01-02. Chỉ CPU, không nộp.
    python scripts/rerank_trial/gm31.py rank [thư mục điểm] [thư mục kết quả] [số seed LightGBM]   kiểm hợp lệ, học lại ranker, ghi rank.json
    python scripts/rerank_trial/gm31.py rule [thư mục kết quả]                                     áp quy tắc Task 1 và Task 2, ghi rule.json
    python scripts/rerank_trial/gm31.py zip                                                        chỉ khi ĐẠT: tạo gói nộp"""
import hashlib
import json
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar_from_de import FIELDS, LABELS, MEMBERS, TOP_K, read_predictions  # noqa: E402
from t2_dl4 import f1, read  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
HOME, NAME, VERSION = ROOT / "outputs/gm31", "gm31", "5.46.0"
BASE_RANKING = ROOT / "outputs/dlrel3/work/submissions/rel27_ranking.json"
BASE_T1, BASE_T2, TOLERANCE, MIN_GAIN, MAX_T2_DROP = .4831, .5998, .0005, .003, .003
SAME_DIGIT, MAX_MEAN, LOW_SHARE = 32, .2, .01
PAIRS, PAIRS_SHA = 19120, "eac87178"
GOLD = ROOT / "outputs/dlrel3/nb28/submissions"
Q27C = ("outputs/llm_gate/t2/q27c.jsonl", "outputs/rel27/nb23a/labeling/q27c_rel27.jsonl", "outputs/rel27/nb23b/labeling/q27c_rel27.jsonl")
DL4 = ("outputs/dl4/s27/labeling/dl4.jsonl", "outputs/dl4/gop/s127/work/labeling/dl4.jsonl")
SOURCE, SOURCE_SHA = ROOT / "outputs/nop/final_dlrel_dl4t2_v5.43.0.zip", "2824970d97071bc0b452dae5d781e37a2f0d1e11287574ec8526ffd09b8bc2f6"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
rows_of = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()]  # noqa: E731


def load_scores(folder):
    """Điểm của hai nửa và điều kiện hợp lệ số 1 (trừ mốc). Không hợp lệ thì dừng."""
    runs = {}
    for part in "AB":
        here = Path(folder) / part.lower() / "labeling"
        info = json.loads((here / f"manifest_{NAME}.json").read_text(encoding="utf-8"))
        if info["part"] != part or info["limit"] or any(sha(here / n) != v for n, v in info["sha256"].items()):
            raise ValueError(f"Nửa {part}: manifest không khớp tệp điểm.")
        runs[part] = info, rows_of(here / f"{NAME}.jsonl"), rows_of(here / f"{NAME}_check.jsonl")
    same = ("model", "llama_cpp", "length", "system", "prompt", "no_thought", "shared_key")
    if any(runs["A"][0][k] != runs["B"][0][k] for k in same) or any(r[0]["pairs_file"]["sha256"][:8] != PAIRS_SHA for r in runs.values()):
        raise ValueError("Hai nửa khác mô hình, prompt hoặc danh sách cặp.")
    scores = {tuple(r["pair"]): r["score"] for _, rows, _ in runs.values() for r in rows}
    low = sum(r["mass"] < .9 for _, rows, _ in runs.values() for r in rows)
    a, b = ({tuple(r["pair"]): r for r in runs[p][2]} for p in "AB")
    digit = sum(int(np.argmax(a[k]["p"]) == np.argmax(b[k]["p"])) for k in a)
    mean = float(np.mean([abs(a[k]["score"] - b[k]["score"]) for k in a]))
    checks = {"đủ cặp": len(scores) == PAIRS == sum(len(r[1]) for r in runs.values()) and all(r[0]["complete"] for r in runs.values()),
              "chữ số": low <= LOW_SHARE * len(scores), "hai máy": set(a) == set(b) and len(a) == 40 and digit >= SAME_DIGIT and mean <= MAX_MEAN}
    print(f"HỢP LỆ (điểm): {'ĐẠT' if all(checks.values()) else 'KHÔNG ĐẠT'} {checks}; {len(scores):,} cặp, {low} cặp thiếu chữ số, hai máy trùng {digit}/{len(a)}, lệch trung bình {mean:.4f}", flush=True)
    if not all(checks.values()):
        raise SystemExit("Dừng theo đăng ký.")
    return scores, {"checks": checks, "low_mass": low, "same_digit": digit, "mean_abs": mean, "model": runs["A"][0]["model"], "runs": [runs[p][0]["run_id"] for p in "AB"]}


def rank(folder=HOME, out=HOME, seeds=10):
    from climatecheck.rerank.run import apply_overrides
    from climatecheck.rerank.run_dlrel3 import STAGES
    scores, valid = load_scores(folder)
    stages, out = ROOT / "src/climatecheck/rerank/stages", Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = {"__name__": "climatecheck_rerank", "RUN_START": time.time(), "STAGE_SECONDS": {}, "DATA_DIR": stages.parent / "data"}
    config = {"INPUT_ROOT": str(ROOT / "outputs/bi/input"), "WORK_DIR": str(out / "work"), "SOURCE_SEEDS": int(seeds)}
    for stage in STAGES[:STAGES.index("dlrel3_table") + 1]:
        exec(compile((stages / f"{stage}.py").read_text(encoding="utf-8"), stage, "exec"), s)
        if stage == "dlrel3_config":
            apply_overrides(s, config)
    lists, doc, pd = {k: v for k, v in s["REL27_LISTS"].items() if k[0] == "de"}, s["doc_ids"], s["pd"]
    found = {((l, q), s["id_to_row"][d]): v for (l, q, d), v in scores.items()}
    if set(found) != {(k, i) for k, v in lists.items() for i in v}:
        raise ValueError("Điểm không phủ đúng danh sách top 20 DE.")
    value = np.asarray([found.get(p, np.nan) for p in s["row_keys"]], dtype="float32")  # dòng AR: NaN
    new = dict(zip((NAME, f"{NAME}__z", f"{NAME}__rk", f"{NAME}__gap"), (value, *s["claim_stats"](value, s["GIDS"]))))
    s["FEATURES"] = pd.concat([s["FEATURES"], pd.DataFrame(new, index=s["FEATURES"].index).astype("float32")], axis=1)
    four = lambda n: [n, f"{n}__z", f"{n}__rk", f"{n}__gap"]  # noqa: E731
    s["add_experiment"](f"{NAME}_free", [*s["FULL_COLUMNS"], *four("rel27"), *four("dlrel3"), *new, "prior", "prior_mt2de"])
    s["RUN_EXPERIMENTS"][:] = [f"ltr_{NAME}_free", f"logreg_{NAME}_free", f"{NAME}_free"]
    exec(compile((stages / "source_experiments.py").read_text(encoding="utf-8"), "source_experiments", "exec"), s)
    got = s["RESULTS"][f"{NAME}_free"]
    free = got["train_rank"] | got["test_rank"]
    _, base = s["rel_blend"].read_pairs(BASE_RANKING)
    orders = {NAME: {k: [int(doc[i]) for i in free[k] if i in set(v)] for k, v in lists.items()}, "dlrel3": {k: v for k, v in base.items() if k[0] == "de"}}
    if any(set(orders["dlrel3"][k]) != set(o) for k, o in orders[NAME].items()):
        raise ValueError("Hai thứ hạng khác thành phần.")
    gold = {k: ({int(doc[i]) for i in s["gold"](k)}, {int(doc[i]) for i in s["judged_nonrelevant"](k)}) for k in s["train_keys"] if k[0] == "de" and s["gold"](k)}
    t1 = s["rel_blend"].t1
    alone = float(np.mean([t1(sorted(orders["dlrel3"][k], key=lambda d: -scores[(*k, d)]), *g) for k, g in gold.items()]))
    (out / "rank.json").write_text(json.dumps({"version": VERSION, "seeds": int(seeds), "valid": valid, "alone": alone, "fold": {k[1]: int(s["FOLD"][k[1]]) for k in gold},
        "importance": {m: s["RESULTS"][f"{m}_{NAME}_free"]["info"]["importance_top20"] for m in ("ltr", "logreg")},
        "per": {n: {k[1]: t1(o[k], *g) for k, g in gold.items()} for n, o in orders.items()}, "order": {n: {k[1]: v for k, v in o.items()} for n, o in orders.items()}}), encoding="utf-8")
    print(f"MÔ TẢ chỉ xếp top 20 theo Gemma: T1 DE {alone:.4f}", flush=True)


def labels_table():
    """Cặp train DE có nhãn: khóa, nhãn, đặc trưng logistic q27c + dl4."""
    stored, runs = {}, [read(ROOT / p) for p in DL4]
    for p in Q27C:
        stored = read(ROOT / p) | stored
    log = lambda v: np.log(np.clip(v / v.sum(), 1e-5, 1))  # noqa: E731
    row = lambda q, d: np.concatenate([log(stored["de", q, d]), log(np.mean([r["de", q, d] for r in runs], 0)[:3])])  # noqa: E731
    path, = GOLD.glob("oof_gold-*.parquet")
    gold = {(r["claim_id"], int(r["abstract_id"])): LABELS.index(r["gold"]) for r in pq.read_table(path).to_pylist() if r["lang"] == "de"}
    return row, gold


def learner():
    return LogisticRegression(C=.1, max_iter=2000, class_weight="balanced")


def rule(out=HOME):
    got = json.loads((Path(out) / "rank.json").read_text(encoding="utf-8"))
    base, new = got["per"]["dlrel3"], got["per"][NAME]
    ids, rng = sorted(base), np.random.default_rng(27)
    d = np.asarray([new[q] - base[q] for q in ids])
    low, high = np.quantile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [.025, .975])
    fold = np.asarray([got["fold"][q] for q in ids])
    anchored = abs(np.mean(list(base.values())) - BASE_T1) <= TOLERANCE
    print(f"MỐC dlrel3 DE: {'KHỚP' if anchored else 'LỆCH, KHÔNG dùng kết quả này'} {np.mean(list(base.values())):.4f}")
    print(f"T1 DE {NAME} {np.mean(list(new.values())):.4f}, Δ {d.mean():+.4f} [{low:+.4f}, {high:+.4f}] trên {len(d)} claim; theo fold {[round(float(d[fold == f].mean()), 4) for f in range(5)]}")
    row, gold = labels_table()
    keys = sorted(gold)
    table = np.load(ROOT / "outputs/stage2/table.npz")
    fold_of = dict(zip(table["claim"].tolist(), table["fold"].tolist()))
    x, y, part = np.stack([row(*k) for k in keys]), np.asarray([gold[k] for k in keys]), np.asarray([fold_of[q] for q, _ in keys])
    guess = np.zeros(len(y), int)
    for f in range(5):
        guess[part == f] = learner().fit(x[part != f], y[part != f]).predict(x[part == f])
    t2 = {n: f1(y, np.where([d in o[q][:TOP_K] for q, d in keys], guess, 2)) for n, o in got["order"].items()}
    print(f"T2 e2e DE, nhãn q27c + dl4: dlrel3 {t2['dlrel3']:.4f} (đã ghi {BASE_T2}), {NAME} {t2[NAME]:.4f}, Δ {t2[NAME] - t2['dlrel3']:+.4f}")
    report = {"anchored": bool(anchored), "t1": float(np.mean(list(new.values()))), "delta": float(d.mean()), "ci": [float(low), float(high)], "t2": t2, "valid": got["valid"], "alone": got["alone"], "seeds": got["seeds"]}
    report["passed"] = bool(anchored and got["seeds"] == 10 and d.mean() >= MIN_GAIN and t2[NAME] - t2["dlrel3"] >= -MAX_T2_DROP)
    report["claim"] = bool(anchored and low > 0)
    print(f"QUY TẮC V51, để nộp: {'ĐẠT' if report['passed'] else 'KHÔNG ĐẠT'} (cần Δ T1 DE ≥ {MIN_GAIN}, T2 không giảm quá {MAX_T2_DROP}); để viết là tăng: {'ĐẠT' if report['claim'] else 'KHÔNG ĐẠT'} (cần cận dưới > 0)")
    (Path(out) / "rule.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def package():
    if not json.loads((HOME / "rule.json").read_text(encoding="utf-8"))["passed"]:
        raise SystemExit("Quy tắc KHÔNG ĐẠT: không tạo gói.")
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError("Gói nguồn khác gói đã nộp.")
    with zipfile.ZipFile(SOURCE) as z:
        ar, old = z.read(MEMBERS["ar"]), read_predictions(z.read(MEMBERS["de"]))
    order = json.loads((HOME / "rank.json").read_text(encoding="utf-8"))["order"][NAME]
    row, gold = labels_table()
    if {q for q, _ in gold} & set(old) or not set(old) <= set(order):
        raise ValueError("Claim test không khớp gói nguồn, hoặc trùng claim train.")
    keys, top = sorted(gold), {q: order[q][:TOP_K] for q in old}
    model = learner().fit(np.stack([row(*k) for k in keys]), [gold[k] for k in keys])
    label = {(q, d): LABELS[int(model.predict(row(q, d)[None])[0])] for q, docs in top.items() for d in docs}
    text = "\n".join([",".join(FIELDS), *(f"{q},{d},{r},{label[q, d]}" for q, docs in top.items() for r, d in enumerate(docs, 1))]) + "\n"
    dest = ROOT / f"outputs/nop/final_gm31_de_v{VERSION}.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for lang, m in MEMBERS.items():
            z.writestr(zipfile.ZipInfo(m, (2027, 1, 3, 0, 0, 0)), ar if lang == "ar" else text.encode(), zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(dest) as z:
        new = read_predictions(z.read(MEMBERS["de"]))
        if z.testzip() is not None or z.read(MEMBERS["ar"]) != ar or {q: [int(d) for d, _ in v] for q, v in new.items()} != top:
            raise ValueError("ZIP ghi ra sai.")
    info = {"version": VERSION, "experiment": "final_gm31_de", "method": "AR: gói nguồn; DE: ranker dlrel3 + điểm Gemma 4 31B, chỉ đọc claim DE; nhãn: logistic q27c + dl4", "source": [SOURCE.name, SOURCE_SHA],
            "zip": dest.name, "zip_sha256": sha(dest), "claims": len(new), "new_docs_per_claim": round(float(np.mean([len(set(top[q]) - {int(d) for d, _ in old[q]}) for q in old])), 3), "labels": Counter(label.values())}
    (dest.parent / f"manifest_final_gm31_de_v{VERSION}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"rank": rank, "rule": rule, "zip": package}[sys.argv[1]](*sys.argv[2:])
