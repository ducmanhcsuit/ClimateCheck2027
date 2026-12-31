# Điểm hai seed của notebook 33: trung bình xác suất, rồi hai log-odds. Chỉ dùng cặp trong danh sách top 20 của chính dòng đó:
# tệp điểm còn chứa mọi cặp train có nhãn, dùng cả chúng thì việc "có điểm" sẽ lộ nhãn.
DL4_RUNS = {}
for path in sorted(INPUT_ROOT.rglob("labeling/dl4.jsonl")):
    info = json.loads((path.parent / "manifest_dl4.json").read_text(encoding="utf-8"))
    if info["pairs_file"]["sha256"] != file_hash(pairs_path) or info["shared_key"] != SHARED["shared_key"] or info["sha256"]["dl4.jsonl"] != file_hash(path):
        raise ValueError(f"{path} không khớp manifest hoặc thuộc danh sách cặp khác.")
    if info["seed"] in DL4_RUNS or info["seed"] not in DL4_SEEDS or info["limit"] or not (info["valid"] and info["complete"]):
        raise ValueError(f"{path}: seed bị lặp, ngoài đăng ký, hoặc lượt chấm chưa đủ.")
    rows = {tuple(r["pair"]): r["p"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    DL4_RUNS[info["seed"]] = info | {"p": {(k, i): rows[(*k, int(doc_ids[i]))] for k, i in listed}}
if set(DL4_RUNS) != set(DL4_SEEDS) or len({json.dumps([r["model"], r["recipe"]], sort_keys=True) for r in DL4_RUNS.values()}) != 1:
    raise ValueError(f"Cần đúng hai seed {DL4_SEEDS} cùng công thức; có {sorted(DL4_RUNS)}")
order_ = sorted(listed)
stacked = np.asarray([[DL4_RUNS[s]["p"][p] for p in order_] for s in DL4_SEEDS])
mean_p = np.clip(stacked.mean(0), 1e-6, 1)  # cột: S, R, NEI, chưa chấm
odds = {"dl4_rel": np.log(mean_p[:, :2].sum(1) / mean_p[:, 2:].sum(1)), "dl4_judged": np.log(mean_p[:, :3].sum(1) / mean_p[:, 3])}
new = {}
for name, values in odds.items():
    lookup = dict(zip(order_, values))
    score = np.asarray([lookup.get(p, np.nan) for p in row_keys], dtype="float32")
    new |= dict(zip((name, f"{name}__z", f"{name}__rk", f"{name}__gap"), (score, *claim_stats(score, GIDS))))
FEATURES = pd.concat([FEATURES, pd.DataFrame(new, index=FEATURES.index).astype("float32")], axis=1)
b = DL4_BASE
add_experiment("dl4_free", [*FULL_COLUMNS, "rel27", "rel27__z", "rel27__rk", "rel27__gap", b, f"{b}__z", f"{b}__rk", f"{b}__gap", *new, "prior", "prior_mt2de"])
RUN_EXPERIMENTS[:] = [n for n in RUN_EXPERIMENTS if n.removeprefix("ltr_").removeprefix("logreg_") in (f"{b}_free", "dl4_free")]  # quy tắc chỉ cần hai cấu hình này
base_score = [DLREL3_SCORES[b][p] for p in order_]
VALIDATION["dl4_runs"] = {s: {k: r.get(k) for k in ("run_id", "version", "model", "recipe", "seed", "folds", "sha256")} for s, r in DL4_RUNS.items()}
VALIDATION["dl4_correlation"] = {"seeds_p_unjudged": float(np.corrcoef(stacked[:, :, 3])[0, 1])} | {f"{n}_with_{b}": float(np.corrcoef(v, base_score)[0, 1]) for n, v in odds.items()}
print(f"Điểm dl4: {len(order_):,} cặp; tương quan { {k: round(v, 4) for k, v in VALIDATION['dl4_correlation'].items()} }", flush=True)
