# Điểm của ba lượt notebook 25 (mỗi seed một lượt). Mỗi seed cho một cấu hình riêng; dlrel3 dùng trung bình cộng ba điểm.
if not REL27:
    raise ValueError("Cần output cuối của notebook 23 (labeling/rel27.jsonl).")
SEED_SCORES, VALIDATION["dlrel3_runs"] = {}, {}
for dl_path in sorted(INPUT_ROOT.rglob("labeling/dlrel.jsonl")):
    info = json.loads((dl_path.parent / "manifest_dlrel.json").read_text(encoding="utf-8"))
    if info["pairs_file"]["sha256"] != file_hash(pairs_path) or info["shared_key"] != SHARED["shared_key"] or info["sha256"]["dlrel.jsonl"] != file_hash(dl_path):
        raise ValueError(f"{dl_path} không khớp manifest hoặc thuộc danh sách cặp khác.")
    if info["seed"] in SEED_SCORES or info["seed"] not in DLREL3_SEEDS:
        raise ValueError(f"{dl_path}: seed {info['seed']} bị lặp hoặc không có trong đăng ký.")
    if DLREL_REQUIRE_ALL and not (info["valid"] and info["complete"]):
        raise ValueError(f"{dl_path}: lượt chấm chưa đủ hoặc không hợp lệ theo đăng ký.")
    rows = [json.loads(line) for line in dl_path.read_text(encoding="utf-8").splitlines()]
    SEED_SCORES[info["seed"]] = {(tuple(r["pair"][:2]), id_to_row[r["pair"][2]]): r["score"] for r in rows}
    VALIDATION["dlrel3_runs"][info["seed"]] = {k: info.get(k) for k in ("run_id", "version", "model", "recipe", "seed", "folds", "sha256")}
if set(SEED_SCORES) != set(DLREL3_SEEDS) or any(set(s) != listed for s in SEED_SCORES.values()):
    raise ValueError(f"Cần đủ ba seed {DLREL3_SEEDS} trên đúng danh sách; có {sorted(SEED_SCORES)}")
if len({json.dumps([r["model"], r["recipe"]], sort_keys=True) for r in VALIDATION["dlrel3_runs"].values()}) != 1:
    raise ValueError("Ba seed không cùng mô hình hoặc công thức.")
DLREL3_SCORES = {"dlrel": SEED_SCORES[27], "dlrel_s127": SEED_SCORES[127], "dlrel_s227": SEED_SCORES[227],
                 "dlrel3": {p: float(np.mean([SEED_SCORES[s][p] for s in DLREL3_SEEDS])) for p in listed}}
added = {}
for name, values in DLREL3_SCORES.items():
    score = np.asarray([values.get(p, np.nan) for p in row_keys], dtype="float32")
    added |= dict(zip((name, f"{name}__z", f"{name}__rk", f"{name}__gap"), (score, *claim_stats(score, GIDS))))
FEATURES = pd.concat([FEATURES, pd.DataFrame(added, index=FEATURES.index).astype("float32")], axis=1)
for name in DLREL3_SCORES:
    add_experiment(f"{name}_free", [*FULL_COLUMNS, "rel27", "rel27__z", "rel27__rk", "rel27__gap", name, f"{name}__z", f"{name}__rk", f"{name}__gap", "prior", "prior_mt2de"])
matrix = np.asarray([[SEED_SCORES[s][p] for p in sorted(listed)] for s in DLREL3_SEEDS])
VALIDATION["dlrel3_seed_correlation"] = np.corrcoef(matrix).round(4).tolist()
print(f"Điểm ba seed: {len(listed):,} cặp; tương quan giữa các seed {VALIDATION['dlrel3_seed_correlation']}", flush=True)
