# Điểm của notebook 29 (mbrel) hoặc 30 (dlhard). Chỉ giữ thí nghiệm nền và thí nghiệm nền cộng 4 cột mới.
mb_path = one_file(f"labeling/{NEW_NAME}.jsonl", "notebook 29 hoặc 30")
MBREL_META = json.loads((mb_path.parent / f"manifest_{NEW_NAME}.json").read_text(encoding="utf-8"))
if MBREL_META["pairs_file"]["sha256"] != file_hash(pairs_path) or MBREL_META["shared_key"] != SHARED["shared_key"] or MBREL_META["sha256"][f"{NEW_NAME}.jsonl"] != file_hash(mb_path):
    raise ValueError(f"Điểm {NEW_NAME} không khớp manifest hoặc thuộc danh sách cặp khác.")
if DLREL_REQUIRE_ALL and not (MBREL_META["valid"] and MBREL_META["complete"]):
    raise ValueError(f"Lượt chấm {NEW_NAME} chưa đủ hoặc không hợp lệ theo đăng ký.")
rows = [json.loads(line) for line in mb_path.read_text(encoding="utf-8").splitlines()]
MBREL = {(tuple(r["pair"][:2]), id_to_row[r["pair"][2]]): r["score"] for r in rows}
if set(MBREL) != listed:
    raise ValueError(f"Điểm {NEW_NAME} có {len(MBREL):,} cặp, danh sách có {len(listed):,}")
score = np.asarray([MBREL.get(p, np.nan) for p in row_keys], dtype="float32")
new = dict(zip((NEW_NAME, f"{NEW_NAME}__z", f"{NEW_NAME}__rk", f"{NEW_NAME}__gap"), (score, *claim_stats(score, GIDS))))
FEATURES = pd.concat([FEATURES, pd.DataFrame(new, index=FEATURES.index).astype("float32")], axis=1)
b = MBREL_BASE
add_experiment(f"{NEW_NAME}_free", [*FULL_COLUMNS, "rel27", "rel27__z", "rel27__rk", "rel27__gap", b, f"{b}__z", f"{b}__rk", f"{b}__gap", *new, "prior", "prior_mt2de"])
keep = [n for n in RUN_EXPERIMENTS if n.removeprefix("ltr_").removeprefix("logreg_") in ("mlft_full", "rel27_free", f"{b}_free", f"{NEW_NAME}_free")]
RUN_EXPERIMENTS[:] = keep
pairs_sorted = sorted(listed)
VALIDATION[NEW_NAME] = {k: MBREL_META.get(k) for k in ("run_id", "version", "model", "recipe", "seed", "folds", "sha256")} | {
    "correlation_with_base": float(np.corrcoef([MBREL[p] for p in pairs_sorted], [DLREL3_SCORES[b][p] for p in pairs_sorted])[0, 1])}
print(f"Điểm {NEW_NAME}: {len(MBREL):,} cặp; tương quan với {b} {VALIDATION[NEW_NAME]['correlation_with_base']:.4f}", flush=True)
