# Danh sách top 50 và điểm của notebook 32. NEW_LISTS cho mbrel_rule xếp lại trong 50 bài thay vì 20.
dl50_pairs = one_file("dl50_pairs.json", "danh sách top 50")
NEW_LISTS = {k: [id_to_row[d] for d in v] for k, v in rel_blend.read_pairs(dl50_pairs)[1].items()}
if set(NEW_LISTS) != set(REL27_LISTS) or any(len(set(v)) != DL50_POOL or v[:REL27_POOL] != REL27_LISTS[k] for k, v in NEW_LISTS.items()):
    raise ValueError("Danh sách top 50 phải là 20 bài của rel27_pairs.json, giữ thứ tự, cộng các bài khác nhau.")
mb_path = one_file(f"labeling/{NEW_NAME}.jsonl", "notebook 32")
MBREL_META = json.loads((mb_path.parent / f"manifest_{NEW_NAME}.json").read_text(encoding="utf-8"))
if MBREL_META["pairs_file"]["sha256"] != file_hash(dl50_pairs) or MBREL_META["shared_key"] != SHARED["shared_key"] or MBREL_META["sha256"][f"{NEW_NAME}.jsonl"] != file_hash(mb_path):
    raise ValueError(f"Điểm {NEW_NAME} không khớp manifest hoặc thuộc danh sách cặp khác.")
if DLREL_REQUIRE_ALL and not (MBREL_META["valid"] and MBREL_META["complete"]):
    raise ValueError(f"Lượt chấm {NEW_NAME} chưa đủ hoặc không hợp lệ theo đăng ký.")
rows = [json.loads(line) for line in mb_path.read_text(encoding="utf-8").splitlines()]
MBREL = {(tuple(r["pair"][:2]), id_to_row[r["pair"][2]]): r["score"] for r in rows}
wide = {(k, i) for k, v in NEW_LISTS.items() for i in v}
if set(MBREL) != wide or not wide <= set(row_keys):
    raise ValueError(f"Điểm {NEW_NAME} có {len(MBREL):,} cặp, danh sách có {len(wide):,}, hoặc có cặp ngoài bảng feature.")
score = np.asarray([MBREL.get(p, np.nan) for p in row_keys], dtype="float32")
new = dict(zip((NEW_NAME, f"{NEW_NAME}__z", f"{NEW_NAME}__rk", f"{NEW_NAME}__gap"), (score, *claim_stats(score, GIDS))))
FEATURES = pd.concat([FEATURES, pd.DataFrame(new, index=FEATURES.index).astype("float32")], axis=1)
b = MBREL_BASE
add_experiment(f"{NEW_NAME}_free", [*FULL_COLUMNS, "rel27", "rel27__z", "rel27__rk", "rel27__gap", b, f"{b}__z", f"{b}__rk", f"{b}__gap", *new, "prior", "prior_mt2de"])
RUN_EXPERIMENTS[:] = [n for n in RUN_EXPERIMENTS if n.removeprefix("ltr_").removeprefix("logreg_") in ("mlft_full", "rel27_free", f"{b}_free", f"{NEW_NAME}_free")]
top = sorted(listed)
VALIDATION[NEW_NAME] = {k: MBREL_META.get(k) for k in ("run_id", "version", "model", "recipe", "seed", "folds", "sha256")} | {
    "correlation_with_base_top20": float(np.corrcoef([MBREL[p] for p in top], [DLREL3_SCORES[b][p] for p in top])[0, 1])}
print(f"Điểm {NEW_NAME}: {len(MBREL):,} cặp; tương quan với {b} trong top {REL27_POOL}: {VALIDATION[NEW_NAME]['correlation_with_base_top20']:.4f}", flush=True)
