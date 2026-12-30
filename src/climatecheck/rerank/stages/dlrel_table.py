# Điểm của notebook 25 thành bốn cột, thêm vào đúng tập cột của rel27.
if not REL27:
    raise ValueError("Cần output cuối của notebook 23 (labeling/rel27.jsonl).")
dl_path = one_file("labeling/dlrel.jsonl", "notebook 25")
DLREL_META = json.loads((dl_path.parent / "manifest_dlrel.json").read_text(encoding="utf-8"))
if DLREL_META["pairs_file"]["sha256"] != file_hash(pairs_path) or DLREL_META["shared_key"] != SHARED["shared_key"] or DLREL_META["sha256"]["dlrel.jsonl"] != file_hash(dl_path):
    raise ValueError(f"{dl_path} không khớp manifest hoặc thuộc danh sách cặp khác.")
if DLREL_REQUIRE_ALL and not (DLREL_META["valid"] and DLREL_META["complete"]):
    raise ValueError("Lượt chấm của notebook 25 chưa đủ hoặc không hợp lệ theo đăng ký.")
DLREL = {}
for line in dl_path.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    DLREL[tuple(r["pair"][:2]), id_to_row[r["pair"][2]]] = r["score"]
if set(DLREL) != listed:
    raise ValueError(f"Điểm phủ {len(set(DLREL) & listed):,}/{len(listed):,} cặp của danh sách.")
VALIDATION["dlrel_run"] = {k: DLREL_META.get(k) for k in ("run_id", "version", "model", "recipe", "seed", "folds", "sha256")}
score = np.asarray([DLREL.get(p, np.nan) for p in row_keys], dtype="float32")
DLREL_COLUMNS = ("dlrel", "dlrel__z", "dlrel__rk", "dlrel__gap")
FEATURES = pd.concat([FEATURES, pd.DataFrame(dict(zip(DLREL_COLUMNS, (score, *claim_stats(score, GIDS)))), index=FEATURES.index).astype("float32")], axis=1)
add_experiment("dlrel_free", [*FULL_COLUMNS, "rel27", "rel27__z", "rel27__rk", "rel27__gap", *DLREL_COLUMNS, "prior", "prior_mt2de"])
print(f"Điểm dlrel: {len(DLREL):,} cặp, trung bình {np.nanmean(score):.2f}", flush=True)
