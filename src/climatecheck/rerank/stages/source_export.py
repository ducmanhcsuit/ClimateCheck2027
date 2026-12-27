# Manifest cùng cấu trúc với notebook 08 (không có Task 2, không có ZIP nộp bài) và top 10 OOF, gói vào submissions-<RUN_ID>.zip.
manifest = {
    "version_id": VERSION_ID, "run_id": RUN_ID, "feature_run_id": SOURCE["run_id"], "languages": LANGUAGES,
    "n_train_claims": len(train_keys), "n_test_claims": len(test_keys), "packages": PACKAGES, "devices": ["cpu"],
    "input_sha256": input_hashes | {"features.parquet": file_hash(FEATURE_FILE), SOURCE_MANIFEST.name: file_hash(SOURCE_MANIFEST)},
    "settings": {"seed": SEED, "n_folds": N_FOLDS, "pool": POOL_EXPERIMENT, "lgbm": LGBM_PARAMS, "lgbm_rounds": LGBM_ROUNDS, "lgbm_early_stop": LGBM_EARLY_STOP,
                 "seeds": SOURCE_SEEDS, "branches": SOURCE_BRANCHES, "drops": SOURCE_DROPS, "pool_weights": POOL_WEIGHTS, "rrf_k": RRF_K},
    "stage_seconds": dict(STAGE_SECONDS), "validation": VALIDATION,
    "experiments": {n: {"spec": r["spec"], "info": {k: v for k, v in r["info"].items() if k != "row_scores"}, "seconds": r["seconds"], "archive": None,
                        "t1_oof_A": r["t1_oof_A"], "t1_oof_B": r["t1_oof_B"], "t2_oof_e2e": {},
                        "per_claim_t1_A": {f"{k[0]}:{k[1]}": round(m["mean"], 5) for k, m in r["per_claim_A"].items()}} for n, r in RESULTS.items()}}
manifest_path = OUTPUT_DIR / f"manifest-{RUN_ID}.json"
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
rows = [(n, *k, FOLD[k[1]], rank, int(doc_ids[i]), judgments[k].get(i)) for n, r in RESULTS.items() if r["spec"]["ranker"] == "ens"
        for k, order in r["train_rank"].items() for rank, i in enumerate(order[:TOP_K], start=1)]
oof_path = OUTPUT_DIR / f"oof_top10-{RUN_ID}.parquet"
pd.DataFrame(rows, columns=["experiment", "lang", "claim_id", "fold", "rank", "abstract_id", "gold"]).to_parquet(oof_path, index=False)
BUNDLE_PATH = WORK_DIR / f"submissions-{RUN_ID}.zip"
with zipfile.ZipFile(BUNDLE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for path in (manifest_path, oof_path):
        bundle.write(path, path.name)
print(f"Thông tin lần chạy: {manifest_path}\nGói tải về: {BUNDLE_PATH}")
