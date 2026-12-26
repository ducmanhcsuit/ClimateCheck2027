from io import StringIO, TextIOWrapper

fields = ["claim_id", "abstract_id", "rank", "label"]
members = {lang: f"predictions_{lang}.csv" for lang in ("ar", "de")}


def validate_csv(reader, lang, rankings, labels):
    if reader.fieldnames != fields:
        raise ValueError(f"Sai tiêu đề CSV {lang}: {reader.fieldnames}")
    expected = {k[1] for k in test_keys if k[0] == lang}
    seen = defaultdict(list)
    for row in reader:
        qid, aid = row["claim_id"], paper_id(row["abstract_id"])
        rank = len(seen[qid]) + 1
        if qid not in expected or aid not in id_to_row or row["label"] not in LABELS:
            raise ValueError(f"Dòng ngoài schema trong CSV {lang}: {row}")
        if row["rank"] != str(rank) or rank > TOP_K or aid in seen[qid]:
            raise ValueError(f"Hạng hoặc abstract bị lặp/sai trong CSV {lang}: {row}")
        idx = rankings[lang, qid][rank - 1]
        if aid != doc_ids[idx] or row["label"] != labels[(lang, qid), idx]:
            raise ValueError(f"Dự đoán ghi ra khác kết quả mô hình: {row}")
        seen[qid].append(aid)
    if set(seen) != expected or any(len(ids) != TOP_K for ids in seen.values()):
        raise ValueError(f"Thiếu claim hoặc thiếu hạng trong CSV {lang}.")
    return sum(map(len, seen.values()))


def export_submission(name, rankings, labels):
    dest = OUTPUT_DIR / submission_name(name)
    temp = dest.with_suffix(".zip.tmp")
    counts = {}
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for lang, member in members.items():
                buf = StringIO(newline="")
                writer = csv.writer(buf, lineterminator="\n")
                writer.writerow(fields)
                for key in test_keys:
                    if key[0] == lang:
                        for rank, idx in enumerate(rankings[key][:TOP_K], start=1):
                            writer.writerow([key[1], doc_ids[idx], rank, labels[key, idx]])
                archive.writestr(member, buf.getvalue().encode("utf-8"))
        with zipfile.ZipFile(temp) as archive:
            if sorted(archive.namelist()) != sorted(members.values()) or archive.testzip() is not None:
                raise ValueError("ZIP thiếu tệp, thừa tệp hoặc sai CRC.")
            for lang, member in members.items():
                with archive.open(member) as stream, TextIOWrapper(stream, encoding="utf-8", newline="") as text:
                    counts[lang] = validate_csv(csv.DictReader(text), lang, rankings, labels)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest, counts


to_export = list(RESULTS) if EXPORT_EXPERIMENTS == "all" else [n for n in EXPORT_EXPERIMENTS if n in RESULTS]
archives = {}
for name in to_export:
    path, counts = export_submission(name, RESULTS[name]["test_rank"], RESULTS[name]["test_labels"])
    archives[name] = {"archive": path.name, "sha256": file_hash(path), "rows_per_language": counts}

experiments_out = {}
for name, r in RESULTS.items():
    experiments_out[name] = {
        "spec": r["spec"], "info": {k: v for k, v in r["info"].items() if k != "row_scores"},
        "seconds": r["seconds"], "archive": archives.get(name),
        "t1_oof_A": r["t1_oof_A"], "t1_oof_B": r["t1_oof_B"], "t2_oof_e2e": r["t2_oof_e2e"],
        "t2_judged_oof": r.get("t2_judged_oof"), "t2_vs_base": r.get("t2_vs_base"), "t2_comparisons": r.get("t2_comparisons"),
        "vs_reference": r["vs_reference"], "vs_base": r.get("vs_base"),
        "per_claim_t1_A": {f"{k[0]}:{k[1]}": round(m["mean"], 5) for k, m in r["per_claim_A"].items()},
    }
manifest = {
    "version_id": VERSION_ID, "run_id": RUN_ID, "reference": REFERENCE,
    "corpus_size": len(doc_ids), "languages": LANGUAGES, "n_train_claims": len(train_keys), "n_test_claims": len(test_keys),
    "input_sha256": input_hashes, "models": model_ids,
    "devices": [torch.cuda.get_device_name(d) if d != "cpu" else d for d in DEVICES],
    "packages": {p: metadata.version(p) for p in ("torch", "transformers", "huggingface-hub", "tokenizers",
                                                   "faiss-cpu", "numpy", "pyarrow", "lightgbm", "scikit-learn", "pandas")},
    "settings": {"seed": SEED, "views": VIEWS, "view_fallbacks": view_fallbacks, "branch_k": BRANCH_K, "pool_k": POOL_K,
                 "qwen_pool": QWEN_POOL, "nli_pool": NLI_POOL, "ft_pool": FT_POOL, "n_folds": N_FOLDS,
                 "pool_weights": POOL_WEIGHTS, "rrf_k": RRF_K, "needed_scorers": sorted(NEEDED_SCORERS),
                 "pool": {"experiment": POOL_EXPERIMENT, "file_sha256": file_hash(POOL_FILE), "meta": POOL_META,
                          "shared_key": SHARED["shared_key"], "stage1": STAGE1, "qwen_en_pool": QWEN_EN_POOL, "prior_knn": PRIOR_KNN,
                          "reuse_pools": REUSE_POOLS},
                 "ft": {"positive": FT_POSITIVE, "nei": FT_NEI, "neg_ranks": FT_NEG_RANKS, "group": FT_GROUP,
                        "max_pos": FT_MAX_POS, "layers": FT_LAYERS, "epochs": FT_EPOCHS, "lr": FT_LR,
                        "nli_epochs": NLI_FT_EPOCHS, "nli_layers": NLI_FT_LAYERS},
                 "qwenft": {"pool": QFT_POOL, "group": QFT_GROUP, "max_pos": QFT_MAX_POS, "neg_ranks": QFT_NEG_RANKS,
                            "layers": QFT_LAYERS, "rank": QFT_RANK, "alpha": QFT_ALPHA, "targets": QFT_TARGETS, "epochs": QFT_EPOCHS,
                            "lr": QFT_LR, "accum": QFT_ACCUM, "warmup": QFT_WARMUP, "gate_folds": QFT_GATE_FOLDS,
                            "gate_min": QFT_GATE_MIN} if "qwenft" in NEEDED_SCORERS else None,
                 "lgbm": LGBM_PARAMS, "lgbm_rounds": LGBM_ROUNDS, "lgbm_early_stop": LGBM_EARLY_STOP,
                 "llm_prompts": LLM_PROMPTS if any(VIEW_ROLE[v] == "llm" for v in VIEWS) else None,
                 "llm_t2": {"system": LLM_T2_SYSTEM, "prompt": LLM_T2_PROMPT, "answers": LLM_T2_ANSWERS,
                            "length": LLM_T2_LENGTH, "batch": LLM_T2_BATCH} if LLM_T2_EXPERIMENTS else None,
                 "llm_t2s": {"quant": T2S_QUANT, "batch": T2S_BATCH, "length": LLM_T2_LENGTH, "prompt": "như llm_t2",
                             "bitsandbytes": metadata.version("bitsandbytes") if T2S_QUANT else None} if T2S_EXPERIMENTS else None,
                 "mt2": {k: MT2[k] for k in ("translator", "source_key", "texts_key")} if MT2_NEEDED else None,
                 "mt2_de": {k: MT2_DE[k] for k in ("translator", "source_key", "texts_key")} if MT2_DE_NEEDED else None,
                 "t2_q9": {k: v for k, v in T2_Q9.items() if k != "scores"} if T2_Q9 else None,
                 "mlft": FT_SPECS["mlft"]["config"] if "mlft" in NEEDED_SCORERS else None,
                 "cache_import": list(map(str, CACHE_IMPORT))},
    "calibration_t2": {v: {k: c[k] for k in ("window_weight", "neutral_bias")} for v, c in CALIBRATION.items()},
    "score_store": dict(SCORER_INFO),
    "stage_seconds": dict(globals().get("STAGE_SECONDS", {})),
    "gpu_peak_allocated_gb": {d: round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in DEVICES if d != "cpu"},
    "validation": VALIDATION,
    "experiments": experiments_out,
}
manifest_path = OUTPUT_DIR / f"manifest-{RUN_ID}.json"
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

# v4.3: dự đoán OOF từng claim cho phân tích lỗi offline (scripts/paper/analyze_errors.py). Không có văn bản claim.
#   oof_top10: top 10 của mỗi claim train. oof_gold: mọi cặp train có annotation, kèm hạng (trống nếu ngoài pool).
#   label trống nghĩa là bộ gán nhãn đó không dự đoán cặp này (stack chỉ có nhãn OOF cho cặp có annotation).
top_rows, gold_rows = [], []
for name, r in RESULTS.items():
    for k, order in r["train_rank"].items():
        position = {i: rank for rank, i in enumerate(order, start=1)}
        known = judgments.get(k, {})
        top_rows += [(name, *k, FOLD[k[1]], rank, int(doc_ids[i]), known.get(i), r["train_labels"].get((k, i)))
                     for rank, i in enumerate(order[:TOP_K], start=1)]
        gold_rows += [(name, *k, FOLD[k[1]], position.get(i), int(doc_ids[i]), known[i], r["train_labels"].get((k, i)))
                      for i in sorted(known)]
OOF_COLUMNS = ["experiment", "lang", "claim_id", "fold", "rank", "abstract_id", "gold", "label"]
oof_paths = []
for stem, rows in (("oof_top10", top_rows), ("oof_gold", gold_rows)):
    path = OUTPUT_DIR / f"{stem}-{RUN_ID}.parquet"
    pd.DataFrame(rows, columns=OOF_COLUMNS).astype({"rank": "Int32"}).to_parquet(path, index=False)
    oof_paths.append(path)

# Gói mọi ZIP nộp bài + manifest + OOF vào một tệp ở gốc /kaggle/working để tải về một lần (runner thêm pipeline.log khi xong).
# ZIP bên trong giữ nguyên từng byte (ZIP_STORED), nộp lên Codabench từng ZIP như cũ.
BUNDLE_PATH = WORK_DIR / f"submissions-{RUN_ID}.zip"
bundle_temp = BUNDLE_PATH.with_suffix(".zip.tmp")
with zipfile.ZipFile(bundle_temp, "w", compression=zipfile.ZIP_STORED) as bundle:
    for a in sorted(archives.values(), key=lambda a: a["archive"]):
        bundle.write(OUTPUT_DIR / a["archive"], a["archive"])
    for path in [manifest_path, *oof_paths]:
        bundle.write(path, path.name, compress_type=zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(bundle_temp) as bundle:
    for a in archives.values():
        if hashlib.sha256(bundle.read(a["archive"])).hexdigest() != a["sha256"]:
            raise ValueError(f"ZIP trong gói khác tệp gốc: {a['archive']}")
bundle_temp.replace(BUNDLE_PATH)

# Bảng feature (không có văn bản claim) để phân tích offline.
store_dir = WORK_DIR / "v5_store"
store_dir.mkdir(exist_ok=True)
FEATURES.assign(lang=[CLAIM_ORDER[g][0] for g in FEATURES["gid"]], claim_id=[CLAIM_ORDER[g][1] for g in FEATURES["gid"]],
                abstract_id=[doc_ids[i] for i in FEATURES["idx"]]).to_parquet(store_dir / "features.parquet", index=False)

print("\n===== Kết quả OOF trên train (proxy, KHÔNG phải điểm chính thức) =====")
print(f"{'thí nghiệm':<17} " + " ".join(f"{l}:T1(A)  {l}:T1(B)  {l}:T2e2e  {l}:Δref[CI90]           " for l in LANGUAGES))
for name, r in RESULTS.items():
    cells = []
    for lang in LANGUAGES:
        a, b, t2 = r["t1_oof_A"].get(lang), r["t1_oof_B"].get(lang), r["t2_oof_e2e"].get(lang)
        ref = (r["vs_reference"] or {}).get(lang)
        delta = (f"{ref['delta']:+.4f}[{ref['ci90'][0]:+.3f},{ref['ci90'][1]:+.3f}]{'*' if ref['better'] else ' '}"
                 if ref else "(mốc)".ljust(26))
        cells.append(f"{a['mean'] if a else float('nan'):.4f}   {b['mean'] if b else float('nan'):.4f}   "
                     f"{t2['macro_f1']:.4f}   {delta}")
    print(f"{name:<17} " + "   ".join(cells))
print("* = khoảng tin cậy 90% của mức tăng so với", REFERENCE, "nằm trên 0.")
print(f"ZIP: {sorted(a['archive'] for a in archives.values())}")
print(f"Thông tin lần chạy: {manifest_path}")
print(f"Gói tải về (mọi ZIP + manifest + log): {BUNDLE_PATH}")
