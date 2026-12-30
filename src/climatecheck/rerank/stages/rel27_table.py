# Tìm điểm của notebook 23. Chưa có thì lượt này chỉ dựng danh sách top 20.
from climatecheck.labeling import rel_blend

borrow("scorers", "claim_stats")
found = sorted(INPUT_ROOT.rglob("labeling/rel27.jsonl"))
REL27, REL27_LISTS = {}, {}
if found:
    pairs_path = one_file("rel27_pairs.json", "lượt trước của notebook 22")
    REL27_META, by_id = rel_blend.read_pairs(pairs_path)
    REL27_RUNS = []
    for path in found:  # một phần đủ, hoặc hai phần A và B
        run_info = json.loads((path.parent / "manifest_rel27.json").read_text(encoding="utf-8"))
        if run_info["pairs_file"]["sha256"] != file_hash(pairs_path) or run_info["shared_key"] != SHARED["shared_key"]:
            raise ValueError(f"{path}: điểm thuộc một danh sách cặp khác.")
        if run_info["sha256"]["rel27.jsonl"] != file_hash(path):
            raise ValueError(f"{path} khác bản ghi trong manifest_rel27.json.")
        if REL27_REQUIRE_ALL and not (run_info["complete"] and run_info["answers_ok"] and run_info["machine_check"]["passed"]):
            raise ValueError(f"{path}: lượt chấm chưa đủ hoặc không hợp lệ theo đăng ký.")
        REL27_RUNS.append({k: run_info.get(k) for k in ("run_id", "part", "model", "llama_cpp", "length", "system", "prompt", "machine_check", "interim", "sha256")})
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            pair = tuple(r["pair"][:2]), id_to_row[r["pair"][2]]
            if pair in REL27:
                raise ValueError(f"{path}: cặp {r['pair']} đã có ở phần khác.")
            REL27[pair] = r["score"]
    if len({json.dumps([r[k] for k in ("model", "llama_cpp", "length", "system", "prompt")]) for r in REL27_RUNS}) != 1:
        raise ValueError("Các phần được chấm bằng mô hình hoặc prompt khác nhau.")
    VALIDATION["rel27_runs"] = REL27_RUNS
    REL27_LISTS = {k: [id_to_row[d] for d in v] for k, v in by_id.items()}
    listed = {(k, i) for k, v in REL27_LISTS.items() for i in v}
    if set(REL27) != listed or not listed <= set(row_keys):
        raise ValueError(f"Điểm phủ {len(set(REL27) & listed):,}/{len(listed):,} cặp của danh sách.")
    # Bốn cột như mọi scorer khác (add_scored). Cặp ngoài danh sách là NaN.
    score = np.asarray([REL27.get(p, np.nan) for p in row_keys], dtype="float32")
    FEATURES = pd.concat([FEATURES, pd.DataFrame(dict(zip(("rel27", "rel27__z", "rel27__rk", "rel27__gap"), (score, *claim_stats(score, GIDS)))),
                                                 index=FEATURES.index).astype("float32")], axis=1)
    add_experiment("rel27_free", [*FULL_COLUMNS, "rel27", "rel27__z", "rel27__rk", "rel27__gap", "prior", "prior_mt2de"])
    print(f"Điểm rel27: {len(REL27):,} cặp, trung bình {np.nanmean(score):.2f}", flush=True)
else:
    print("Không có output của notebook 23: chỉ dựng danh sách top 20.", flush=True)
