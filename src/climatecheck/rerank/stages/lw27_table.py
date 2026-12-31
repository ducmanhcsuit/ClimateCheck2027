# Thứ tự của notebook 31, hai phần A và B. MBREL giữ vị trí trong thứ tự (1 là đầu) để dùng lại mbrel_rule.
MBREL, LW27_FIRST, LW27_RUNS, lw_bad = {}, {}, [], 0
for lw_path in sorted(INPUT_ROOT.rglob("labeling/lw27.jsonl")):
    info = json.loads((lw_path.parent / "manifest_lw27.json").read_text(encoding="utf-8"))
    if info["pairs_file"]["sha256"] != file_hash(pairs_path) or info["shared_key"] != SHARED["shared_key"] or info["sha256"]["lw27.jsonl"] != file_hash(lw_path):
        raise ValueError(f"{lw_path} không khớp manifest hoặc thuộc danh sách cặp khác.")
    if DLREL_REQUIRE_ALL and not (info["complete"] and (info["machine_check"] or {}).get("passed")):
        raise ValueError(f"{lw_path}: lượt xếp chưa đủ hoặc không hợp lệ theo đăng ký.")
    LW27_RUNS.append({k: info.get(k) for k in ("run_id", "version", "part", "model", "llama_cpp", "system", "prompt", "grammar", "clip", "machine_check", "bad_lists", "scored", "sha256")})
    for line in lw_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lw_bad += r["missing"] > 0
        for d, s, f in zip(r["docs"], r["score"], r["first"], strict=True):
            pair = tuple(r["list"]), id_to_row[d]
            if pair in MBREL:
                raise ValueError(f"{lw_path}: danh sách {r['list']} đã có ở phần khác.")
            MBREL[pair], LW27_FIRST[pair] = s, f
if set(MBREL) != listed:
    raise ValueError(f"lw27 phủ {len(set(MBREL) & listed):,}/{len(listed):,} cặp của danh sách.")
if len({json.dumps([r[k] for k in ("model", "llama_cpp", "system", "prompt", "grammar", "clip")]) for r in LW27_RUNS}) != 1:
    raise ValueError("Hai phần lw27 không cùng mô hình hoặc prompt.")
if DLREL_REQUIRE_ALL and lw_bad > LW27_BAD_SHARE * len(REL27_LISTS):
    raise ValueError(f"KHÔNG HỢP LỆ theo đăng ký: {lw_bad} danh sách có chữ thiếu hoặc lặp.")
place, first = (np.asarray([v.get(p, np.nan) for p in row_keys], dtype="float32") for v in (MBREL, LW27_FIRST))
first_z, _, first_gap = claim_stats(first, GIDS)
new = {"lw27": place, "lw27_first": first, "lw27_first__z": first_z, "lw27_first__gap": first_gap}  # đúng bốn cột đã đăng ký
FEATURES = pd.concat([FEATURES, pd.DataFrame(new, index=FEATURES.index).astype("float32")], axis=1)
b = MBREL_BASE
add_experiment("lw27_free", [*FULL_COLUMNS, "rel27", "rel27__z", "rel27__rk", "rel27__gap", b, f"{b}__z", f"{b}__rk", f"{b}__gap", *new, "prior", "prior_mt2de"])
RUN_EXPERIMENTS[:] = [n for n in RUN_EXPERIMENTS if n.removeprefix("ltr_").removeprefix("logreg_") in ("mlft_full", "rel27_free", f"{b}_free", "lw27_free")]
pairs_sorted = sorted(listed)
VALIDATION["lw27"] = {"runs": LW27_RUNS, "bad_lists": lw_bad,
                      "correlation_with_base": float(np.corrcoef([MBREL[p] for p in pairs_sorted], [DLREL3_SCORES[b][p] for p in pairs_sorted])[0, 1])}
print(f"Thứ tự lw27: {len(MBREL):,} cặp, {lw_bad} danh sách phải sửa; tương quan vị trí với {b} {VALIDATION['lw27']['correlation_with_base']:.4f}", flush=True)
