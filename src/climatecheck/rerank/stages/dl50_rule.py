# Sau mbrel_rule: điều kiện Δ T1 DE > 0 để nộp, và mô tả tách phần tăng do mở rộng danh sách.
rule = VALIDATION[f"{NEW_NAME}_rule"]
free, narrow = RESULTS[f"{NEW_NAME}_free"]["train_rank"], {}
for k in train_keys:
    inside = set(REL27_LISTS[k])
    narrow[k] = [*(i for i in free[k] if i in inside), *(i for i in BASE_RANK[k] if i not in inside)]
only20 = {k: m["mean"] for k, m in t1_report(train_keys, narrow, "A")[1].items()}
rule["against_top20_only"] = rel_blend.delta(per[NEW_NAME], only20, DLREL_LEVEL, SEED)
rule["top20_only_against_base"] = rel_blend.delta(only20, per[MBREL_BASE], DLREL_LEVEL, SEED)
ranks = RESULTS[NEW_NAME]["train_rank"] | RESULTS[NEW_NAME]["test_rank"]
rule["new_docs_in_top10"] = {s: float(np.mean([len(set(ranks[k][:TOP_K]) - set(REL27_LISTS[k])) for k in keys])) for s, keys in (("train", train_keys), ("test", test_keys))}
promoted = [judgments[k].get(i, "chưa nhãn") if k in judgments else "chưa nhãn" for k in train_keys for i in ranks[k][:TOP_K] if i not in set(REL27_LISTS[k])]
rule["promoted_labels"] = {n: promoted.count(n) for n in sorted(set(promoted))}
print(f"MÔ TẢ chỉ xếp trong top {REL27_POOL}, so với {MBREL_BASE}: {rel_blend.show(rule['top20_only_against_base'])}", flush=True)
print(f"MÔ TẢ mở rộng từ top {REL27_POOL} lên {DL50_POOL}, cùng ranker: {rel_blend.show(rule['against_top20_only'])}; "
      f"bài hạng {REL27_POOL + 1}-{DL50_POOL} lọt top 10 mỗi claim {rule['new_docs_in_top10']}, nhãn train {rule['promoted_labels']}", flush=True)
for name in ("r@2", "r@5", "r@10", "bpref"):
    print(f"MÔ TẢ {name}: " + ", ".join(f"{l} {RESULTS[MBREL_BASE]['t1_oof_A'][l][name]:.4f} -> {RESULTS[NEW_NAME]['t1_oof_A'][l][name]:.4f}" for l in LANGUAGES), flush=True)
rule["submit"] = bool(r["passed"] and r["delta"]["de"] > 0)
print(f"QUY TẮC {NEW_NAME.upper()}, cuối cùng để nộp (thêm Δ DE > 0): {'ĐẠT' if rule['submit'] else 'KHÔNG ĐẠT'}", flush=True)
if r["passed"] and not rule["submit"]:
    (OUTPUT_DIR / "rel27_ranking.json").unlink()
