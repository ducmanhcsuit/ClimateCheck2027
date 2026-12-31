BASE_RANK = RESULTS[f"{DL4_BASE}_free"]["train_rank"] | RESULTS[f"{DL4_BASE}_free"]["test_rank"]  # chỉ để điền các hạng sau 20, không ảnh hưởng top 10
for name in (DL4_BASE, "dl4"):  # như dlrel3: chỉ xếp lại trong 20 bài của danh sách
    free, full = RESULTS[f"{name}_free"]["train_rank"] | RESULTS[f"{name}_free"]["test_rank"], {}
    for k, v in REL27_LISTS.items():
        inside = set(v)
        head = [i for i in free[k] if i in inside]
        if len(head) != len(v):
            raise ValueError(f"{name}: danh sách của {k} đổi thành phần")
        full[k] = [*head, *(i for i in BASE_RANK[k] if i not in inside)]
    train_rank, test_rank = {k: full[k] for k in train_keys}, {k: full[k] for k in test_keys}
    t1_A, per_A = t1_report(train_keys, train_rank, "A")
    RESULTS[name] = {"spec": {"source": f"{name}_free", "ranker": "ens"}, "info": {}, "train_rank": train_rank, "test_rank": test_rank, "t1_oof_A": t1_A,
                     "t1_oof_B": t1_report(train_keys, train_rank, "B")[0], "per_claim_A": per_A, "seconds": 0.}
base_mean = RESULTS[DL4_BASE]["t1_oof_A"][DL4_LANG]["mean"]
anchored = abs(base_mean - DL4_REFERENCE) <= DL4_TOLERANCE
print(f"MỐC {DL4_BASE} {DL4_LANG}: {'KHỚP' if anchored else 'LỆCH, KHÔNG dùng kết quả này'} {base_mean:.4f}", flush=True)
per = {n: {k: m["mean"] for k, m in RESULTS[n]["per_claim_A"].items()} for n in (DL4_BASE, "dl4")}
r = rel_blend.delta(per["dl4"], per[DL4_BASE], DL4_LEVEL, SEED)
by_fold = {f: round(float(np.mean([per["dl4"][k] - per[DL4_BASE][k] for k in per["dl4"] if k[0] == DL4_LANG and FOLD[k[1]] == f])), 4) for f in range(N_FOLDS)}
(lo, hi), gain, got = r["ci"][DL4_LANG], r["delta"][DL4_LANG], RESULTS["dl4"]["t1_oof_A"]
print(f"KẾT QUẢ dl4 {DL4_LANG}: T1 {got[DL4_LANG]['mean']:.4f}, Δ {gain:+.4f} [{lo:+.4f}, {hi:+.4f}], theo fold {by_fold}; "
      + ", ".join(f"{m} {got[DL4_LANG][m]:.4f} (nền {RESULTS[DL4_BASE]['t1_oof_A'][DL4_LANG][m]:.4f})" for m in ("r@2", "r@5", "r@10", "bpref")), flush=True)
print(f"MÔ TẢ dl4 cả hai ngôn ngữ, mỗi bên theo claim của mình: {rel_blend.show(r)}", flush=True)
new_docs = float(np.mean([len(set(RESULTS["dl4"]["test_rank"][k][:TOP_K]) - set(RESULTS[DL4_BASE]["test_rank"][k][:TOP_K])) for k in test_keys if k[0] == DL4_LANG]))
print(f"MÔ TẢ bài mới trong top 10 mỗi claim test {DL4_LANG}: {new_docs:.2f}", flush=True)
VALIDATION["dl4_rule"] = r | {"base": DL4_BASE, "lang": DL4_LANG, "anchored": anchored, "by_fold": by_fold, "claim": bool(anchored and lo > 0), "passed": bool(anchored and gain >= DL4_MIN_GAIN)}
print(f"QUY TẮC DL4 TASK 1, để nộp: {'ĐẠT' if VALIDATION['dl4_rule']['passed'] else 'KHÔNG ĐẠT'} (cần Δ T1 ≥ {DL4_MIN_GAIN}); "
      f"để viết là tăng: {'ĐẠT' if VALIDATION['dl4_rule']['claim'] else 'KHÔNG ĐẠT'} (cần cận dưới CI {DL4_LEVEL:g}% > 0)", flush=True)
rel_blend.write_pairs(OUTPUT_DIR / "dl4_ranking.json", {"pool": REL27_POOL, "shared_key": SHARED["shared_key"], "source_run": SOURCE["run_id"], "name": "dl4", "passed": VALIDATION["dl4_rule"]["passed"]}, {},
                      {k: [int(doc_ids[i]) for i in v[:REL27_POOL]] for k, v in (RESULTS["dl4"]["train_rank"] | RESULTS["dl4"]["test_rank"]).items()})
