t1_of = lambda name: {l: RESULTS[name]["t1_oof_A"][l]["mean"] for l in LANGUAGES}  # noqa: E731
base_ok = all(abs(t1_of("mlft_full")[l] - SOURCE_REFERENCE[l]) <= SOURCE_TOLERANCE for l in LANGUAGES)
BASE_RANK = RESULTS["mlft_full"]["train_rank"] | RESULTS["mlft_full"]["test_rank"]
for name in ("rel27", "dlrel"):  # như stage rel27_rule: chỉ xếp lại trong 20 bài của danh sách, rồi tới phần còn lại của mlft_full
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
rel_ok = all(abs(t1_of("rel27")[l] - DLREL_REFERENCE[l]) <= SOURCE_TOLERANCE for l in LANGUAGES)
print(f"MỐC mlft_full: {'KHỚP' if base_ok else 'LỆCH, KHÔNG dùng kết quả này'} { {l: round(v, 4) for l, v in t1_of('mlft_full').items()} }", flush=True)
print(f"MỐC rel27: {'KHỚP' if rel_ok else 'LỆCH, KHÔNG dùng kết quả này'} { {l: round(v, 4) for l, v in t1_of('rel27').items()} }", flush=True)

scores = {k: {i: DLREL[k, i] for i in v} for k, v in REL27_LISTS.items() if k in set(train_keys)}
alone = {l: float(np.mean([rel_blend.t1(rel_blend.mixed(REL27_LISTS[k], scores[k], 1.), gold(k), judged_nonrelevant(k)) for k in scores if k[0] == l and gold(k)])) for l in LANGUAGES}
print(f"MÔ TẢ chỉ xếp top 20 theo dlrel: T1 { {l: round(v, 4) for l, v in alone.items()} }", flush=True)
per = {n: {k: m["mean"] for k, m in RESULTS[n]["per_claim_A"].items()} for n in ("mlft_full", "rel27", "dlrel")}
r = rel_blend.delta(per["dlrel"], per["rel27"], DLREL_LEVEL, SEED)
r["passed"] = bool(base_ok and rel_ok and r["ci"]["avg"][0] > 0 and min(r["delta"][l] for l in LANGUAGES) >= -REL27_MAX_LANG_DROP)
VALIDATION["dlrel_rule"] = {"mlft_full_ok": base_ok, "rel27_ok": rel_ok, "alone": alone, "against_rel27": r, "against_mlft_full": rel_blend.delta(per["dlrel"], per["mlft_full"], DLREL_LEVEL, SEED)}
print(f"MÔ TẢ dlrel so với mlft_full, CI {DLREL_LEVEL:g}%: {rel_blend.show(VALIDATION['dlrel_rule']['against_mlft_full'])}", flush=True)
print(f"QUY TẮC DLREL: {'ĐẠT' if r['passed'] else 'KHÔNG ĐẠT'} (T1 OOF " + " / ".join(f"{t1_of('dlrel')[l]:.4f}" for l in LANGUAGES)
      + f"; so với rel27, CI {DLREL_LEVEL:g}%: {rel_blend.show(r)}; cần cận dưới TB > 0 và không ngôn ngữ nào giảm quá {REL27_MAX_LANG_DROP})", flush=True)
if r["passed"]:  # cùng định dạng với notebook 22, để notebook 24 dùng lại
    rel_blend.write_pairs(OUTPUT_DIR / "rel27_ranking.json", {"pool": REL27_POOL, "shared_key": SHARED["shared_key"], "source_run": SOURCE["run_id"], "name": "dlrel"}, {},
                          {k: [int(doc_ids[i]) for i in v[:REL27_POOL]] for k, v in (RESULTS["dlrel"]["train_rank"] | RESULTS["dlrel"]["test_rank"]).items()})
