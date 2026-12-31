t1_of = lambda name: {l: RESULTS[name]["t1_oof_A"][l]["mean"] for l in LANGUAGES}  # noqa: E731
BASE_RANK = RESULTS["mlft_full"]["train_rank"] | RESULTS["mlft_full"]["test_rank"]
for name in ("rel27", MBREL_BASE, NEW_NAME):  # chỉ xếp lại trong 20 bài của danh sách; dl50 đặt NEW_LISTS để xếp trong 50 bài
    free, full = RESULTS[f"{name}_free"]["train_rank"] | RESULTS[f"{name}_free"]["test_rank"], {}
    for k, v in (globals().get("NEW_LISTS", REL27_LISTS) if name == NEW_NAME else REL27_LISTS).items():
        inside = set(v)
        head = [i for i in free[k] if i in inside]
        if len(head) != len(v):
            raise ValueError(f"{name}: danh sách của {k} đổi thành phần")
        full[k] = [*head, *(i for i in BASE_RANK[k] if i not in inside)]
    train_rank, test_rank = {k: full[k] for k in train_keys}, {k: full[k] for k in test_keys}
    t1_A, per_A = t1_report(train_keys, train_rank, "A")
    RESULTS[name] = {"spec": {"source": f"{name}_free", "ranker": "ens"}, "info": {}, "train_rank": train_rank, "test_rank": test_rank, "t1_oof_A": t1_A,
                     "t1_oof_B": t1_report(train_keys, train_rank, "B")[0], "per_claim_A": per_A, "seconds": 0.}
base_wanted = MBREL_BASE_REFERENCE or (DLREL3_REFERENCE if MBREL_BASE == "dlrel" else None)
if base_wanted is None:
    raise ValueError("Cần MBREL_BASE_REFERENCE: T1 OOF của nền ở lượt V40.")
anchors = {}
for name, wanted in (("mlft_full", SOURCE_REFERENCE), ("rel27", DLREL_REFERENCE), (MBREL_BASE, base_wanted)):
    anchors[name] = all(abs(t1_of(name)[l] - wanted[l]) <= SOURCE_TOLERANCE for l in LANGUAGES)
    print(f"MỐC {name}: {'KHỚP' if anchors[name] else 'LỆCH, KHÔNG dùng kết quả này'} { {l: round(v, 4) for l, v in t1_of(name).items()} }", flush=True)
scores = {k: {i: MBREL[k, i] for i in v} for k, v in REL27_LISTS.items() if k in set(train_keys)}
alone = {l: float(np.mean([rel_blend.t1(rel_blend.mixed(REL27_LISTS[k], scores[k], 1.), gold(k), judged_nonrelevant(k)) for k in scores if k[0] == l and gold(k)])) for l in LANGUAGES}
print(f"MÔ TẢ chỉ xếp top 20 theo {NEW_NAME}: T1 { {l: round(v, 4) for l, v in alone.items()} }", flush=True)
per = {n: {k: m["mean"] for k, m in RESULTS[n]["per_claim_A"].items()} for n in ("rel27", MBREL_BASE, NEW_NAME)}
r = rel_blend.delta(per[NEW_NAME], per[MBREL_BASE], DLREL_LEVEL, SEED)
valid, drop_ok = all(anchors.values()), min(r["delta"][l] for l in LANGUAGES) >= -REL27_MAX_LANG_DROP
r["claim"], r["passed"] = bool(valid and r["ci"]["avg"][0] > 0 and drop_ok), bool(valid and r["delta"]["avg"] >= MBREL_MIN_GAIN and drop_ok)
by_fold = {f: float(np.mean([per[NEW_NAME][k] - per[MBREL_BASE][k] for k in per[NEW_NAME] if FOLD[k[1]] == f])) for f in range(N_FOLDS)}
VALIDATION[f"{NEW_NAME}_rule"] = {"base": MBREL_BASE, "anchors": anchors, "alone": alone, "against_base": r, "against_rel27": rel_blend.delta(per[NEW_NAME], per["rel27"], DLREL_LEVEL, SEED), "by_fold": by_fold}
print(f"MÔ TẢ {NEW_NAME} so với rel27: {rel_blend.show(VALIDATION[f'{NEW_NAME}_rule']['against_rel27'])}; Δ TB theo fold so với {MBREL_BASE}: { {f: round(v, 4) for f, v in by_fold.items()} }", flush=True)
print(f"QUY TẮC {NEW_NAME.upper()}, để nộp: {'ĐẠT' if r['passed'] else 'KHÔNG ĐẠT'} (T1 OOF " + " / ".join(f"{t1_of(NEW_NAME)[l]:.4f}" for l in LANGUAGES)
      + f"; so với {MBREL_BASE}, CI {DLREL_LEVEL:g}%: {rel_blend.show(r)}; cần Δ TB ≥ {MBREL_MIN_GAIN} và không ngôn ngữ nào giảm quá {REL27_MAX_LANG_DROP})", flush=True)
print(f"QUY TẮC {NEW_NAME.upper()}, để viết là tăng: {'ĐẠT' if r['claim'] else 'KHÔNG ĐẠT'} (cần cận dưới TB > 0)", flush=True)
if r["passed"]:
    rel_blend.write_pairs(OUTPUT_DIR / "rel27_ranking.json", {"pool": REL27_POOL, "shared_key": SHARED["shared_key"], "source_run": SOURCE["run_id"], "name": NEW_NAME}, {},
                          {k: [int(doc_ids[i]) for i in v[:REL27_POOL]] for k, v in (RESULTS[NEW_NAME]["train_rank"] | RESULTS[NEW_NAME]["test_rank"]).items()})
