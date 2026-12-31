t1_of = lambda name: {l: RESULTS[name]["t1_oof_A"][l]["mean"] for l in LANGUAGES}  # noqa: E731
BASE_RANK = RESULTS["mlft_full"]["train_rank"] | RESULTS["mlft_full"]["test_rank"]
for name in ("rel27", *DLREL3_SCORES):  # như stage dlrel_rule: chỉ xếp lại trong 20 bài của danh sách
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
anchors = {}
for name, wanted in (("mlft_full", SOURCE_REFERENCE), ("rel27", DLREL_REFERENCE), ("dlrel", DLREL3_REFERENCE)):
    anchors[name] = all(abs(t1_of(name)[l] - wanted[l]) <= SOURCE_TOLERANCE for l in LANGUAGES)
    print(f"MỐC {name}: {'KHỚP' if anchors[name] else 'LỆCH, KHÔNG dùng kết quả này'} { {l: round(v, 4) for l, v in t1_of(name).items()} }", flush=True)
per = {n: {k: m["mean"] for k, m in RESULTS[n]["per_claim_A"].items()} for n in ("mlft_full", "rel27", *DLREL3_SCORES)}
repeats = {n: rel_blend.delta(per[n], per["rel27"], DLREL_LEVEL, SEED) for n in ("dlrel", "dlrel_s127", "dlrel_s227", "dlrel3")}
for name, found in repeats.items():
    print(f"MÔ TẢ {name} so với rel27, CI {DLREL_LEVEL:g}%: T1 " + " / ".join(f"{t1_of(name)[l]:.4f}" for l in LANGUAGES) + f"; {rel_blend.show(found)}", flush=True)
r = rel_blend.delta(per["dlrel3"], per["dlrel"], DLREL_LEVEL, SEED)
valid, drop_ok = all(anchors.values()), min(r["delta"][l] for l in LANGUAGES) >= -REL27_MAX_LANG_DROP
r["claim"], r["passed"] = bool(valid and r["ci"]["avg"][0] > 0 and drop_ok), bool(valid and r["delta"]["avg"] > 0 and drop_ok)
by_fold = {f: float(np.mean([per["dlrel3"][k] - per["dlrel"][k] for k in per["dlrel3"] if FOLD[k[1]] == f])) for f in range(N_FOLDS)}
VALIDATION["dlrel3_rule"] = {"anchors": anchors, "against_dlrel": r, "against_rel27": repeats, "by_fold": by_fold}
print(f"MÔ TẢ Δ TB theo fold so với dlrel: { {f: round(v, 4) for f, v in by_fold.items()} }", flush=True)
print(f"QUY TẮC DLREL3, để nộp: {'ĐẠT' if r['passed'] else 'KHÔNG ĐẠT'} (T1 OOF " + " / ".join(f"{t1_of('dlrel3')[l]:.4f}" for l in LANGUAGES)
      + f"; so với dlrel, CI {DLREL_LEVEL:g}%: {rel_blend.show(r)}; cần Δ TB > 0 và không ngôn ngữ nào giảm quá {REL27_MAX_LANG_DROP})", flush=True)
print(f"QUY TẮC DLREL3, để viết là tăng: {'ĐẠT' if r['claim'] else 'KHÔNG ĐẠT'} (cần cận dưới TB > 0)", flush=True)
if r["passed"]:  # cùng định dạng với notebook 22 và 26, để notebook 28 dùng lại
    rel_blend.write_pairs(OUTPUT_DIR / "rel27_ranking.json", {"pool": REL27_POOL, "shared_key": SHARED["shared_key"], "source_run": SOURCE["run_id"], "name": "dlrel3"}, {},
                          {k: [int(doc_ids[i]) for i in v[:REL27_POOL]] for k, v in (RESULTS["dlrel3"]["train_rank"] | RESULTS["dlrel3"]["test_rank"]).items()})
