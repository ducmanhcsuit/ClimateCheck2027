got = {l: RESULTS["mlft_full"]["t1_oof_A"][l]["mean"] for l in LANGUAGES}
old = SOURCE["experiments"]["mlft_full"]["per_claim_t1_A"]
rule = VALIDATION["rel27_rule"] = {"reference": {
    "t1": got, "valid": all(abs(got[l] - SOURCE_REFERENCE[l]) <= SOURCE_TOLERANCE for l in LANGUAGES),
    "claims_changed": sum(abs(m["mean"] - old[f"{k[0]}:{k[1]}"]) > 1e-4 for k, m in RESULTS["mlft_full"]["per_claim_A"].items())}, "candidates": {}, "accepted": None}
print(f"MỐC mlft_full: {'KHỚP lượt gốc' if rule['reference']['valid'] else 'LỆCH lượt gốc: KHÔNG dùng kết quả này'} "
      f"{ {l: round(v, 4) for l, v in got.items()} }, {rule['reference']['claims_changed']} claim có T1 khác lượt gốc", flush=True)
BASE_RANK = RESULTS["mlft_full"]["train_rank"] | RESULTS["mlft_full"]["test_rank"]

if not REL27:
    order = {s: sorted({k[1] for k in keys}) for s, keys in (("train", train_keys), ("test", test_keys))}
    for ids in order.values():
        random.Random(SEED).shuffle(ids)
    path = OUTPUT_DIR / "rel27_pairs.json"
    rel_blend.write_pairs(path, {"pool": REL27_POOL, "shared_key": SHARED["shared_key"], "source_run": SOURCE["run_id"], "reference_valid": rule["reference"]["valid"], "t1": got},
                          order, {k: [int(doc_ids[i]) for i in v[:REL27_POOL]] for k, v in BASE_RANK.items()})
    inside = {l: recall_at([k for k in train_keys if k[0] == l], BASE_RANK, REL27_POOL) for l in LANGUAGES}
    print(f"MÔ TẢ danh sách: {REL27_POOL * len(BASE_RANK):,} cặp, recall@{REL27_POOL} trên train { {l: round(v, 4) for l, v in inside.items()} }", flush=True)
    print(f"XONG: submissions/{path.name}, sha256 {file_hash(path)[:16]}", flush=True)
else:
    same = sum(BASE_RANK[k][:REL27_POOL] == v for k, v in REL27_LISTS.items())
    print(f"MÔ TẢ danh sách: {same}/{len(REL27_LISTS)} claim có top {REL27_POOL} dựng lại trùng danh sách đã chấm", flush=True)
    scores = {k: {i: REL27[k, i] for i in v} for k, v in REL27_LISTS.items()}
    relevant, non = {k: gold(k) for k in train_keys}, {k: judged_nonrelevant(k) for k in train_keys}
    MIX = rel_blend.nested({k: REL27_LISTS[k] for k in train_keys}, scores, relevant, non, FOLD)

    def finish(name, head, spec, info):
        """Thứ hạng cuối: 20 bài của danh sách theo thứ tự mới, rồi tới phần còn lại của mlft_full."""
        full = {}
        for k, items in head.items():
            if sorted(items) != sorted(REL27_LISTS[k]):
                raise ValueError(f"{name}: danh sách của {k} đổi thành phần")
            inside = set(items)
            full[k] = [*items, *(i for i in BASE_RANK[k] if i not in inside)]
        train_rank, test_rank = {k: full[k] for k in train_keys}, {k: full[k] for k in test_keys}
        t1_A, per_A = t1_report(train_keys, train_rank, "A")
        RESULTS[name] = {"spec": spec | {"ranker": "ens"}, "info": info, "train_rank": train_rank, "test_rank": test_rank, "t1_oof_A": t1_A,
                         "t1_oof_B": t1_report(train_keys, train_rank, "B")[0], "per_claim_A": per_A, "seconds": 0.}

    free = RESULTS["rel27_free"]["train_rank"] | RESULTS["rel27_free"]["test_rank"]
    listed = {k: set(v) for k, v in REL27_LISTS.items()}
    finish("rel27", {k: [i for i in free[k] if i in listed[k]] for k in REL27_LISTS}, {"source": "rel27_free"}, {})
    alpha_of = lambda k: MIX["all_alpha"] if SPLIT[k] == "test" else MIX["alphas"][FOLD[k[1]]]  # noqa: E731
    finish("rel27_mix", {k: rel_blend.mixed(v, scores[k], alpha_of(k)) for k, v in REL27_LISTS.items()}, {"alphas": MIX["alphas"], "test_alpha": MIX["all_alpha"]}, {})
    per = {n: {k: m["mean"] for k, m in RESULTS[n]["per_claim_A"].items()} for n in ("mlft_full", "rel27", "rel27_mix")}
    print(f"MÔ TẢ rel27_mix: alpha theo fold {MIX['alphas']}, alpha cho test {MIX['all_alpha']}, T1 TB theo alpha {MIX['curve']}", flush=True)
    for name in ("rel27", "rel27_mix"):
        r = rel_blend.delta(per[name], per["mlft_full"], REL27_LEVEL, SEED)
        r["passed"] = bool(rule["reference"]["valid"] and r["ci"]["avg"][0] > 0 and min(r["delta"][l] for l in LANGUAGES) >= -REL27_MAX_LANG_DROP)
        rule["candidates"][name] = r
        t1 = " / ".join(f"{RESULTS[name]['t1_oof_A'][l]['mean']:.4f}" for l in LANGUAGES)
        print(f"QUY TẮC {name}: {'ĐẠT' if r['passed'] else 'KHÔNG ĐẠT'} (T1 OOF {t1}; so với mlft_full, CI {REL27_LEVEL:g}%: {rel_blend.show(r)}; cần cận dưới TB > 0 "
              f"và không ngôn ngữ nào giảm quá {REL27_MAX_LANG_DROP})", flush=True)
    passed = [n for n, r in rule["candidates"].items() if r["passed"]]
    rule["accepted"] = max(passed, key=lambda n: rule["candidates"][n]["delta"]["avg"]) if passed else ""
    print(f"QUY TẮC REL27: {'chọn ' + rule['accepted'] if passed else 'giữ thứ hạng mlft_full'}", flush=True)
    if passed:  # thứ hạng cho notebook 24: OOF của train và top 10 của test
        chosen = RESULTS[rule["accepted"]]
        rel_blend.write_pairs(OUTPUT_DIR / "rel27_ranking.json", {"pool": REL27_POOL, "shared_key": SHARED["shared_key"], "source_run": SOURCE["run_id"], "name": rule["accepted"]}, {},
                              {k: [int(doc_ids[i]) for i in v[:REL27_POOL]] for k, v in (chosen["train_rank"] | chosen["test_rank"]).items()})
