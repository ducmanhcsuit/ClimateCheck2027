# Một thứ hạng cho mỗi claim_id: trung bình hạng phần trăm của dòng AR và dòng DE, xếp trong hợp hai danh sách top 20.
base_meta, base_lists = rel_blend.read_pairs(BI_BASE_RANKING)
if base_meta["name"] != BI_BASE or base_meta["shared_key"] != SHARED["shared_key"] or set(base_lists) != set(REL27_LISTS):
    raise ValueError(f"{BI_BASE_RANKING}: không phải thứ hạng {BI_BASE} của cùng dữ liệu.")
base_rank = {k: [id_to_row[d] for d in v] for k, v in base_lists.items()}
row_score = dict(zip(row_keys, claim_pct(RESULTS["bi_rows"]["info"]["row_scores"])))
QIDS = sorted({k[1] for k in CLAIM_ORDER})


def bi_order(q, langs, docs):
    """Bài trong docs, điểm giảm dần; hòa thì theo doc_id."""
    return sorted(docs, key=lambda i: (-sum(row_score.get(((l, q), i), 0.) for l in langs), doc_ids[i]))


def bi_t1(order):
    return {k: rel_blend.t1(order[k[1]], gold(k), judged_nonrelevant(k)) for k in train_keys if gold(k)}


union = {q: sorted({*REL27_LISTS["ar", q], *REL27_LISTS["de", q]}) for q in QIDS}
orders = {"bi": {q: bi_order(q, LANGUAGES, union[q]) for q in QIDS}, "bi_de_rows": {q: bi_order(q, ("de",), union[q]) for q in QIDS},
          "bi_ar_rows": {q: bi_order(q, ("ar",), union[q]) for q in QIDS}, "bi_de20": {q: bi_order(q, LANGUAGES, REL27_LISTS["de", q]) for q in QIDS}}
base = bi_t1({q: base_rank[BI_BASE_LANG, q] for q in QIDS})
base_mean = float(np.mean([v for k, v in base.items() if k[0] == "de"]))
anchored = abs(base_mean - BI_REFERENCE) <= BI_TOLERANCE
print(f"MỐC {BI_BASE} {BI_BASE_LANG}: {'KHỚP' if anchored else 'LỆCH, KHÔNG dùng kết quả này'} {base_mean:.4f}", flush=True)
rule = VALIDATION["bi_rule"] = {"base": BI_BASE, "base_lang": BI_BASE_LANG, "anchored": anchored, "variants": {}}
for name, order in orders.items():
    per = bi_t1(order)
    r = rel_blend.delta(per, base, BI_LEVEL, SEED)
    ranks = {k: order[k[1]] for k in CLAIM_ORDER}
    t1_A, per_A = t1_report(train_keys, {k: ranks[k] for k in train_keys}, "A")
    RESULTS[name] = {"spec": {"source": "bi_rows", "ranker": "ens"}, "info": {}, "train_rank": {k: ranks[k] for k in train_keys}, "test_rank": {k: ranks[k] for k in test_keys},
                     "t1_oof_A": t1_A, "t1_oof_B": t1_report(train_keys, {k: ranks[k] for k in train_keys}, "B")[0], "per_claim_A": per_A, "seconds": 0.}
    by_fold = {f: round(float(np.mean([per[k] - base[k] for k in per if k[0] == "de" and FOLD[k[1]] == f])), 4) for f in range(N_FOLDS)}
    rule["variants"][name] = r | {"t1": t1_A["de"], "by_fold": by_fold}
    lo, hi = r["ci"]["de"]
    print(f"{'KẾT QUẢ' if name == 'bi' else 'MÔ TẢ'} {name}: T1 {t1_A['de']['mean']:.4f}, Δ {r['delta']['de']:+.4f} [{lo:+.4f}, {hi:+.4f}], theo fold {by_fold}; "
          + ", ".join(f"{m} {t1_A['de'][m]:.4f}" for m in ("r@2", "r@5", "r@10", "bpref")), flush=True)
main_result = rule["variants"]["bi"]
rule["claim"] = bool(anchored and main_result["ci"]["de"][0] > 0)
rule["passed"] = bool(anchored and main_result["delta"]["de"] >= BI_MIN_GAIN)
new_docs = float(np.mean([len(set(orders["bi"][k[1]][:TOP_K]) - set(base_rank["de", k[1]][:TOP_K])) for k in test_keys]))
print(f"MÔ TẢ bài mới trong top 10 mỗi claim test so với {BI_BASE} DE: {new_docs:.2f}", flush=True)
print(f"QUY TẮC BI, để nộp: {'ĐẠT' if rule['passed'] else 'KHÔNG ĐẠT'} (cần Δ T1 ≥ {BI_MIN_GAIN}); để viết là tăng: {'ĐẠT' if rule['claim'] else 'KHÔNG ĐẠT'} (cần cận dưới CI {BI_LEVEL:g}% > 0)", flush=True)
rel_blend.write_pairs(OUTPUT_DIR / "bi_ranking.json", {"pool": REL27_POOL, "shared_key": SHARED["shared_key"], "source_run": SOURCE["run_id"], "name": "bi", "passed": rule["passed"]}, {},
                      {k: [int(doc_ids[i]) for i in orders["bi"][k[1]][:REL27_POOL]] for k in CLAIM_ORDER})
