# FINAL_NAME (final_rel27 ở notebook 24, final_dlrel ở notebook 28): 20 bài đầu theo thứ hạng đã chọn, phần còn lại theo final_full; gán nhãn lại bằng stack với q27c.
BASE, FINAL_NAME = RESULTS["final_full"], f"final_{REL27_META['name']}"
if set(REL27_RANKING) != set(CLAIM_ORDER):
    raise ValueError("rel27_ranking.json không phủ đúng danh sách claim.")


def reranked(ranks):
    out = {}
    for k, order in ranks.items():
        head = [id_to_row[d] for d in REL27_RANKING[k]]
        inside = set(head)
        out[k] = [*head, *(i for i in order if i not in inside)]
    return out


train_rank, test_rank = reranked(BASE["train_rank"]), reranked(BASE["test_rank"])
t1_A, per_A = t1_report(train_keys, train_rank, "A")
EXPERIMENTS[FINAL_NAME] = EXPERIMENTS["final_full"] | {"t2": "stack:q27c", "base": "final_t2", "ranking": REL27_META["name"]}
RESULTS[FINAL_NAME] = BASE | {"spec": EXPERIMENTS[FINAL_NAME], "info": {"ranking": REL27_META}, "train_rank": train_rank, "test_rank": test_rank, "t1_oof_A": t1_A,
                                 "t1_oof_B": t1_report(train_keys, train_rank, "B")[0], "per_claim_A": per_A, "vs_base": None, "vs_reference": None, "t2_comparisons": None, "t2_vs_base": None}
train_labels, test_labels, judged, e2e, detail = label_ranking(FINAL_NAME, ("q27c_",))
RESULTS[FINAL_NAME] |= {"train_labels": train_labels, "test_labels": test_labels, "t2_judged_oof": judged, "t2_oof_e2e": e2e, "t2_e2e_detail": detail}

t1_delta = {l: t1_A[l]["mean"] - BASE["t1_oof_A"][l]["mean"] for l in LANGUAGES}
t2_delta = {l: e2e[l]["macro_f1"] - RESULTS["final_t2"]["t2_oof_e2e"][l]["macro_f1"] for l in LANGUAGES}
avg, ci95 = t2_avg_delta(RESULTS[FINAL_NAME], RESULTS["final_t2"])
swapped = float(np.mean([len(set(test_rank[k][:TOP_K]) - set(BASE["test_rank"][k][:TOP_K])) for k in test_keys]))
rule = VALIDATION[f"{FINAL_NAME}_rule"] = {"base": "final_t2", "ranking": REL27_META, "t1_delta": t1_delta, "t1_avg_ci95": ci95_t1_avg(per_A, BASE["per_claim_A"]),
                                         "t2_delta": t2_delta, "t2_avg_delta": avg, "t2_avg_ci95": ci95, "max_t2_drop": REL27_FINAL_MAX_T2_DROP, "new_docs_per_test_claim": swapped,
                                         "accepted": bool(avg >= -REL27_FINAL_MAX_T2_DROP)}
print(f"MÔ TẢ {FINAL_NAME}: trung bình {swapped:.2f} bài mới trong top 10 của mỗi claim test", flush=True)
print(f"QUY TẮC {FINAL_NAME.upper()}: {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'} (thứ hạng {REL27_META['name']}; T1 OOF " + " / ".join(f"{t1_A[l]['mean']:.4f}" for l in LANGUAGES)
      + ", Δ T1 so với final_t2 " + " / ".join(f"{t1_delta[l]:+.4f}" for l in LANGUAGES) + "; T2 e2e " + " / ".join(f"{e2e[l]['macro_f1']:.4f}" for l in LANGUAGES)
      + f", Δ T2 TB {avg:+.4f}, CI 95% [{ci95[0]:+.4f}, {ci95[1]:+.4f}], cần ≥ −{REL27_FINAL_MAX_T2_DROP})", flush=True)
if EXPORT_EXPERIMENTS != "all":
    EXPORT_EXPERIMENTS = [*EXPORT_EXPERIMENTS, FINAL_NAME]
