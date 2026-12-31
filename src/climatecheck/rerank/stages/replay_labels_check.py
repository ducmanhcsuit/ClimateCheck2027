# Sau stage task2: T2 của các thí nghiệm đọc lại phải trùng lượt trước. Rồi chấm NLI cho cặp top 10 test của thứ hạng mới chưa có điểm, như stage task2 làm với mọi thí nghiệm.
_gap = max(abs(RESULTS[n]["t2_oof_e2e"][l]["macro_f1"] - REPLAY_MANIFEST["experiments"][n]["t2_oof_e2e"][l]["macro_f1"]) for n in RUN_EXPERIMENTS for l in LANGUAGES)
VALIDATION["experiments_replay"] = {"source": REPLAY_MANIFEST["run_id"], "t2_max_gap": _gap}
print(f"T2 e2e so với lượt trước: lệch tối đa {_gap:.5f}", flush=True)
if _gap > .001:
    raise ValueError("T2 của các thí nghiệm đọc lại khác lượt trước.")
for verifier, scorer_fn in (("nli0", add_nli0), ("nliFT", add_nliFT)):
    extra = {k: todo for k in test_keys if (todo := sorted(i for i in map(id_to_row.get, REL27_RANKING[k][:TOP_K]) if (k, i) not in SCORES[f"{verifier}_full_N"]))}
    print(f"{verifier}: chấm thêm {sum(map(len, extra.values()))} cặp top 10 test của thứ hạng mới", flush=True)
    if extra:
        scorer_fn([extra], suffix="_final")
