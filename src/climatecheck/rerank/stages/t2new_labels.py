# Gán lại nhãn cho đúng thứ hạng của final_full bằng các điểm mới. Mọi thứ khác của stack (feature nền, fold, siêu tham số) dùng nguyên của stage task2.
if T2NEW_ANCHOR:
    old = RESULTS["final_full"]
    got = {f"T1 {l}": old["t1_oof_A"][l]["mean"] for l in LANGUAGES} | {f"T2 {l}": old["t2_oof_e2e"][l]["macro_f1"] for l in LANGUAGES}
    same = all(abs(got[k] - v) <= .002 for k, v in T2NEW_ANCHOR.items())
    VALIDATION["final_full_anchor"] = {"expected": T2NEW_ANCHOR, "got": got, "same": same}
    print("QUY TẮC HỢP LỆ, mốc final_full:", "KHỚP phiên F" if same else "LỆCH phiên F: KHÔNG dùng kết quả này", {k: round(v, 4) for k, v in got.items()}, flush=True)

for column, rows in T2NEW_ROWS.items():
    by_pair = {((lang, q), id_to_row[d]): p for (lang, q, d), p in rows.items() if d in id_to_row}
    for j, tag in enumerate("SRN"):
        SCORES[f"{column}_{tag}"] = {pair: p[j] for pair, p in by_pair.items()}
    absent = sum(pair not in by_pair for pair in JUDGED_PAIRS)
    if absent:
        raise ValueError(f"Điểm {column} thiếu {absent} cặp train có annotation.")

one_labeler_matrix = stack_matrix


def stack_matrix(pairs, ranks, llm=()):
    """Như stage task2, nhưng nhận nhiều bộ điểm: thêm 5 cột cho mỗi bộ sau bộ đầu."""
    if isinstance(llm, str):
        return one_labeler_matrix(pairs, ranks, llm)
    cols = [one_labeler_matrix(pairs, ranks, llm[0])]
    for prefix in llm[1:]:
        p = np.asarray([[SCORES[f"{prefix}{t}"][pair] for t in "SRN"] for pair in pairs])
        cols.append(np.column_stack([p, np.log(p[:, 0] + 1e-6) - np.log(p[:, 1] + 1e-6), 1 - p[:, 2]]))
    return np.hstack(cols)


def label_ranking(source, llm):
    """(nhãn train OOF, nhãn test, chỉ số trên cặp có annotation, T2 e2e, chi tiết để bootstrap) cho thứ hạng của `source`."""
    result = RESULTS[source]
    train_labels, test_labels, judged = run_stack(result, llm=llm)
    e2e, detail = {}, {}
    for lang in LANGUAGES:
        claim, y, _ = result["t2_e2e_detail"][lang]
        pairs = [(k, i) for k in by_lang(train_keys, lang) for i in sorted(judgments[k])]
        top = {k: set(result["train_rank"][k][:TOP_K]) for k in by_lang(train_keys, lang)}
        pred = np.asarray([LABELS.index(train_labels[k, i]) if i in top[k] else 2 for k, i in pairs])
        e2e[lang], detail[lang] = f1_metrics(y, pred) | {"n_pairs": len(pairs)}, (claim, y, pred)
    return train_labels, test_labels, judged, e2e, detail


# Kiểm tra đường tính: với đúng điểm cũ (q9c) phải ra lại y nguyên final_full của stage task2.
again = label_ranking("final_full", ("llm3_",))
REPLAY = {part: sum(new[p] != RESULTS["final_full"][part][p] for p in new) for part, new in (("train_labels", again[0]), ("test_labels", again[1]))}
print("QUY TẮC HỢP LỆ, tính lại final_full bằng điểm cũ:", "TRÙNG mọi nhãn" if not any(REPLAY.values()) else f"LỆCH {REPLAY} nhãn: KHÔNG dùng kết quả này", flush=True)

VALIDATION["t2new"] = {"sha256": T2NEW_SHA, "labelers": T2NEW_LABELERS, "replay_changed_labels": REPLAY, "missing_test_pairs": {}}
for name, columns in T2NEW_LABELERS.items():
    base = RESULTS["final_full"]
    absent = sorted({(*k, int(doc_ids[i])) for k, order in base["test_rank"].items() for i in order[:TOP_K] for c in columns if (k, i) not in SCORES[f"{c}_S"]})
    VALIDATION["t2new"]["missing_test_pairs"][name] = len(absent)
    if absent:  # như t2_q9: không làm hỏng cả lượt, ghi danh sách cần chấm thêm
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / f"{name}_missing-{RUN_ID}.json").write_text(json.dumps(absent), encoding="utf-8")
        print(f"QUY TẮC {name.upper()}: KHÔNG TÍNH ĐƯỢC, thiếu điểm của {len(absent)} cặp test (submissions/{name}_missing-{RUN_ID}.json)", flush=True)
        continue
    train_labels, test_labels, judged, e2e, detail = label_ranking("final_full", tuple(f"{c}_" for c in columns))
    EXPERIMENTS[name] = EXPERIMENTS["final_full"] | {"t2": "stack:" + "+".join(columns), "base": "final_full"}
    RESULTS[name] = base | {"spec": EXPERIMENTS[name], "train_labels": train_labels, "test_labels": test_labels, "t2_judged_oof": judged, "t2_oof_e2e": e2e,
                            "t2_e2e_detail": detail, "vs_base": None, "t2_comparisons": None}
    rng_new = np.random.default_rng(SEED)
    RESULTS[name]["t2_vs_base"] = {lang: t2_bootstrap(name, "final_full", lang, rng_new) for lang in LANGUAGES}
    delta = {lang: e2e[lang]["macro_f1"] - base["t2_oof_e2e"][lang]["macro_f1"] for lang in LANGUAGES}
    avg, ci95 = t2_avg_delta(RESULTS[name], base)
    changed = sum(test_labels[p] != base["test_labels"][p] for p in test_labels)
    found = VALIDATION["t2new"][name] = {"base": "final_full", "t2_delta": delta, "avg_delta": avg, "avg_ci95": ci95, "max_drop": T2NEW_MAX_DROP,
                                         "test_labels_changed": changed, "test_labels": len(test_labels)}
    text = (f"Δ T2 e2e so với final_full, cùng thứ hạng: " + " · ".join(f"{l.upper()} {r['delta']:+.4f} CI95 [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
            for l, r in RESULTS[name]["t2_vs_base"].items()) + f" · TB {avg:+.4f} CI95 [{ci95[0]:+.4f}, {ci95[1]:+.4f}]; đổi {changed}/{len(test_labels)} nhãn test")
    if name == next(iter(T2NEW_LABELERS)):
        found["accepted"] = bool(ci95[0] > 0 and min(delta.values()) >= -T2NEW_MAX_DROP)
        print(f"QUY TẮC {name.upper()}: {'ĐẠT' if found['accepted'] else 'KHÔNG ĐẠT'} → {name if found['accepted'] else 'giữ final_full'} ({text}; cần cận dưới TB > 0 "
              f"và không ngôn ngữ nào giảm quá {T2NEW_MAX_DROP})", flush=True)
    else:
        print(f"MÔ TẢ {name}: {text}", flush=True)
    if EXPORT_EXPERIMENTS != "all":
        EXPORT_EXPERIMENTS = [*EXPORT_EXPERIMENTS, name]
