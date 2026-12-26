# Chấm bản đủ: top REL_POOL của cascade học được. Thứ hạng train là OOF và test là trung bình 5 fold, nên tập được chấm không lộ nhãn.
if not STAGE1:
    raise ValueError("llm_rel cần STAGE1.")
REL_PAIRS = {k: STAGE1_RANK[k][:REL_POOL] for k in CLAIM_ORDER}
VALIDATION["llm_rel"] = {"model": REL_SIG[0], "quant": T2S_QUANT, "pool": REL_POOL, "prompt": REL_PROMPT, "gate": REL_GATE_RESULT,
                         "pairs": sum(map(len, REL_PAIRS.values()))}
SCORES.update(run_layers("llm_rel", "llm_t2s", REL_SIG, [REL_PAIRS], rel_batch, REL_COLUMNS, T2S_BATCH))
VALIDATION["llm_rel"]["low_mass_pairs"] = sum(v < .9 for v in SCORES["llmrel_mass"].values())
# Chẩn đoán, không dùng để chọn: T1 (train) khi chỉ xếp lại top 30 bằng một tín hiệu.
VALIDATION["llm_rel"]["t1_alone"] = {
    name: {lang: round(t1_report(by_lang(train_keys, lang), {k: order_by(k, name, REL_PAIRS[k]) for k in by_lang(train_keys, lang)})[0][lang]["mean"], 4)
           for lang in LANGUAGES} for name in ("llmrel_exp", "qwen4_orig")}
print("llm_rel, T1 khi đứng riêng trên top 30:", json.dumps(VALIDATION["llm_rel"]["t1_alone"]), "· cặp có tổng xác suất chữ số < 0.9:",
      VALIDATION["llm_rel"]["low_mass_pairs"], flush=True)
