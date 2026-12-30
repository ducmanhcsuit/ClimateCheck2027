# MiniLM gốc (không tinh chỉnh) chấm cả pool trên bản dịch của mô hình mở, rồi thêm 4 cột như nhóm bản dịch thứ hai.
VIEW_TEXT["open"], OPEN_INFO = {}, {}
for lang in LANGUAGES:
    path = Path(OPEN_MT_FILES.get(lang) or DATA_DIR / f"claims_{lang}_open.json")
    found = json.loads(path.read_text(encoding="utf-8"))
    VIEW_TEXT["open"] |= second_translation(found, lang)
    OPEN_INFO[lang] = {k: v for k, v in found.items() if k != "texts"} | {"file_sha256": file_hash(path)}
if set(VIEW_TEXT["open"]) != set(CLAIM_ORDER):
    raise ValueError("Bản dịch mở phải có đủ mọi claim.")
SCORES.update(run_layers("minilm_open", "rank_en", [model_ids["rank_en"], RANK_LENGTH, text_sig("open"), "ce-v1"],
                         POOL_LAYERS, ce_scorer("open"), ["minilm_open"], MINI_BATCH))
if set(SCORES["minilm_open"]) != {(k, i) for k in CLAIM_ORDER for i in POOL[k]}:
    raise ValueError("minilm_open: điểm không phủ đúng pool")
add_scored("minilm_open", "open")
FEATURES = pd.DataFrame(frame)
OPEN_ALONE = {c: t1_report(train_keys, {k: order_by(k, c, POOL[k]) for k in train_keys}) for c in ("minilm_en", "minilm_open", "minilm_mt2de")}
VALIDATION["open_mt"] = {"translation": OPEN_INFO, "t1_alone": {c: {l: round(m["mean"], 4) for l, m in r[0].items() if m} for c, r in OPEN_ALONE.items()},
                         "same_text_as_mt2": {l: sum(VIEW_TEXT["open"][k] == (VIEW_TEXT["mt2"] if l == "ar" else VIEW_TEXT["mt2de"])[k] for k in CLAIM_ORDER if k[0] == l) for l in LANGUAGES}}
print("T1 của MiniLM đứng riêng theo bản dịch (NLLB, mở, Claude):", json.dumps(VALIDATION["open_mt"]["t1_alone"]), flush=True)
