# ---------- v5.3: feature từ bản dịch thứ hai của claim Ả Rập ----------
# Pool và mọi feature cũ giữ nguyên, chỉ THÊM: MiniLM, hạng/điểm BM25 và e5, vị trí RRF trong pool, số nhánh có cặp trong top 50, và
# prior kNN, đều tính lại bằng bản dịch này. Claim DE không có bản dịch thứ hai nên các cột MiniLM và nhánh lặp lại giá trị cũ.
# Đúng cấu hình "thêm, feature rẻ" đã đo trên pool A (docs/research/2026-12-22/04_dich_lai_ar.md). Không dùng nhãn, trừ prior (theo fold).
MT2_FEATURES = {}  # tên cột -> mảng theo thứ tự [(claim, abstract) cho claim trong CLAIM_ORDER, abstract trong POOL]


def mt2_views(key):
    """Trọng số RRF như branch_views, với bản dịch thứ hai thay cho bản dịch chính."""
    full, rare = MT2_BRANCHES["bm25"][key][0], MT2_BRANCHES["bm25rare"][key][0]
    lexical = [(POOL_WEIGHTS["bm25"], full), (POOL_WEIGHTS["bm25rare"], rare)] if rare else [(POOL_WEIGHTS["bm25"] + POOL_WEIGHTS["bm25rare"], full)]
    return [(POOL_WEIGHTS["dense_orig"], BRANCHES["dense_orig"][key][0]), *lexical, (POOL_WEIGHTS["dense"], MT2_BRANCHES["dense"][key][0])]


def mt2_columns():
    found = defaultdict(list)
    for k in CLAIM_ORDER:
        score = defaultdict(float)
        for weight, ranking in mt2_views(k):
            for rank, i in enumerate(ranking, start=1):
                score[i] += weight / (RRF_K + rank)
        position = {i: r for r, i in enumerate(sorted(POOL[k], key=lambda i: (-score[i], doc_ids[i])), start=1)}
        found["mt2_pool_rrf"] += [score[i] for i in POOL[k]]
        found["mt2_pool_rank"] += [np.log1p(position[i]) for i in POOL[k]]
        top50 = [set(b[k][0][:50]) for b in (*MT2_BRANCHES.values(), BRANCHES["dense_orig"])]
        found["mt2_n_top50"] += [sum(i in top for top in top50) for i in POOL[k]]
        for name, branch in MT2_BRANCHES.items():
            rank_of, score_of = {i: r for r, i in enumerate(branch[k][0], start=1)}, dict(zip(*branch[k]))
            found[f"mt2_rank_{name}"] += [np.log1p(rank_of.get(i, np.nan)) for i in POOL[k]]
            found[f"mt2_score_{name}"] += [score_of.get(i, np.nan) for i in POOL[k]]
    return {c: np.asarray(v, dtype="float32") for c, v in found.items()}


if MT2_NEEDED:
    SCORES.update(run_layers("minilm_mt2", "rank_en", [model_ids["rank_en"], RANK_LENGTH, text_sig("mt2"), "ce-v1"],
                             [{k: pools[k] for k in MT2_KEYS} for pools in POOL_LAYERS], ce_scorer("mt2"), ["minilm_mt2"], MINI_BATCH))
    SCORES["minilm_mt2"].update({(k, i): SCORES["minilm_en"][k, i] for k in CLAIM_ORDER if k[0] != "ar" for i in POOL[k]})
    MT2_FEATURES = mt2_columns()
    PRIOR_MT2 = PriorIndex(PRIOR_KNN, VIEW_TEXT["mt2"])
    arabic = by_lang(train_keys, "ar")
    VALIDATION["mt2_branch_recall_ar"] = {
        name: {label: {cut: round(recall_at(arabic, {k: found[k][0] for k in arabic}, cut), 4) for cut in (50, 100, 600)}
               for label, found in ((VIEWS[0], BRANCHES[f"{name}_{VIEWS[0]}"]), ("mt2", MT2_BRANCHES[name]))} for name in MT2_BRANCHES}
    print("Recall AR (train) của nhánh theo bản dịch:", json.dumps(VALIDATION["mt2_branch_recall_ar"]))


# ---------- v5.5: nhóm "mt2_full" = reranker và NLI trên bản dịch AR thứ hai ----------
# Mô hình tinh chỉnh dùng lại nguyên trọng số (học trên claim gốc và bản NLLB), không học lại; điểm vẫn theo fold: claim train dùng model
# ngoài fold của nó, claim test lấy trung bình 5 fold. Claim DE không có bản dịch thứ hai nên lặp lại điểm cũ: BGE và NLI trên bản NLLB,
# Qwen3-Reranker trên claim gốc (Qwen chưa từng chấm bản dịch DE). Cột chỉ có giá trị ở tập ELIGIBLE, cùng quy tắc cho train và test.
MT2_FULL_NLI = [f"{scorer}_mt2" for scorer in ("nli0", "nliFT")]


def add_mt2_full():
    texts, sig = VIEW_TEXT["mt2"], text_sig("mt2")
    tag = f"_mt2-{sig[:12]}"  # chữ ký của scorer OOF không chứa văn bản claim, nên tên shard phải mang mã băm của bản dịch
    pairs = {name: {k: eligible(k, depth) for k in CLAIM_ORDER}
             for name, depth in (("bge", MT2_BGE_POOL), ("nli", MT2_NLI_POOL), ("qwen", MT2_QWEN_POOL))}
    arabic = {name: {k: items[k] for k in MT2_KEYS} for name, items in pairs.items()}
    nli_mt2 = partial(nli_batch, texts=texts)
    untrained = {n: [f for f in range(N_FOLDS) if not (FT_DIR / f"{n}-{state_sig(n)[:32]}-fold{f}.pt").is_file()] for n in ("bgeft", "nliFT")}
    if any(untrained.values()):
        print(f"CẢNH BÁO: cache thiếu trọng số tinh chỉnh của các fold {untrained}; fold nào còn cặp chưa chấm sẽ phải học lại.", flush=True)
    found = {"bge0_mt2": run_layers("bge0_mt2", "rank", [model_ids["rank"], RANK_LENGTH, sig, "ce-v1"], [arabic["bge"]],
                                    ce_scorer("mt2"), ["score"], RANK_BATCH)["score"],
             "bgeft_mt2": oof_layers("bgeft", [arabic["bge"]], ce_scorer("mt2"), ["score"], RANK_BATCH, suffix=tag)["score"],
             "qwen4_mt2": run_layers("qwen4_mt2", "qwen", [model_ids["qwen"], QWEN_LENGTH, QWEN_INSTRUCTION, sig, "yesno-v1"], [arabic["qwen"]],
                                     qwen_scorer(texts), ["score"], QWEN_BATCH)["score"]}
    nli0 = run_layers("nli0_mt2", "nli", [model_ids["nli"], NLI_LENGTH, sig, "full+window-v1"], [arabic["nli"]], nli_mt2, NLI_COLUMNS, NLI_BATCH)
    nliFT = oof_layers("nliFT", [arabic["nli"]], nli_mt2, NLI_COLUMNS, NLI_BATCH, suffix=tag)
    source = {"bge0_mt2": ("bge0_en", "bge"), "bgeft_mt2": ("bgeft_en", "bge"), "qwen4_mt2": ("qwen4_orig", "qwen")}
    for scorer, values in (("nli0", nli0), ("nliFT", nliFT)):
        found |= {f"{scorer}_mt2_{c}": values[c] for c in NLI_COLUMNS}
        source |= {f"{scorer}_mt2_{c}": (f"{scorer}_{c}", "nli") for c in NLI_COLUMNS}
    for column, (old, name) in source.items():
        copied = {(k, i): SCORES[old][k, i] for k in CLAIM_ORDER if k[0] != "ar" for i in pairs[name][k]}
        SCORES[column] = found[column] | copied
        if set(SCORES[column]) != {(k, i) for k, items in pairs[name].items() for i in items}:
            raise ValueError(f"{column}: điểm không phủ đúng tập cặp được chọn")
    ELIGIBLE.update({"bge0_mt2": pairs["bge"], "bgeft_mt2": pairs["bge"], "qwen4_mt2": pairs["qwen"]} | {name: pairs["nli"] for name in MT2_FULL_NLI})
    VALIDATION["mt2_full"] = {"pairs_ar": {n: sum(map(len, v.values())) for n, v in arabic.items()}, "folds_without_state": untrained,
                              "depths": {"bge": MT2_BGE_POOL, "nli": MT2_NLI_POOL, "qwen": MT2_QWEN_POOL}}
    # Chẩn đoán, không dùng để chọn: T1 AR (train, OOF) khi chỉ xếp lại tập được chọn bằng một scorer, bản dịch mới so với cột cũ.
    keys = by_lang(train_keys, "ar")
    VALIDATION["mt2_full"]["t1_ar_alone"] = {
        column: {label: round(t1_report(keys, {k: order_by(k, c, pairs[name][k]) for k in keys})[0]["ar"]["mean"], 4)
                 for label, c in (("cũ", source[column][0]), ("mt2", column))}
        for column, name in (("bge0_mt2", "bge"), ("bgeft_mt2", "bge"), ("qwen4_mt2", "qwen"))}
    print("mt2_full, số cặp AR:", json.dumps(VALIDATION["mt2_full"]["pairs_ar"]), "· T1 AR khi scorer đứng riêng:",
          json.dumps(VALIDATION["mt2_full"]["t1_ar_alone"], ensure_ascii=False), flush=True)


if MT2_FULL_NEEDED:
    add_mt2_full()
