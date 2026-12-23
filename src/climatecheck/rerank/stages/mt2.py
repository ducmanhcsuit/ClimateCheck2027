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
