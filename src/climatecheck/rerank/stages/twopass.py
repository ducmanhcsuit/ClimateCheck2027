# ---------- v5.4: rerank hai lượt ----------
# Lượt một là một thí nghiệm "ens". Lượt hai học lại các thành viên với feature đo độ giống (cosine giữa hai abstract) của mỗi ứng viên
# với các abstract đứng đầu lượt một. Vì lượt một học từ nhãn, feature này phụ thuộc fold: khi đánh giá fold f, điểm lượt một của
# dòng thuộc fold g != f lấy từ mô hình không học trên f và g; dòng fold f và dòng test lấy từ mô hình ngoài fold f của lượt một.
PASS2_RAW = [f"p2_{stat}_top{k}" for k in PASS2_TOPS for stat in ("max", "mean")] + ["p2_knn_pool", "p2_centrality"]
PASS2_COLUMNS = PASS2_RAW + [f"{c}__z" for c in PASS2_RAW]
PASS1_MEMBERS = {m for n in RUN_EXPERIMENTS if EXPERIMENTS[n].get("pass1") for m in EXPERIMENTS[EXPERIMENTS[n]["pass1"]]["members"]}
FOLD_SCORES = {}  # thành viên lượt một -> (fold ngoài x dòng): điểm của mô hình ngoài fold đó ở dòng fold đó và dòng test, còn lại NaN
PASS2_CACHE = {}  # tên lượt một -> (fold ngoài x dòng x cột)


def pass1_scores(ens):
    """(fold ngoài x dòng): điểm lượt một dùng khi đánh giá từng fold. Mô hình của cặp fold (a, b) dùng chung cho hai chiều."""
    members = EXPERIMENTS[ens]["members"]
    table = {m: FOLD_SCORES[m].copy() for m in members}
    base = {m: FEATURES[columns_for(EXPERIMENTS[m])].to_numpy(dtype="float32") for m in members}
    for a in range(N_FOLDS):
        for b in range(a + 1, N_FOLDS):
            in_a, in_b = FOLDS_ARR == a, FOLDS_ARR == b  # dòng test có fold -1
            fit = (~IS_TEST) & ~in_a & ~in_b
            for m in members:
                spec = EXPERIMENTS[m]
                X = np.hstack([base[m], *(prior_matrix((a, b), g) for g in PRIOR_INDEX if g in spec["features"])])
                y = LABEL_OF[spec.get("label", "A")]
                if spec["ranker"] == "lgbm":
                    pred = np.zeros(len(X))
                    for seed in range(SEED, SEED + PASS1_SEEDS):
                        params = dict(LGBM_PARAMS, seed=seed, deterministic=True, num_threads=4) | ({"label_gain": [0, 1]} if y.max() <= 1 else {})
                        model = lgb.train(params, lgb.Dataset(X[fit], y[fit], group=group_sizes(fit)), PASS1_ROUNDS)
                        pred += claim_pct(model.predict(X)) / PASS1_SEEDS
                else:
                    Z = logreg_matrix(X, fit)
                    model = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=SEED)
                    pred = model.fit(Z[fit], (y == y.max()).astype(int)[fit]).decision_function(Z)
                table[m][a, in_b], table[m][b, in_a] = pred[in_b], pred[in_a]
            for index in PRIOR_INDEX.values():
                index._columns.pop((a, b), None)
    if any(np.isnan(t).any() for t in table.values()):
        raise ValueError(f"{ens}: thiếu điểm lượt một ở một số dòng")
    return np.stack([sum(claim_pct(table[m][f]) for m in members) / len(members) for f in range(N_FOLDS)])


def pass2_vectors():
    """(vector của các abstract có trong pool, vị trí của từng dòng feature trong đó)."""
    rows, position = np.unique(ROW_IDX, return_inverse=True)
    if PASS2_META["n"] != len(doc_ids):
        raise ValueError("Số vector khác số abstract trong corpus.")
    block = PASS2_META["block"]
    return np.concatenate([np.load(PASS2_DIR / f"{s}.npy", mmap_mode="r")[rows[(rows >= s) & (rows < s + block)] - s]
                           for s in range(0, len(doc_ids), block)]), position


def similarity_features(vectors, orders):
    """vectors: abstract của một claim; orders: thứ hạng lượt một theo từng fold ngoài. Trả về (fold x ứng viên x cột), z-score trong claim."""
    x = np.asarray(vectors, dtype="float32")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    cosine = x @ x.T
    np.fill_diagonal(cosine, np.nan)  # bỏ chính nó
    n = len(x)
    nearest = -np.sort(-np.nan_to_num(cosine, nan=-9), axis=1)[:, :min(PASS2_NEIGHBORS, n - 1)].mean(1)
    central = np.nansum(cosine, axis=1) / (n - 1)
    out = np.zeros((len(orders), n, len(PASS2_RAW)), dtype="float32")
    for f, order in enumerate(orders):
        for j, k in enumerate(PASS2_TOPS):
            top = cosine[:, order[:k]]
            out[f, :, 2 * j], out[f, :, 2 * j + 1] = np.nanmax(top, axis=1), np.nanmean(top, axis=1)
        out[f, :, -2], out[f, :, -1] = nearest, central
    return np.concatenate([out, (out - out.mean(1, keepdims=True)) / (out.std(1, keepdims=True) + 1e-6)], axis=2)


def pass2_features(ens):
    if ens in PASS2_CACHE:
        return PASS2_CACHE[ens]
    started = time.perf_counter()
    first = pass1_scores(ens)
    vectors, position = pass2_vectors()
    ids = np.asarray([doc_ids[i] for i in ROW_IDX])
    # Cùng quy tắc sắp với to_rankings: điểm giảm dần, hòa thì theo abstract_id.
    orders = np.stack([np.lexsort((ids, -first[f], GIDS)) for f in range(N_FOLDS)])
    out = np.zeros((N_FOLDS, len(FEATURES), len(PASS2_COLUMNS)), dtype="float32")
    edges = np.concatenate([[0], np.cumsum(group_sizes(np.ones(len(FEATURES), bool)))])
    for start, end in zip(edges[:-1], edges[1:]):
        out[:, start:end] = similarity_features(vectors[position[start:end]], orders[:, start:end] - start)
    if not np.isfinite(out).all():
        raise ValueError("Feature lượt hai không hữu hạn")
    # Chẩn đoán: T1 lượt một ở dòng học và dòng đánh giá. Lệch nhiều nghĩa là feature lượt hai có phân phối khác nhau lúc học và lúc dùng.
    quality = {"fit_rows": [], "held_rows": []}
    for f in range(N_FOLDS):
        ranks = to_rankings(first[f], ~IS_TEST)
        for part, keys in (("fit_rows", [k for k in train_keys if FOLD[k[1]] != f]), ("held_rows", [k for k in train_keys if FOLD[k[1]] == f])):
            quality[part].append(float(np.mean([m["mean"] for m in t1_report(keys, ranks)[1].values()])))
    VALIDATION.setdefault("twopass", {})[ens] = {"columns": PASS2_COLUMNS, "vectors": PASS2_META, "pass1_t1": quality, "rounds": PASS1_ROUNDS,
                                                 "seeds": PASS1_SEEDS, "seconds": round(time.perf_counter() - started, 1)}
    print(f"Lượt một {ens}: T1 dòng học {np.mean(quality['fit_rows']):.4f} · dòng đánh giá {np.mean(quality['held_rows']):.4f} "
          f"· {VALIDATION['twopass'][ens]['seconds']:.0f}s", flush=True)
    PASS2_CACHE[ens] = out
    return out
