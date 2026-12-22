%%cc_stage 10_experiments
# Tầng CPU: mỗi thí nghiệm cho thứ hạng OOF trên train (5-fold theo claim_id) và thứ hạng test.
# Không có tham số nào được chọn theo test hay Codabench.
LABEL_OF = {"A": FEATURES["y_A"].to_numpy(),
            "SR": (FEATURES["y_A"].to_numpy() == 2).astype("int8"),
            "B": (FEATURES["y_A"].to_numpy() > 0).astype("int8")}
GIDS = FEATURES["gid"].to_numpy()
ROW_IDX = FEATURES["idx"].to_numpy()
FOLDS_ARR = FEATURES["fold"].to_numpy()
IS_TEST = FEATURES["is_test"].to_numpy()


def columns_for(spec):
    cols = []
    for item in spec["features"]:
        if item in FEATURE_GROUPS:
            cols += FEATURE_GROUPS[item]
        elif item in FEATURES.columns:
            cols.append(item)
        else:
            raise ValueError(f"Không có nhóm/cột feature {item!r} (scorer chưa được tính?)")
    cols = list(dict.fromkeys(c for c in cols if c not in spec.get("drop", [])))
    return [c for c in cols if FEATURES[c].notna().any()]


def to_rankings(scores, mask):
    """scores theo dòng -> {claim key: danh sách chỉ số abstract, điểm giảm dần, hòa thì theo doc_id}."""
    out = {}
    sel = np.flatnonzero(mask)
    order = np.lexsort((np.asarray([doc_ids[i] for i in ROW_IDX[sel]]), -scores[sel], GIDS[sel]))
    for j in sel[order]:
        out.setdefault(CLAIM_ORDER[GIDS[j]], []).append(int(ROW_IDX[j]))
    return out


def group_sizes(mask):
    _, counts = np.unique(GIDS[mask], return_counts=True)  # GIDS tăng dần nên thứ tự nhóm giữ nguyên
    return counts


def fit_lgbm(X, y, train_mask, valid_mask):
    params = dict(LGBM_PARAMS, seed=SEED, deterministic=True, num_threads=4)
    if y.max() <= 1:
        params["label_gain"] = [0, 1]
    data = lgb.Dataset(X[train_mask], y[train_mask], group=group_sizes(train_mask), free_raw_data=False)
    valid = lgb.Dataset(X[valid_mask], y[valid_mask], group=group_sizes(valid_mask), reference=data)
    return lgb.train(params, data, LGBM_ROUNDS, valid_sets=[valid],
                     callbacks=[lgb.early_stopping(LGBM_EARLY_STOP, verbose=False), lgb.log_evaluation(0)])


def logreg_matrix(X, train_mask):
    """Điền NaN bằng trung vị fold train, thêm cột chỉ báo thiếu, chuẩn hóa theo fold train."""
    missing = np.isnan(X)
    fill = np.nanmedian(np.where(missing[train_mask], np.nan, X[train_mask]), axis=0)
    fill = np.nan_to_num(fill)
    Z = np.where(missing, fill, X)
    mu, sd = Z[train_mask].mean(0), Z[train_mask].std(0)
    sd[sd == 0] = 1
    flags = missing[:, missing.any(0)].astype("float32")
    return np.hstack([(Z - mu) / sd, flags])


def run_learned(name, spec):
    cols = columns_for(spec)
    X = FEATURES[cols].to_numpy(dtype="float32")
    y = LABEL_OF[spec.get("label", "A")]
    oof = np.zeros(len(FEATURES), dtype="float64")
    test = np.zeros(len(FEATURES), dtype="float64")
    importance, rounds = np.zeros(len(cols)), []
    for f in range(N_FOLDS):
        held = FOLDS_ARR == f
        inner = FOLDS_ARR == (f + 1) % N_FOLDS  # fold dùng early stopping, không trùng fold đang dự đoán
        fit = (~IS_TEST) & ~held & ~inner
        if spec["ranker"] == "lgbm":
            model = fit_lgbm(X, y, fit, inner)
            rounds.append(model.best_iteration)
            importance += model.feature_importance("gain")
            oof[held] = model.predict(X[held], num_iteration=model.best_iteration)
            test[IS_TEST] += model.predict(X[IS_TEST], num_iteration=model.best_iteration) / N_FOLDS
        else:
            fit = (~IS_TEST) & ~held  # logistic regression không cần early stopping
            Z = logreg_matrix(X, fit)
            target = (y == y.max()).astype(int)
            model = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=SEED)
            model.fit(Z[fit], target[fit])
            oof[held] = model.decision_function(Z[held])
            test[IS_TEST] += model.decision_function(Z[IS_TEST]) / N_FOLDS
            importance += np.abs(model.coef_[0][:len(cols)])
    scores = np.where(IS_TEST, test, oof)
    info = {"n_features": len(cols), "features": cols,
            "importance_top20": dict(sorted(zip(cols, (importance / N_FOLDS).round(3).tolist()), key=lambda t: -t[1])[:20])}
    if rounds:
        info["best_iterations"] = rounds
    return to_rankings(scores, ~IS_TEST), to_rankings(scores, IS_TEST), info


def run_rrf(name, spec):
    weight = spec.get("qwen_weight", 0)
    ranks = {}
    for k in CLAIM_ORDER:
        base = rrf_rank(k, spec["rrf"])
        if weight:
            head = base[:QWEN_POOL]
            scored = set(order_by(k, "qwen4_orig"))
            qwen_order = [i for i in order_by(k, "qwen4_orig") if i in set(head)]
            base = rrf([(1 - weight, head), (weight, qwen_order)], k=20) + base[len(head):]
            if len(scored & set(head)) < len(head) * 0.5:
                VALIDATION.setdefault("warnings", []).append(f"{name}: Qwen chỉ chấm <50% top {QWEN_POOL} của {k}")
        ranks[k] = base
    return ({k: ranks[k] for k in train_keys}, {k: ranks[k] for k in test_keys},
            {"rrf": spec["rrf"], "qwen_weight": weight})


def paired_bootstrap(per_a, per_b, lang, rng):
    keys = sorted(k for k in per_a if k in per_b and k[0] == lang)
    if not keys:
        return None
    diff = np.asarray([per_a[k]["mean"] - per_b[k]["mean"] for k in keys])
    samples = diff[rng.integers(0, len(diff), size=(BOOTSTRAP_SAMPLES, len(diff)))].mean(1)
    lo, hi = np.percentile(samples, [5, 95])
    return {"delta": float(diff.mean()), "ci90": [float(lo), float(hi)], "n": len(keys), "better": bool(lo > 0)}


RESULTS = {}
for name in RUN_EXPERIMENTS:
    spec = EXPERIMENTS[name]
    started = time.perf_counter()
    train_rank, test_rank, info = (run_rrf if spec["ranker"] == "rrf" else run_learned)(name, spec)
    if set(train_rank) != set(train_keys) or set(test_rank) != set(test_keys):
        raise ValueError(f"{name}: thiếu claim trong thứ hạng")
    t1_A, per_A = t1_report(train_keys, train_rank, "A")
    t1_B, _ = t1_report(train_keys, train_rank, "B")
    RESULTS[name] = {"spec": spec, "info": info, "train_rank": train_rank, "test_rank": test_rank,
                     "t1_oof_A": t1_A, "t1_oof_B": t1_B, "per_claim_A": per_A,
                     "seconds": round(time.perf_counter() - started, 1)}
    print(f"{name:<14} OOF T1(A) " + " ".join(f"{l}={m['mean']:.4f}" for l, m in t1_A.items() if m)
          + " · T1(B) " + " ".join(f"{l}={m['mean']:.4f}" for l, m in t1_B.items() if m), flush=True)

rng = np.random.default_rng(SEED)
for name, result in RESULTS.items():
    result["vs_reference"] = {lang: paired_bootstrap(result["per_claim_A"], RESULTS[REFERENCE]["per_claim_A"], lang, rng)
                              for lang in LANGUAGES} if name != REFERENCE else None
