# Tầng CPU: mỗi thí nghiệm cho thứ hạng OOF trên train (5-fold theo claim_id) và thứ hạng test.
# Không có tham số nào được chọn theo test hay Codabench.
LABEL_OF = {"A": FEATURES["y_A"].to_numpy(),
            "SR": (FEATURES["y_A"].to_numpy() == 2).astype("int8"),
            "B": (FEATURES["y_A"].to_numpy() > 0).astype("int8")}
GIDS = FEATURES["gid"].to_numpy()
ROW_IDX = FEATURES["idx"].to_numpy()
FOLDS_ARR = FEATURES["fold"].to_numpy()
IS_TEST = FEATURES["is_test"].to_numpy()


PRIOR_INDEX = {"prior": PRIOR} | ({"prior_mt2": PRIOR_MT2} if MT2_NEEDED else {}) | ({"prior_mt2de": PRIOR_MT2_DE} if MT2_DE_NEEDED else {})  # nhóm feature -> chỉ mục prior


def columns_for(spec):
    """Cột của bảng FEATURES (nhóm "prior" và "prior_mt2" được ghép riêng theo fold, xem prior_matrix)."""
    cols = []
    for item in spec["features"]:
        if item in PRIOR_INDEX:
            continue
        if item in FEATURE_GROUPS:
            cols += FEATURE_GROUPS[item]
        elif item in FEATURES.columns:
            cols.append(item)
        else:
            raise ValueError(f"Không có nhóm/cột feature {item!r} (scorer chưa được tính?)")
    absent = set(spec.get("drop", [])) - set(cols)
    if absent:
        raise ValueError(f"drop có cột không nằm trong features: {sorted(absent)}")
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


def fit_lgbm(X, y, train_mask, valid_mask, seed=SEED):
    params = dict(LGBM_PARAMS, seed=seed, deterministic=True, num_threads=4)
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


def prior_matrix(outer, group="prior"):
    """Feature prior cho model ngoài fold `outer`: chỉ dùng nhãn của các fold khác outer và khác fold của dòng."""
    found = PRIOR_INDEX[group].columns(row_keys, outer)
    return np.stack([found[c] for c in PriorIndex.COLUMNS], 1)


def claim_pct(values):
    return pd.Series(values).groupby(GIDS).rank(pct=True).to_numpy()


def run_learned(name, spec):
    cols = columns_for(spec)
    priors = [g for g in PRIOR_INDEX if g in spec["features"]]
    base = FEATURES[cols].to_numpy(dtype="float32")
    names = cols + [c + g.removeprefix("prior") for g in priors for c in PriorIndex.COLUMNS]
    second = pass2_features(spec["pass1"]) if spec.get("pass1") else None  # feature lượt hai, phụ thuộc fold như prior
    if second is not None:
        names = names + PASS2_COLUMNS
    keep = np.full((N_FOLDS, len(FEATURES)), np.nan) if name in PASS1_MEMBERS else None
    y = LABEL_OF[spec.get("label", "A")]
    seeds = [SEED + s for s in range(int(spec.get("seeds", 1)))]
    oof = np.zeros(len(FEATURES), dtype="float64")
    test = np.zeros(len(FEATURES), dtype="float64")
    importance, rounds = np.zeros(len(names)), []
    for f in range(N_FOLDS):
        X = np.hstack([base, *(prior_matrix(f, g) for g in priors)]) if priors else base
        if second is not None:
            X = np.hstack([X, second[f]])
        held = FOLDS_ARR == f
        inner = FOLDS_ARR == (f + 1) % N_FOLDS  # fold dùng early stopping, không trùng fold đang dự đoán
        fit = (~IS_TEST) & ~held & ~inner
        if keep is not None:
            keep[f, held | IS_TEST] = 0
        if spec["ranker"] == "lgbm":
            for seed in seeds:
                model = fit_lgbm(X, y, fit, inner, seed)
                rounds.append(model.best_iteration)
                importance += model.feature_importance("gain") / len(seeds)
                pred = model.predict(X, num_iteration=model.best_iteration)
                if len(seeds) > 1:  # nhiều seed: trung bình hạng phần trăm trong claim (thang giống nhau)
                    pred = claim_pct(pred)
                oof[held] += pred[held] / len(seeds)
                test[IS_TEST] += pred[IS_TEST] / (N_FOLDS * len(seeds))
                if keep is not None:
                    keep[f, held | IS_TEST] += pred[held | IS_TEST] / len(seeds)
        else:
            fit = (~IS_TEST) & ~held  # logistic regression không cần early stopping
            Z = logreg_matrix(X, fit)
            target = (y == y.max()).astype(int)
            model = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=SEED)
            model.fit(Z[fit], target[fit])
            oof[held] = model.decision_function(Z[held])
            test[IS_TEST] += model.decision_function(Z[IS_TEST]) / N_FOLDS
            if keep is not None:
                keep[f, held | IS_TEST] = model.decision_function(Z[held | IS_TEST])
            importance += np.abs(model.coef_[0][:len(names)])
    if keep is not None:
        FOLD_SCORES[name] = keep
    scores = np.where(IS_TEST, test, oof)
    info = {"n_features": len(names), "features": names, "seeds": seeds,
            "importance_top20": dict(sorted(zip(names, (importance / N_FOLDS).round(3).tolist()), key=lambda t: -t[1])[:20])}
    if rounds:
        info["best_iterations"] = rounds
    info["row_scores"] = scores
    return to_rankings(scores, ~IS_TEST), to_rankings(scores, IS_TEST), info


def run_ens(name, spec):
    """Trung bình hạng phần trăm trong claim của các thí nghiệm thành viên (đều OOF trên train)."""
    total = sum(claim_pct(RESULTS[m]["info"]["row_scores"]) for m in spec["members"]) / len(spec["members"])
    return (to_rankings(total, ~IS_TEST), to_rankings(total, IS_TEST),
            {"members": spec["members"], "row_scores": total})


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


RESULTS = {}
for name in RUN_EXPERIMENTS:
    spec = EXPERIMENTS[name]
    started = time.perf_counter()
    runner_fn = {"rrf": run_rrf, "ens": run_ens}.get(spec["ranker"], run_learned)
    train_rank, test_rank, info = runner_fn(name, spec)
    if set(train_rank) != set(train_keys) or set(test_rank) != set(test_keys):
        raise ValueError(f"{name}: thiếu claim trong thứ hạng")
    t1_A, per_A = t1_report(train_keys, train_rank, "A")
    t1_B, _ = t1_report(train_keys, train_rank, "B")
    RESULTS[name] = {"spec": spec, "info": info, "train_rank": train_rank, "test_rank": test_rank,
                     "t1_oof_A": t1_A, "t1_oof_B": t1_B, "per_claim_A": per_A,
                     "seconds": round(time.perf_counter() - started, 1)}
    print(f"{name:<17} OOF T1(A) " + " ".join(f"{l}={m['mean']:.4f}" for l, m in t1_A.items() if m)
          + " · T1(B) " + " ".join(f"{l}={m['mean']:.4f}" for l, m in t1_B.items() if m), flush=True)

rng = np.random.default_rng(SEED)
for name, result in RESULTS.items():
    result["vs_reference"] = {lang: paired_bootstrap(result["per_claim_A"], RESULTS[REFERENCE]["per_claim_A"], lang, rng)
                              for lang in LANGUAGES} if name != REFERENCE else None

# So ghép cặp với thí nghiệm nền (khóa base): cùng claim, cùng fold, chỉ khác phần feature mới.
rng_base = np.random.default_rng(SEED)
for name, result in RESULTS.items():
    base = EXPERIMENTS[name].get("base")
    if base:
        result["vs_base"] = {"base": base} | compare_t1(result["per_claim_A"], RESULTS[base]["per_claim_A"], rng_base)
        print(f"T1 OOF {name} so với {base}: " + show_t1({l: r for l, r in result["vs_base"].items() if l != "base"}), flush=True)

# v5.3: quy tắc nhận bản dịch AR thứ hai, đặt trước khi chạy: Δ T1 AR (mt2 − br_s10) có CI 90% trên 0, và T1 DE không giảm quá MT2_MAX_DE_DROP.
if "mt2" in RESULTS:
    delta = RESULTS["mt2"]["vs_base"]
    VALIDATION["mt2_rule"] = {"base": delta["base"], "max_de_drop": MT2_MAX_DE_DROP,
                              "accepted": bool(delta["ar"]["ci90"][0] > 0 and delta["de"]["delta"] >= -MT2_MAX_DE_DROP)}
    print(f"Quy tắc mt2: {'ĐẠT' if VALIDATION['mt2_rule']['accepted'] else 'KHÔNG ĐẠT'} "
          f"(cần cận dưới CI 90% của Δ T1 AR > 0 và Δ T1 DE ≥ −{MT2_MAX_DE_DROP}, so với {delta['base']})", flush=True)


def ci95_t1(per_a, per_b, lang):
    """CI 95% của Δ T1 ghép cặp theo claim, 10,000 lần lấy mẫu."""
    pairs = [k for k in sorted(per_a) if k[0] == lang and k in per_b]
    diff = np.asarray([per_a[k]["mean"] - per_b[k]["mean"] for k in pairs])
    draws = np.random.default_rng(SEED).integers(0, len(diff), size=(10000, len(diff)))
    return [float(v) for v in np.percentile(diff[draws].mean(1), [2.5, 97.5])]


# v5.3.1: phép so phụ đăng ký trước (PROGRESS.md, 2026-12-23). Chỉ có hiệu lực khi mt2 KHÔNG ĐẠT, và cần CI 95% vì là phép so thứ hai.
if {"mt2", "mt2_late"} <= set(RESULTS):
    late, base = RESULTS["mt2_late"], RESULTS[EXPERIMENTS["mt2_late"]["base"]]
    ci95 = ci95_t1(late["per_claim_A"], base["per_claim_A"], "ar")
    passed = bool(ci95[0] > 0 and late["vs_base"]["de"]["delta"] >= -MT2_MAX_DE_DROP)
    primary = VALIDATION["mt2_rule"]["accepted"]
    chosen = "mt2" if primary else "mt2_late" if passed else "v4_ens_br_llm"
    VALIDATION["mt2_late_rule"] = {"base": late["vs_base"]["base"], "ar_ci95": ci95, "max_de_drop": MT2_MAX_DE_DROP, "passed": passed,
                                   "considered": not primary, "chosen": chosen,
                                   "vs_mt2": compare_t1(late["per_claim_A"], RESULTS["mt2"]["per_claim_A"], np.random.default_rng(SEED))}
    print(f"Quy tắc mt2_late: {'ĐẠT' if passed else 'KHÔNG ĐẠT'} (Δ T1 AR CI 95% [{ci95[0]:+.4f}, {ci95[1]:+.4f}], cần cận dưới > 0 và Δ T1 DE ≥ −{MT2_MAX_DE_DROP}); "
          + ("không xét vì mt2 đã đạt" if primary else "được xét vì mt2 không đạt"), flush=True)
    print("Tham khảo, không dùng để chọn: mt2_late so với mt2: " + show_t1(VALIDATION["mt2_late_rule"]["vs_mt2"]), flush=True)
    print(f"CẤU HÌNH THEO QUY TẮC: {chosen}", flush=True)


# v5.5: quy tắc nhận của mt2_full, đăng ký trước (PROGRESS.md, 2026-12-24). Mốc luôn là mt2.
def mt2_full_rule(name="mt2_full", against="mt2"):
    full, base = RESULTS[name], RESULTS[against]
    ci95, de = ci95_t1(full["per_claim_A"], base["per_claim_A"], "ar"), full["vs_base"]["de"]["delta"]
    return {"base": against, "ar_delta": full["vs_base"]["ar"]["delta"], "ar_ci95": ci95, "de_delta": de, "max_de_drop": MT2_FULL_MAX_DE_DROP,
            "accepted": bool(ci95[0] > 0 and de >= -MT2_FULL_MAX_DE_DROP)}


if "mt2_full" in RESULTS:
    rule = VALIDATION["mt2_full_rule"] = mt2_full_rule()
    print(f"QUY TẮC MT2_FULL: {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'} (so với mt2: Δ T1 AR {rule['ar_delta']:+.4f}, CI 95% "
          f"[{rule['ar_ci95'][0]:+.4f}, {rule['ar_ci95'][1]:+.4f}], cần cận dưới > 0; Δ T1 DE {rule['de_delta']:+.4f}, cần ≥ −{MT2_FULL_MAX_DE_DROP})", flush=True)


# v5.6: quy tắc nhận của mt2_de, đăng ký trước (PROGRESS.md, 2026-12-24). Mốc luôn là mt2.
def mt2_de_rule():
    new, base = RESULTS["mt2_de"], RESULTS["mt2"]
    ci95, ar = ci95_t1(new["per_claim_A"], base["per_claim_A"], "de"), new["vs_base"]["ar"]["delta"]
    return {"base": "mt2", "de_delta": new["vs_base"]["de"]["delta"], "de_ci95": ci95, "ar_delta": ar, "max_ar_drop": MT2_DE_MAX_AR_DROP,
            "accepted": bool(ci95[0] > 0 and ar >= -MT2_DE_MAX_AR_DROP)}


if "mt2_de" in RESULTS:
    rule = VALIDATION["mt2_de_rule"] = mt2_de_rule()
    print(f"QUY TẮC MT2_DE: {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'} (so với mt2: Δ T1 DE {rule['de_delta']:+.4f}, CI 95% "
          f"[{rule['de_ci95'][0]:+.4f}, {rule['de_ci95'][1]:+.4f}], cần cận dưới > 0; Δ T1 AR {rule['ar_delta']:+.4f}, cần ≥ −{MT2_DE_MAX_AR_DROP})", flush=True)


# v5.8: quy tắc nhận của mlft, đăng ký trước (PROGRESS.md, 2026-12-25). Mốc chính mt2_de; phải hơn cả mt2 vì đó là cấu hình đang nộp.
def ci95_t1_avg(per_a, per_b):
    """CI 95% của Δ T1 trung bình hai ngôn ngữ. Lấy mẫu theo claim_id, nên claim AR và DE song song luôn đi cùng nhau."""
    ids = sorted({k[1] for k in per_a if k in per_b})
    diff = {l: np.asarray([per_a[l, q]["mean"] - per_b[l, q]["mean"] if (l, q) in per_a and (l, q) in per_b else np.nan for q in ids]) for l in ("ar", "de")}
    draws = np.random.default_rng(SEED).integers(0, len(ids), size=(10000, len(ids)))
    means = np.mean([np.nanmean(d[draws], axis=1) for d in diff.values()], axis=0)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def mlft_rule():
    rule = {"max_lang_drop": MLFT_MAX_LANG_DROP, "against": {}}
    for base in ("mt2_de", "mt2"):
        new, old = RESULTS["mlft"]["per_claim_A"], RESULTS[base]["per_claim_A"]
        delta = {l: float(np.mean([new[k]["mean"] - old[k]["mean"] for k in sorted(new) if k[0] == l and k in old])) for l in ("ar", "de")}
        ci95 = ci95_t1_avg(new, old)
        rule["against"][base] = {"delta": delta | {"avg": (delta["ar"] + delta["de"]) / 2}, "avg_ci95": ci95,
                                 "passed": bool(ci95[0] > 0 and min(delta.values()) >= -MLFT_MAX_LANG_DROP)}
    return rule | {"accepted": all(r["passed"] for r in rule["against"].values())}


if "mlft" in RESULTS:
    rule = VALIDATION["mlft_rule"] = mlft_rule()
    for base, r in rule["against"].items():
        print(f"mlft so với {base}: Δ T1 AR {r['delta']['ar']:+.4f}, DE {r['delta']['de']:+.4f}, TB {r['delta']['avg']:+.4f}, CI 95% của TB "
              f"[{r['avg_ci95'][0]:+.4f}, {r['avg_ci95'][1]:+.4f}] → {'qua' if r['passed'] else 'không qua'}", flush=True)
    print(f"QUY TẮC MLFT: {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'} (cần qua cả hai phép so: cận dưới CI 95% của Δ T1 TB > 0 và không ngôn ngữ nào "
          f"giảm quá {MLFT_MAX_LANG_DROP})", flush=True)


# v5.10: mlft_full (so với mlft) và lượt gộp cuối, đăng ký trước (PROGRESS.md, 2026-12-26).
if "mlft_full" in RESULTS:
    rule = VALIDATION["mlft_full_rule"] = mt2_full_rule("mlft_full", "mlft")
    print(f"QUY TẮC MLFT_FULL: {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'} (so với mlft: Δ T1 AR {rule['ar_delta']:+.4f}, CI 95% "
          f"[{rule['ar_ci95'][0]:+.4f}, {rule['ar_ci95'][1]:+.4f}], cần cận dưới > 0; Δ T1 DE {rule['de_delta']:+.4f}, cần ≥ −{MT2_FULL_MAX_DE_DROP})", flush=True)


def final_rule():
    """Mỗi ứng viên so với mt2; chọn "final" nếu nó qua và T1 TB không thấp hơn mlft, nếu không thì "final_mlft", nếu không nữa thì mt2."""
    mean = lambda n: float(np.mean([RESULTS[n]["t1_oof_A"][l]["mean"] for l in LANGUAGES]))  # noqa: E731
    rule = {"ranking": RUN_FINAL, "base": "mt2", "max_lang_drop": FINAL_MAX_LANG_DROP, "against_mt2": {}, "avg_t1": {"mlft": mean("mlft")}, "chosen": "mt2"}
    for name in ("final_mlft", "final"):  # "final" xét sau nên được ưu tiên
        if name not in RESULTS:
            continue
        delta = RESULTS[name]["vs_base"]
        passed = bool(delta["avg"]["ci90"][0] > 0 and all(delta[l]["delta"] >= -FINAL_MAX_LANG_DROP for l in LANGUAGES))
        rule["avg_t1"][name] = mean(name)
        rule["against_mt2"][name] = {l: delta[l] for l in (*LANGUAGES, "avg")} | {"passed": passed}
        if passed and mean(name) >= mean("mlft"):
            rule["chosen"] = name
    return rule | {"accepted": rule["chosen"] != "mt2"}


if RUN_FINAL:
    rule = VALIDATION["final_rule"] = final_rule()
    print(f"QUY TẮC FINAL: {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'} → {rule['chosen']} (thứ hạng {RUN_FINAL}; T1 TB "
          + ", ".join(f"{n} {v:.4f}" for n, v in rule["avg_t1"].items()) + f"; cần Δ T1 TB so với mt2 có CI 90% trên 0, không ngôn ngữ nào giảm quá {FINAL_MAX_LANG_DROP}, "
          "và T1 TB không thấp hơn mlft)", flush=True)

# v5.4: quy tắc nhận của lượt gộp, đăng ký trước (PROGRESS.md, 2026-12-23).
def combo_rule():
    name = f"{COMBO_BASE}_combo"
    expected = {"v4_ens_br_llm": "br_s10"}.get(VALIDATION["mt2_late_rule"]["chosen"], VALIDATION["mt2_late_rule"]["chosen"])
    rule = {"base": COMBO_BASE, "expected_base": expected, "valid": COMBO_BASE == expected, "ran": name in RESULTS,
            "max_lang_drop": COMBO_MAX_LANG_DROP, "accepted": False}
    if rule["ran"]:
        delta = RESULTS[name]["vs_base"]
        rule["accepted"] = bool(rule["valid"] and delta["avg"]["ci90"][0] > 0 and all(delta[l]["delta"] >= -COMBO_MAX_LANG_DROP for l in LANGUAGES))
        rule["vs_combo_q"] = compare_t1(RESULTS[name]["per_claim_A"], RESULTS[f"{name}_q"]["per_claim_A"], np.random.default_rng(SEED))
    return rule


if COMBO_BASE:
    rule = VALIDATION["combo_rule"] = combo_rule()
    if not rule["valid"]:
        print(f"CẢNH BÁO: quy tắc mt2 chọn nền {rule['expected_base']}, nhưng COMBO_BASE={COMBO_BASE}. Lượt này không hợp lệ để chọn cấu hình.", flush=True)
    if rule["ran"]:
        print(f"Tham khảo, không dùng để chọn: {COMBO_BASE}_combo so với {COMBO_BASE}_combo_q: " + show_t1(rule["vs_combo_q"]), flush=True)
    else:
        print("combo không chạy vì qwenft không qua cổng dừng sớm.", flush=True)
    print(f"QUY TẮC LƯỢT GỘP: {'ĐẠT' if rule['accepted'] else 'KHÔNG ĐẠT'} (cần Δ T1 TB so với {COMBO_BASE} có CI 90% trên 0 và không ngôn ngữ nào giảm quá "
          f"{COMBO_MAX_LANG_DROP}) → {COMBO_BASE + '_combo' if rule['accepted'] else VALIDATION['mt2_late_rule']['chosen']}", flush=True)
