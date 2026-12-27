# Bảng feature của notebook 08 -> các cấu hình bỏ nguồn. Không scorer nào được tính lại.
borrow("views", "second_translation")
borrow("pool", "PriorIndex", "gold", "judged_nonrelevant", "recall_at", "t1_report", "by_lang")
borrow("mt2", "PriorMt2De")
borrow("experiments", "columns_for", "to_rankings", "group_sizes", "fit_lgbm", "logreg_matrix", "prior_matrix", "claim_pct", "run_learned", "run_ens")

# ---------- Bảng và nhãn: phải khớp dữ liệu của notebook 00 đang gắn ----------
FEATURES = pd.read_parquet(FEATURE_FILE)
GIDS, ROW_IDX = FEATURES["gid"].to_numpy(), FEATURES["idx"].to_numpy()
FOLDS_ARR, IS_TEST = FEATURES["fold"].to_numpy(), FEATURES["is_test"].to_numpy()
row_keys = [(CLAIM_ORDER[g], int(i)) for g, i in zip(GIDS, ROW_IDX)]
doc_of_row = np.asarray(doc_ids)[ROW_IDX]
grade_A = {LABELS[0]: 2, LABELS[1]: 2, LABELS[2]: 1}
wanted = {"claim": list(zip(FEATURES["lang"], FEATURES["claim_id"].astype(str))) == [k for k, _ in row_keys],
          "abstract": np.array_equal(FEATURES["abstract_id"].to_numpy(), doc_of_row), "thứ tự": bool((np.diff(GIDS) >= 0).all()),
          "đủ claim": len(np.unique(GIDS)) == len(CLAIM_ORDER),
          "fold": np.array_equal(FOLDS_ARR, [-1 if SPLIT[k] == "test" else FOLD[k[1]] for k, _ in row_keys]),
          "nhãn": np.array_equal(FEATURES["y_A"].to_numpy(), [grade_A.get(judgments[k].get(i), 0) if SPLIT[k] == "train" else 0 for k, i in row_keys])}
if not all(wanted.values()):
    raise ValueError(f"Bảng feature không khớp output notebook 00: {[n for n, ok in wanted.items() if not ok]}")
LABEL_OF = {"A": FEATURES["y_A"].to_numpy()}

# ---------- Bản dịch và prior (phụ thuộc fold nên không nằm trong bảng) ----------
english = {(lang, qid): text for lang, qid, text in json.loads((SHARED_DIR / SHARED["translation_file"]).read_text(encoding="utf-8"))}
if set(english) != set(claims) or fingerprint(sorted([*k, claims[k], english[k]] for k in claims)) != SHARED["texts_key"]:
    raise ValueError("Bản dịch chính khác với output notebook 00.")
VIEW_TEXT = {"mt2": english | second_translation(MT2, "ar"), "mt2de": english | second_translation(MT2_DE, "de")}
PRIOR_MT2 = PriorIndex(PRIOR_KNN, VIEW_TEXT["mt2"])


class PriorPopularity:
    """Phần "phổ biến" của prior (đếm nhãn theo abstract), không cần bản dịch. Ba cột láng giềng đặt bằng 0, tức cột hằng, ranker không dùng được."""

    def columns(self, rows, outer):
        found = PRIOR.columns(rows, outer)
        return {c: np.zeros_like(v) if c.startswith("nn_") else v for c, v in found.items()}


PRIOR = PriorIndex(PRIOR_KNN, english)
PRIOR_INDEX = {"prior": PRIOR, "prior_mt2de": PriorMt2De(), "prior_pop": PriorPopularity()}
FEATURE_GROUPS, PASS1_MEMBERS = {}, set()  # mọi cấu hình ở đây liệt kê thẳng tên cột, không có rerank hai lượt

# ---------- Cột gốc của mlft_full và nguồn của từng cột ----------
FULL_FEATURES = SOURCE["experiments"]["ltr_mlft_full"]["info"]["features"]
FULL_COLUMNS = FULL_FEATURES[:-2 * len(PriorIndex.COLUMNS)]
if FULL_FEATURES[len(FULL_COLUMNS):] != [*PriorIndex.COLUMNS, *(f"{c}_mt2de" for c in PriorIndex.COLUMNS)]:
    raise ValueError("Thứ tự cột prior của lượt gốc khác dự kiến.")
if {c.removeprefix("br_").removesuffix("__rank") for c in FULL_COLUMNS if c.endswith("__rank")} != set(SOURCE_BRANCHES):
    raise ValueError("Danh sách nhánh trong bảng khác SOURCE_BRANCHES.")
LEXICAL = {"bm25": "lex", "bm25rare": "lex", "dense": "dense"}
SCORERS = ("bge0_", "bgeft_", "minilm_", "mlft_", "qwen4_", "nli0_", "nliFT_")
MERGED = {"pool_rrf", "pool_rank", "n_top50", "mt2de_pool_rrf", "mt2de_pool_rank", "mt2de_n_top50", "br_best_rank", "br_n_top10", "br_n_top50", "br_rrf"}


def sources_of(column):
    """Nguồn của một cột; tập rỗng nếu là metadata. Cột gộp nhiều danh sách được tính lại riêng, không qua hàm này."""
    if column.startswith(SCORERS):
        return {"ce", "orig" if column.split("__")[0] in ("bge0_orig", "bgeft_orig", "qwen4_orig") else "trans"}
    if column.startswith("br_"):
        return {"ret", *SOURCE_BRANCHES[column.removeprefix("br_").rsplit("__", 1)[0]].split()}
    found = re.fullmatch(r"(mt2de_)?(?:rank|score)_(bm25|bm25rare|dense)(_nllb13|_orig)?", column)
    if found:
        return {"ret", LEXICAL[found[2]], "orig" if found[3] == "_orig" else "trans"}
    if column in {"abs_len", "title_len", "lang_ar"} or column.startswith("meta_"):
        return set()
    raise ValueError(f"Chưa biết nguồn của cột {column}")


# ---------- Tính lại cột gộp trên các danh sách còn giữ ----------
rank_of = lambda column: np.rint(np.expm1(FEATURES[column].to_numpy("float64")))  # noqa: E731  bảng lưu log1p(hạng); NaN: danh sách không trả về cặp này
RRF_FAMILIES = {"pool": ("pool_rrf", "pool_rank", "n_top50", ("rank_bm25_nllb13", "rank_bm25rare_nllb13", "rank_dense_nllb13")),
                "mt2de": ("mt2de_pool_rrf", "mt2de_pool_rank", "mt2de_n_top50", ("mt2de_rank_bm25", "mt2de_rank_bm25rare", "mt2de_rank_dense"))}
LIST_RANKS = {c: rank_of(c) for c in [*(c for f in RRF_FAMILIES.values() for c in f[3]), "rank_dense_orig", *(f"br_{b}__rank" for b in SOURCE_BRANCHES)]}


def rrf_part(weight, column):
    ranks = LIST_RANKS[column]
    return np.where(np.isnan(ranks), 0., weight / (RRF_K + np.nan_to_num(ranks)))


def bm25_weight(family):
    """BM25 nhận cả trọng số của danh sách từ hiếm ở claim không có từ hiếm (như branch_views). Bảng chỉ có cặp trong pool, nên suy ra theo claim: cách nào
    dựng lại đúng cột RRF đã lưu thì claim đó thuộc cách ấy."""
    stored, (full, rare, dense) = FEATURES[RRF_FAMILIES[family][0]].to_numpy("float64"), RRF_FAMILIES[family][3]
    rest = rrf_part(POOL_WEIGHTS["dense_orig"], "rank_dense_orig") + rrf_part(POOL_WEIGHTS["dense"], dense) + rrf_part(POOL_WEIGHTS["bm25rare"], rare)
    choices = (POOL_WEIGHTS["bm25"], POOL_WEIGHTS["bm25"] + POOL_WEIGHTS["bm25rare"])
    errors = np.stack([pd.Series(np.abs(rest + rrf_part(w, full) - stored)).groupby(GIDS).transform("max").to_numpy() for w in choices])
    if errors.min(0).max() > 1e-6:
        raise ValueError(f"Không dựng lại được cột {RRF_FAMILIES[family][0]} từ hạng của các danh sách.")
    return np.where(errors[0] <= errors[1], *choices)


BM25_WEIGHT = {family: bm25_weight(family) for family in RRF_FAMILIES}


def merged_columns(drops):
    """{cột gộp: giá trị} khi chỉ còn các danh sách không thuộc nguồn bị bỏ. Họ cột nào không còn danh sách riêng thì không trả về."""
    keep, out = (lambda c: not sources_of(c) & drops), {}
    for family, (rrf_name, rank_name, count_name, own) in RRF_FAMILIES.items():
        lists = [c for c in (*own, "rank_dense_orig") if keep(c)]
        if not [c for c in lists if family == "pool" or c in own]:
            continue
        weights = dict(zip((*own, "rank_dense_orig"), (BM25_WEIGHT[family], *(POOL_WEIGHTS[n] for n in ("bm25rare", "dense", "dense_orig")))))
        score = sum(rrf_part(weights[c], c) for c in lists)
        order = np.lexsort((doc_of_row, -score, GIDS))
        first = np.concatenate([[0], np.cumsum(np.unique(GIDS, return_counts=True)[1])])[:-1]
        position = np.empty(len(GIDS))
        position[order] = np.arange(len(GIDS)) - first[np.searchsorted(np.unique(GIDS), GIDS)] + 1  # GIDS tăng dần, nên order giữ nguyên khối claim
        out |= {rrf_name: score, rank_name: np.log1p(position), count_name: sum((np.nan_to_num(LIST_RANKS[c], nan=1e9) <= 50) for c in lists)}
    ranks = [np.nan_to_num(LIST_RANKS[c], nan=np.inf) for c in (f"br_{b}__rank" for b in SOURCE_BRANCHES) if keep(c)]
    if ranks:
        ranks = np.stack(ranks)
        best = ranks.min(0)
        out |= {"br_best_rank": np.log1p(np.where(np.isinf(best), np.nan, best)), "br_n_top10": (ranks <= 10).sum(0), "br_n_top50": (ranks <= 50).sum(0),
                "br_rrf": (1 / (RRF_K + ranks)).sum(0)}
    return {c: np.asarray(v, dtype="float32") for c, v in out.items()}


# Kiểm tra công thức: giữ đủ danh sách thì phải ra đúng cột đã lưu. pool_rank của lượt gốc là thứ tự dựng pool, không phải hạng RRF, nên không so.
RECOMPUTED = merged_columns(set())
VALIDATION = {"merged_max_error": {}}
for column, values in RECOMPUTED.items():
    stored = FEATURES[column].to_numpy("float64")
    if not np.array_equal(np.isnan(stored), np.isnan(values)):
        raise ValueError(f"{column}: vị trí trống khác bảng gốc")
    VALIDATION["merged_max_error"][column] = float(np.nanmax(np.abs(stored - values)))
bad = {c: e for c, e in VALIDATION["merged_max_error"].items() if c not in {"pool_rank", "mt2de_pool_rank"} and e > 1e-6}
moved = float((np.abs(FEATURES["mt2de_pool_rank"].to_numpy("float64") - RECOMPUTED["mt2de_pool_rank"]) > 1e-5).mean())  # lệch do hòa điểm RRF ở float32
if bad or moved > .01 or set(RECOMPUTED) != MERGED:
    raise ValueError(f"Công thức cột gộp không khớp bảng gốc: {bad}, mt2de_pool_rank lệch {moved:.2%} số dòng, cột {sorted(MERGED ^ set(RECOMPUTED))}")
print("Cột gộp tính lại khớp bảng gốc:", {c: f"{e:.1e}" for c, e in VALIDATION["merged_max_error"].items()})

# ---------- Các cấu hình ----------
LEARNED = {"ltr": dict(ranker="lgbm", label="A", seeds=SOURCE_SEEDS), "logreg": dict(ranker="logreg", label="A")}


def add_experiment(name, features):
    for m, spec in LEARNED.items():
        EXPERIMENTS[f"{m}_{name}"] = spec | {"features": features}
    EXPERIMENTS[name] = dict(ranker="ens", members=[f"{m}_{name}" for m in LEARNED])
    RUN_EXPERIMENTS.extend([*EXPERIMENTS[name]["members"], name])


add_experiment("mlft_full", [*FULL_COLUMNS, "prior", "prior_mt2de"])
added, VALIDATION["source_columns"] = {}, {}
for name in SOURCE_ORDER:
    drops = set(SOURCE_DROPS[name].split())
    tag = "@" + ("_".join(sorted(drops - {"ce"})) or "all")
    fresh, features = merged_columns(drops), []
    for column in FULL_COLUMNS:  # giữ thứ tự cột của mlft_full
        if column == "pool_src" or column in MERGED and column not in fresh:
            continue
        if column in MERGED:
            added[column + tag] = fresh[column]
            features.append(column + tag)
        elif column.split("__")[0] == "qwen4_mt2" and "orig" in drops and "ce" not in drops:  # ở claim DE cột này chép điểm của claim gốc
            added[column + tag] = np.where(FEATURES["lang_ar"].to_numpy() == 1, FEATURES[column].to_numpy(), np.float32(np.nan))
            features.append(column + tag)
        elif not sources_of(column) & drops:
            features.append(column)
    add_experiment(name, [*features, *(["prior_pop"] if "trans" in drops else ["prior", "prior_mt2de"])])
    VALIDATION["source_columns"][name] = {"kept": len(features), "dropped": [c for c in FULL_COLUMNS if c not in features and c + tag not in features]}
FEATURES = pd.concat([FEATURES, pd.DataFrame(added, index=FEATURES.index)], axis=1)
print(f"Bảng feature: {len(FEATURES):,} dòng × {len(FEATURES.columns)} cột · số cột giữ lại:", {n: v["kept"] for n, v in VALIDATION["source_columns"].items()})
