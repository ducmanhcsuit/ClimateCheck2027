%%cc_stage 09_features
# Một dòng cho mỗi cặp (claim, abstract trong pool). Cột NaN = scorer không chấm cặp đó (ngoài top-N của cascade).
row_keys = [(k, i) for k in CLAIM_ORDER for i in POOL[k]]
claim_gid = {k: g for g, k in enumerate(CLAIM_ORDER)}
grade_A = {LABELS[0]: 2, LABELS[1]: 2, LABELS[2]: 1}
frame = {
    "gid": np.asarray([claim_gid[k] for k, _ in row_keys], dtype="int32"),
    "idx": np.asarray([i for _, i in row_keys], dtype="int64"),
    "is_test": np.asarray([SPLIT[k] == "test" for k, _ in row_keys]),
    "fold": np.asarray([-1 if SPLIT[k] == "test" else FOLD[k[1]] for k, _ in row_keys], dtype="int8"),
    "lang_ar": np.asarray([k[0] == "ar" for k, _ in row_keys], dtype="float32"),
    "y_A": np.asarray([grade_A.get(judgments[k].get(i), 0) if SPLIT[k] == "train" else 0 for k, i in row_keys], dtype="int8"),
    "judged": np.asarray([SPLIT[k] == "train" and i in judgments[k] for k, i in row_keys]),
}
FEATURE_GROUPS = defaultdict(list)


def add(name, values, *groups):
    frame[name] = np.asarray(values, dtype="float32")
    for g in groups:
        FEATURE_GROUPS[g].append(name)


# Retrieval: vị trí trong pool, điểm RRF, hạng/điểm từng nhánh, số nhánh đưa abstract vào top 50.
pool_rank = {(k, i): r for k in CLAIM_ORDER for r, i in enumerate(POOL[k], start=1)}
pool_score = {}
for k in CLAIM_ORDER:
    contrib = defaultdict(float)
    for w, ranking in branch_views(k):
        for r, i in enumerate(ranking, start=1):
            contrib[i] += w / (RRF_K + r)
    pool_score.update({(k, i): contrib[i] for i in POOL[k]})
add("pool_rank", [np.log1p(pool_rank[p]) for p in row_keys], "retrieval")
add("pool_rrf", [pool_score[p] for p in row_keys], "retrieval")
top50 = np.zeros(len(row_keys), dtype="float32")
for branch in sorted(BRANCHES):
    rank_of, score_of = {}, {}
    for k in CLAIM_ORDER:
        idxs, scores = BRANCHES[branch][k]
        rank_of.update({(k, i): r for r, i in enumerate(idxs, start=1)})
        score_of.update({(k, i): s for i, s in zip(idxs, scores)})
    ranks = np.asarray([rank_of.get(p, np.nan) for p in row_keys], dtype="float32")
    view = next((v for v in VIEWS if branch.endswith("_" + v)), None)
    groups = ["retrieval"] + ([f"ret:{view}"] if view else [f"ret:{v}" for v in VIEWS])
    add(f"rank_{branch}", np.log1p(ranks), *groups)
    add(f"score_{branch}", [score_of.get(p, np.nan) for p in row_keys], *groups)
    top50 += np.nan_to_num(ranks, nan=1e9) <= 50
add("n_top50", top50, "retrieval")

# Metadata abstract (chỉ cột có trong corpus) và ngôn ngữ.
add("abs_len", [np.log1p(len(documents[i])) for _, i in row_keys], "meta")
add("title_len", [np.log1p(len(doc_titles[i])) for _, i in row_keys], "meta")
for name, values in doc_meta.items():
    add(f"meta_{name}", values[frame["idx"]], "meta")
FEATURE_GROUPS["meta"].append("lang_ar")

# Điểm scorer: điểm thô, z-score trong claim, hạng phần trăm trong claim, khoảng cách tới điểm cao nhất.
gid_series = pd.Series(frame["gid"])


# Chống rò nhãn: feature của scorer chỉ lấy ở cặp được chọn theo CÙNG một quy tắc cho train và test
# (top-N của cascade zero-shot). Ví dụ NLI còn chấm mọi cặp train có annotation để hiệu chỉnh Task 2;
# nếu đưa các điểm đó vào feature, việc "có điểm" sẽ lộ ra cặp nào có annotation.
ELIGIBLE_DEPTH = {"bge0": POOL_K, "minilm": POOL_K, "qwen4": QWEN_POOL, "nli0": NLI_POOL, "nliFT": NLI_POOL, "bgeft": FT_POOL}
cascade_rank = {(k, i): r for k in CLAIM_ORDER for r, i in enumerate(CASCADE[k], start=1)}


def add_scored(column, group, normalize=True):
    values, depth = SCORES[column], ELIGIBLE_DEPTH[scorer_of(column)]
    add(column, [values.get(p, np.nan) if cascade_rank[p] <= depth else np.nan for p in row_keys], group)
    if not normalize:
        return
    s = pd.Series(frame[column])
    grouped = s.groupby(gid_series)
    std = grouped.transform("std").fillna(0).replace(0, 1)
    add(f"{column}__z", ((s - grouped.transform("mean")) / std).to_numpy(), group)
    add(f"{column}__rk", grouped.rank(pct=True, ascending=False).to_numpy(), group)
    add(f"{column}__gap", (grouped.transform("max") - s).to_numpy(), group)


for column, group in (("bge0_orig", "bge0"), ("bge0_en", "bge0"), ("minilm_en", "minilm"), ("qwen4_orig", "qwen"),
                      ("bgeft_orig", "bgeft"), ("bgeft_en", "bgeft")):
    if column in SCORES:
        add_scored(column, group)
for scorer, group in (("nli0", "nli"), ("nliFT", "nliFT")):
    if f"{scorer}_full_N" in SCORES:
        for c in NLI_COLUMNS:
            add_scored(f"{scorer}_{c}", group, normalize=False)
        SCORES[f"{scorer}_evid"] = {p: 1 - v for p, v in SCORES[f"{scorer}_full_N"].items()}  # P(không trung tính)
        add_scored(f"{scorer}_evid", group)
FEATURES = pd.DataFrame(frame)
for column in [c for cs in FEATURE_GROUPS.values() for c in cs if scorer_of(c)]:
    present = FEATURES[column].notna().groupby(FEATURES["is_test"]).mean()
    if len(present) == 2 and abs(present[True] - present[False]) > 0.02:
        raise ValueError(f"Cột {column} có tỷ lệ thiếu khác nhau giữa train và test ({present.to_dict()}): nguy cơ rò nhãn.")
if not (FEATURES["gid"].diff().fillna(0) >= 0).all():
    raise ValueError("Dòng của mỗi claim phải liền nhau.")
print(f"Bảng feature: {len(FEATURES):,} dòng × {len(FEATURES.columns)} cột; nhóm:",
      {g: len(c) for g, c in sorted(FEATURE_GROUPS.items())})
