# Một dòng cho mỗi cặp (claim, abstract trong pool). Cột NaN = scorer không chấm cặp đó (ngoài tập được chọn).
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


# Retrieval (hàm dùng chung với cascade học được ở 07).
for name, values in retrieval_features(row_keys).items():
    if name.startswith(("rank_", "score_")):
        branch = name.split("_", 1)[1]
        view = next((v for v in VIEWS if branch.endswith("_" + v)), None)
        add(name, values, "retrieval", *([f"ret:{view}"] if view else [f"ret:{v}" for v in VIEWS]))
    else:
        add(name, values, "retrieval")

# Hạng và điểm của các nhánh mới (stage branches, cùng thứ tự dòng với row_keys).
for name, values in BRANCH_FEATURES.items():
    add(name, values)
FEATURE_GROUPS.update(BRANCH_GROUPS)

# Truy hồi bằng bản dịch AR thứ hai (stage mt2). Điểm MiniLM của nó được thêm cùng các scorer ở dưới; prior_mt2 ghép theo fold như prior.
for name, values in MT2_FEATURES.items():
    add(name, values, "mt2")
for name, values in MT2_DE_FEATURES.items():  # như "mt2", claim DE dùng bản dịch DE thứ hai
    add(name, values, "mt2de")

# Metadata abstract (chỉ cột có trong corpus) và ngôn ngữ.
add("abs_len", [np.log1p(len(documents[i])) for _, i in row_keys], "meta")
add("title_len", [np.log1p(len(doc_titles[i])) for _, i in row_keys], "meta")
for name, values in doc_meta.items():
    add(f"meta_{name}", values[frame["idx"]], "meta")
FEATURE_GROUPS["meta"].append("lang_ar")

# Prior: phụ thuộc fold nên không nằm trong bảng; experiments ghép vào theo từng model fold.
FEATURE_GROUPS["prior"] = list(PriorIndex.COLUMNS)

# Điểm scorer: điểm thô, z-score trong claim, hạng phần trăm trong claim, khoảng cách tới điểm cao nhất.
gid_arr = frame["gid"]


# Chống rò nhãn: feature của scorer chỉ lấy ở cặp được chọn theo CÙNG một quy tắc cho train và test
# (ELIGIBLE: top-N của cascade zero-shot, hợp top-N của cascade học được OOF nếu STAGE1). Ví dụ NLI còn chấm
# mọi cặp train có annotation để hiệu chỉnh Task 2; nếu đưa các điểm đó vào feature, việc "có điểm" sẽ lộ
# ra cặp nào có annotation.
def eligible_pairs(column):
    key = column if column in ELIGIBLE else scorer_of(column)
    chosen = ELIGIBLE.get(key)
    return None if chosen is None else {(k, i) for k, items in chosen.items() for i in items}


def add_scored(column, group, normalize=True, allowed=None):
    values = SCORES[column]
    allowed = eligible_pairs(column) if allowed is None else allowed
    add(column, [values.get(p, np.nan) if allowed is None or p in allowed else np.nan for p in row_keys], group)
    if normalize:
        z, rk, gap = claim_stats(frame[column], gid_arr)
        add(f"{column}__z", z, group)
        add(f"{column}__rk", rk, group)
        add(f"{column}__gap", gap, group)


for column, group in (("bge0_orig", "bge0"), ("bge0_en", "bge0"), ("minilm_en", "minilm"), ("qwen4_orig", "qwen"),
                      ("qwen4_en", "qwen"), ("bgeft_orig", "bgeft"), ("bgeft_en", "bgeft"),
                      ("qwenft_orig", "qwenft"), ("minilm_mt2", "mt2"), ("minilm_mt2de", "mt2de"), ("mlft_en", "mlft"),
                      ("bge0_mt2", "mt2_full"), ("bgeft_mt2", "mt2_full"), ("qwen4_mt2", "mt2_full")):
    if column in SCORES:
        add_scored(column, group)
for scorer, group in (("nli0", "nli"), ("nliFT", "nliFT"), ("nli0_mt2", "mt2_full"), ("nliFT_mt2", "mt2_full")):
    if f"{scorer}_full_N" in SCORES:
        allowed = eligible_pairs(scorer)
        for c in NLI_COLUMNS:
            add_scored(f"{scorer}_{c}", group, normalize=False, allowed=allowed)
        SCORES[f"{scorer}_evid"] = {p: 1 - v for p, v in SCORES[f"{scorer}_full_N"].items()}  # P(không trung tính)
        add_scored(f"{scorer}_evid", group, allowed=allowed)
FEATURES = pd.DataFrame(frame)
for column in [c for cs in FEATURE_GROUPS.values() for c in cs if scorer_of(c) and c in FEATURES]:
    present = FEATURES[column].notna().groupby(FEATURES["is_test"]).mean()
    if len(present) == 2 and abs(present[True] - present[False]) > 0.02:
        raise ValueError(f"Cột {column} có tỷ lệ thiếu khác nhau giữa train và test ({present.to_dict()}): nguy cơ rò nhãn.")
if not (FEATURES["gid"].diff().fillna(0) >= 0).all():
    raise ValueError("Dòng của mỗi claim phải liền nhau.")
print(f"Bảng feature: {len(FEATURES):,} dòng × {len(FEATURES.columns)} cột; nhóm:",
      {g: len(c) for g, c in sorted(FEATURE_GROUPS.items())})
