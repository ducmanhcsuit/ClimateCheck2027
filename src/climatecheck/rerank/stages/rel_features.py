# Nhóm "llm_rel": điểm thô, z-score, hạng phần trăm và khoảng cách tới điểm cao nhất, như mọi scorer khác. Cặp ngoài top 30 là NaN.
add_scored("llmrel_exp", "llm_rel", allowed={(k, i) for k, items in REL_PAIRS.items() for i in items})
FEATURES = pd.DataFrame(frame)
present = FEATURES["llmrel_exp"].notna().groupby(FEATURES["gid"]).sum()
if present.nunique() != 1 or present.iloc[0] != REL_POOL:
    raise ValueError(f"Mỗi claim phải có đúng {REL_POOL} cặp có điểm llm_rel: {present.value_counts().to_dict()}")
print("Nhóm llm_rel:", FEATURE_GROUPS["llm_rel"])
