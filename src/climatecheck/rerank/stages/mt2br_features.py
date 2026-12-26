# Nhóm "mt2_br": hạng, điểm và khoảng cách tới điểm đầu bảng của từng nhánh mới (15 cột). Dòng DE chép đúng giá trị của nhánh cũ,
# nên Δ so với "mlft" chỉ do bản dịch AR. Các dòng DE vừa tính lại chỉ dùng để kiểm tra bước truy hồi có tái lập được nhánh cũ không.
german_rows = frame["lang_ar"] == 0
VALIDATION["mt2_br"] = {"files": {b: str(p) for b, p in MT2BR_FILES.items()}, "de_parity": {}, "coverage_ar": {}}
for b, old in MT2BR_SOURCE.items():
    rank, score, gap = read_branch(MT2BR_FILES[b], {k: g for g, k in enumerate(CLAIM_ORDER)}, pair_codes[pair_order], pair_order)
    old_rank = np.expm1(BRANCH_FEATURES[f"br_{old}__rank"])
    head = german_rows & (np.nan_to_num(old_rank, nan=1e9) < 50.5)
    VALIDATION["mt2_br"]["de_parity"][b] = round(float((np.nan_to_num(rank[head], nan=1e9) <= 60).mean()), 4)
    VALIDATION["mt2_br"]["coverage_ar"][b] = {"cũ": round(float((~np.isnan(old_rank[~german_rows])).mean()), 4), "mt2": round(float((~np.isnan(rank[~german_rows])).mean()), 4)}
    for part, values in (("rank", np.log1p(rank)), ("score", score), ("gap", gap)):
        add(f"mt2br_{b}__{part}", np.where(german_rows, BRANCH_FEATURES[f"br_{old}__{part}"], values), "mt2_br")
FEATURES = pd.DataFrame(frame)
print("mt2_br:", len(FEATURE_GROUPS["mt2_br"]), "cột · DE tái lập nhánh cũ:", VALIDATION["mt2_br"]["de_parity"],
      "· độ phủ AR:", json.dumps(VALIDATION["mt2_br"]["coverage_ar"], ensure_ascii=False), flush=True)
low = {b: v for b, v in VALIDATION["mt2_br"]["de_parity"].items() if v < MT2BR_MIN_PARITY}
if low:
    raise ValueError(f"Nhánh tính lại trên claim DE khác nhánh cũ dù cùng câu truy vấn: {low}. Bước truy hồi không giống notebook 01/02/04.")
