# Thêm cột của dòng (ngôn ngữ kia, cùng claim_id, cùng bài). Chỉ là điểm mô hình, không có nhãn; dòng không có bản đối ứng nhận NaN.
OTHER = {"ar": "de", "de": "ar"}
row_at = {p: j for j, p in enumerate(row_keys)}
partner = np.asarray([row_at.get(((OTHER[k[0]], k[1]), i), -1) for k, i in row_keys])
own_scores = [f"{n}{s}" for n in ("rel27", BI_BASE) for s in ("", "__z", "__rk", "__gap")]
shown = [c for c in FULL_COLUMNS if c.startswith(SCORERS) or c in MERGED] + own_scores
values = FEATURES[shown].to_numpy("float32")
mirrored = np.where((partner >= 0)[:, None], values[partner], np.float32(np.nan))
both = {f"bi_{n}": np.nanmean(np.where(np.isnan(p := np.stack([FEATURES[n].to_numpy("float32"), mirrored[:, shown.index(n)]])).all(0), 0, p), axis=0) for n in ("rel27", BI_BASE)}
for n in ("rel27", BI_BASE):  # chỗ cả hai ngôn ngữ đều không có điểm vẫn là NaN
    both[f"bi_{n}"][np.isnan(FEATURES[n].to_numpy("float32")) & np.isnan(mirrored[:, shown.index(n)])] = np.nan
fresh = pd.DataFrame(mirrored, columns=[f"o_{c}" for c in shown], index=FEATURES.index)
FEATURES = pd.concat([FEATURES, fresh, pd.DataFrame(both, index=FEATURES.index).astype("float32")], axis=1)
del values, mirrored
add_experiment("bi_rows", [*FULL_COLUMNS, *own_scores, *fresh.columns, *both, "prior", "prior_mt2de"])
RUN_EXPERIMENTS[:] = [n for n in RUN_EXPERIMENTS if n.endswith("bi_rows")]
VALIDATION["bi_table"] = {"mirrored_columns": shown, "rows_with_partner": float((partner >= 0).mean())}
print(f"Cột nhìn sang ngôn ngữ kia: {len(shown)}; {VALIDATION['bi_table']['rows_with_partner']:.1%} số dòng có bản đối ứng", flush=True)
