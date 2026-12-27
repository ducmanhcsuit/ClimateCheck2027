# Danh sách cột phải bỏ của từng scorer chỉ biết được sau stage features: mọi cột tính từ điểm của scorer đó, kể cả trên bản dịch thứ hai.
AB_DROPPED = {}
for n, scorers in AB_SCORERS.items():
    for m in ("ltr", "logreg"):
        spec = EXPERIMENTS[f"{m}_{n}"]
        cols = dict.fromkeys(c for g in spec["features"] for c in FEATURE_GROUPS.get(g, [g]))
        spec["drop"] = AB_DROPPED[n] = [c for c in cols if c in FEATURES.columns and scorer_of(c) in scorers]
        if {scorer_of(c) for c in spec["drop"]} != set(scorers):
            raise ValueError(f"{n}: không tìm thấy cột của {scorers}")
print("Số cột bị bỏ theo scorer:", {n: len(c) for n, c in AB_DROPPED.items()}, flush=True)
