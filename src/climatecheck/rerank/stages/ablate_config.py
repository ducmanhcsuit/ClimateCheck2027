# ---------- "ab_*": bỏ mọi feature của một nguồn tín hiệu khỏi thứ hạng của cấu hình chính (mlft_full) ----------
# Đăng ký trước trong PROGRESS.md (2026-12-27). Chỉ để viết paper, không dùng để chọn cấu hình.
VERSION = "5.15.0"
AB_GROUPS = {"ab_prior": ("prior", "prior_mt2de"), "ab_branches": ("branches",)}  # bỏ theo nhóm feature
AB_SCORERS = {"ab_minilm": ("minilm", "mlft"), "ab_bge": ("bge0", "bgeft"), "ab_nli": ("nli0", "nliFT"), "ab_qwen": ("qwen4",)}  # bỏ theo scorer, trên cả hai bản dịch
AB_NAMES = [*AB_GROUPS, *AB_SCORERS]
AB_LEVEL = 100 - 5 / len(AB_NAMES)
AB_RUN = []
for n in AB_NAMES:
    for m, ranker in (("ltr", "ltr_mlft_full"), ("logreg", "logreg_mlft_full")):
        full = EXPERIMENTS[ranker]
        EXPERIMENTS[f"{m}_{n}"] = full | {"features": [g for g in full["features"] if g not in AB_GROUPS.get(n, ())], "base": ranker}
    EXPERIMENTS[n] = dict(ranker="ens", members=[f"ltr_{n}", f"logreg_{n}"], t2="nliFT", base="mlft_full")
    AB_RUN += [f"ltr_{n}", f"logreg_{n}", n]
RUN_EXPERIMENTS = [n for n in RUN_EXPERIMENTS if n not in {"ltr_mt2sub", "logreg_mt2sub", "mt2_late"}] + MT2_DE_RUN + MLFT_RUN + MLFT_FULL_RUN + AB_RUN
EXPORT_EXPERIMENTS = ["mlft_full"]  # các bản bỏ nhóm không nộp
