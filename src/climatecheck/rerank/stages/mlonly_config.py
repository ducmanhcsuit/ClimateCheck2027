# ---------- "ml_only", "ml_rest": lặp lại trên E4 ablation 4 cột MiniLM của bản dịch thứ hai (L29) ----------
# Đăng ký trước trong PROGRESS.md (2026-12-27). Chỉ để đọc kết quả cho paper, không dùng để chọn cấu hình.
VERSION = "5.14.0"
ML_COLUMNS = [f"minilm_mt2de{part}" for part in ("", "__z", "__rk", "__gap")]
EXPERIMENTS |= {
    "ltr_ml_only":    dict(ranker="lgbm", features=BR + ML_COLUMNS, label="A", seeds=10, t2="nliFT", base="ltr_br_s10"),
    "logreg_ml_only": dict(ranker="logreg", features=BR + ML_COLUMNS, label="A", t2="nliFT", base="logreg_v4_br"),
    "ml_only":        dict(ranker="ens", members=["ltr_ml_only", "logreg_ml_only"], t2="nliFT", base="br_s10"),
    "ltr_ml_rest":    dict(ranker="lgbm", features=BR + ["mt2de", "prior_mt2de"], drop=ML_COLUMNS, label="A", seeds=10, t2="nliFT", base="ltr_br_s10"),
    "logreg_ml_rest": dict(ranker="logreg", features=BR + ["mt2de", "prior_mt2de"], drop=ML_COLUMNS, label="A", t2="nliFT", base="logreg_v4_br"),
    "ml_rest":        dict(ranker="ens", members=["ltr_ml_rest", "logreg_ml_rest"], t2="nliFT", base="br_s10"),
}
RUN_EXPERIMENTS = ([n for n in RUN_EXPERIMENTS if n not in {"ltr_mt2sub", "logreg_mt2sub", "mt2_late"}] + MT2_DE_RUN + MLFT_RUN
                   + ["ltr_ml_only", "logreg_ml_only", "ml_only", "ltr_ml_rest", "logreg_ml_rest", "ml_rest"])
EXPORT_EXPERIMENTS = ["mlft"]  # hai cấu hình ablation không nộp
