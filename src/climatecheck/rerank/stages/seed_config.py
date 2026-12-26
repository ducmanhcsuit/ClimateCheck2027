# ---------- "mlft_s127", "mlft_s227": đúng "mlft", chỉ đổi seed tinh chỉnh MiniLM ----------
# Đăng ký trước trong PROGRESS.md (2026-12-27). Không dùng để chọn seed hay cấu hình.
VERSION = "5.13.0"
MLFT_SEEDS = (127, 227)
SEED_MAX_LANG_DROP = 0.003  # phép so chính: trung bình hai seed mới so với mt2_de, Δ T1 TB có CI 95% trên 0 và không ngôn ngữ nào giảm quá mức này
MLFT_SEED_RUN = []
for s in MLFT_SEEDS:
    seed_features = BR + ["mt2de", "prior_mt2de", f"mlft_s{s}"]
    EXPERIMENTS |= {
        f"ltr_mlft_s{s}":    dict(ranker="lgbm", features=seed_features, label="A", seeds=10, t2="nliFT", base="ltr_mt2_de"),
        f"logreg_mlft_s{s}": dict(ranker="logreg", features=seed_features, label="A", t2="nliFT", base="logreg_mt2_de"),
        f"mlft_s{s}":        dict(ranker="ens", members=[f"ltr_mlft_s{s}", f"logreg_mlft_s{s}"], t2="stack_llm", base="mt2_de"),
    }
    MLFT_SEED_RUN += [f"ltr_mlft_s{s}", f"logreg_mlft_s{s}", f"mlft_s{s}"]
RUN_EXPERIMENTS = [n for n in RUN_EXPERIMENTS if n not in {"ltr_mt2sub", "logreg_mt2sub", "mt2_late"}] + MT2_DE_RUN + MLFT_RUN + MLFT_SEED_RUN
EXPORT_EXPERIMENTS = ["mlft"]  # hai bản seed mới không nộp
