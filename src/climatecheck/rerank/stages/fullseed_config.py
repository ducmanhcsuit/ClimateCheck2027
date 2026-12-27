# ---------- "mlft_full_s127", "mlft_full_s227": đúng "mlft_full", chỉ đổi seed tinh chỉnh MiniLM (chạy sau seed_config) ----------
# Đăng ký trước trong PROGRESS.md (2026-12-27). Không dùng để chọn seed hay cấu hình.
VERSION = "5.16.0"
FULL_SEED_MAX_DE_DROP = 0.003  # như quy tắc của mlft_full: Δ T1 AR có CI 95% trên 0 và T1 DE không giảm quá mức này
FULL_SEED_RUN = []
for s in MLFT_SEEDS:
    for m in ("ltr", "logreg"):
        old = f"{m}_mlft_s{s}"
        EXPERIMENTS[f"{m}_mlft_full_s{s}"] = EXPERIMENTS[old] | {"features": EXPERIMENTS[old]["features"] + ["mt2_full"], "base": old}
    EXPERIMENTS[f"mlft_full_s{s}"] = dict(ranker="ens", members=[f"ltr_mlft_full_s{s}", f"logreg_mlft_full_s{s}"], t2="stack_llm", base=f"mlft_s{s}")
    FULL_SEED_RUN += [f"ltr_mlft_full_s{s}", f"logreg_mlft_full_s{s}", f"mlft_full_s{s}"]
RUN_EXPERIMENTS = RUN_EXPERIMENTS + MLFT_FULL_RUN + FULL_SEED_RUN
EXPORT_EXPERIMENTS = ["mlft_full"]  # hai bản seed mới không nộp
