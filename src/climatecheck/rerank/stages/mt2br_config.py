# ---------- "mlft_br": thêm vào "mlft" hạng và điểm của 5 nhánh truy hồi chạy trên bản dịch AR thứ hai ----------
# Đăng ký trước trong PROGRESS.md (2026-12-24; nền đổi từ mt2 sang mlft ngày 2026-12-26, trước khi có số). Pool và mọi feature cũ giữ nguyên.
VERSION = "5.11.1"
MT2BR_SOURCE = {"bm25_prf": "bm25_prf", "splade": "splade", "colbertv2": "colbertv2", "jina_en": "jina_en", "qwen_en": "qwen_en"}  # nhánh mới "<tên>_mt2" -> nhánh cũ
MT2BR_MAX_DE_DROP = 0.003   # quy tắc nhận: so với mlft, Δ T1 AR có CI 95% trên 0 và T1 DE không giảm quá mức này
MT2BR_MIN_PARITY = 0.95     # claim DE được tìm lại bằng đúng câu cũ: tỷ lệ cặp top 50 cũ còn trong top 60 mới phải đạt mức này
EXPERIMENTS |= {
    "ltr_mlft_br":    dict(ranker="lgbm", features=BR + ["mt2de", "prior_mt2de", "mlft", "mt2_br"], label="A", seeds=10, t2="nliFT", base="ltr_mlft"),
    "logreg_mlft_br": dict(ranker="logreg", features=BR + ["mt2de", "prior_mt2de", "mlft", "mt2_br"], label="A", t2="nliFT", base="logreg_mlft"),
    "mlft_br":        dict(ranker="ens", members=["ltr_mlft_br", "logreg_mlft_br"], t2="stack_llm", base="mlft"),
}
RUN_EXPERIMENTS = [n for n in RUN_EXPERIMENTS if n not in {"ltr_mt2sub", "logreg_mt2sub", "mt2_late"}] + MT2_DE_RUN + MLFT_RUN + ["ltr_mlft_br", "logreg_mlft_br", "mlft_br"]
EXPORT_EXPERIMENTS = ["mlft", "mlft_br"]
