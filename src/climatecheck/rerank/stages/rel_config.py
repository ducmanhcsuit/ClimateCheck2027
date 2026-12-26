# ---------- "mlft_rel": thêm vào "mlft" điểm mức bằng chứng 0-9 do một LLM chấm cho top 30 ----------
# Đăng ký trước trong PROGRESS.md (2026-12-24; nền đổi từ mt2 sang mlft ngày 2026-12-26, trước khi có số). Hằng số ở đây cũng ghi đè được từ ô CONFIG.
VERSION = "5.11.1"
REL_MODEL = ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18")  # nạp theo T2S_QUANT (nf4), lô T2S_BATCH
REL_POOL = 30            # top N của cascade học được (OOF trên train), cùng quy tắc cho train và test
REL_GATE_FILE = ""       # "": tệp đi kèm mã nguồn (rerank/data/llm_gate_pairs.json)
REL_REQUIRE_GATE = True  # False chỉ để thử mã: kết quả khi đó không hợp lệ theo đăng ký
REL_GATE_MIN, REL_GATE_LOW = .60, .55  # ĐẠT khi xác suất thắng ≥ 0.60 và cận dưới CI 90% > 0.55
REL_MAX_LANG_DROP = 0.003  # quy tắc nhận: so với mlft, Δ T1 TB có CI 95% trên 0 và không ngôn ngữ nào giảm quá mức này
EXPERIMENTS |= {
    "ltr_mlft_rel":    dict(ranker="lgbm", features=BR + ["mt2de", "prior_mt2de", "mlft", "llm_rel"], label="A", seeds=10, t2="nliFT", base="ltr_mlft"),
    "logreg_mlft_rel": dict(ranker="logreg", features=BR + ["mt2de", "prior_mt2de", "mlft", "llm_rel"], label="A", t2="nliFT", base="logreg_mlft"),
    "mlft_rel":        dict(ranker="ens", members=["ltr_mlft_rel", "logreg_mlft_rel"], t2="stack_llm", base="mlft"),
}
RUN_EXPERIMENTS = [n for n in RUN_EXPERIMENTS if n not in {"ltr_mt2sub", "logreg_mt2sub", "mt2_late"}] + MT2_DE_RUN + MLFT_RUN + ["ltr_mlft_rel", "logreg_mlft_rel", "mlft_rel"]
EXPORT_EXPERIMENTS = ["mlft", "mlft_rel"]
