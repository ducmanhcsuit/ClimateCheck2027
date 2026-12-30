# ---------- "mlft_full_deep127", "mlft_full_deep227": đúng "mlft_full", chỉ đổi vùng hạng lấy negative khi tinh chỉnh MiniLM ----------
# Đăng ký trước trong PROGRESS.md (2026-12-28).
VERSION = "5.21.0"
NEG_WINDOWS = {"deep": (100, 280), "top": (0, 50)}  # mốc của "mlft" là FT_NEG_RANKS = (20, 200)
NEG_SEEDS = (127, 227)
NEG_FULL = "deep"  # chỉ vùng này được xét đưa vào tổ hợp; "top" chỉ đo khi đứng riêng
NEG_NAMES = [f"{w}{s}" for w in NEG_WINDOWS for s in NEG_SEEDS]
NEG_RUN = []
for s in NEG_SEEDS:
    for m in ("ltr", "logreg"):
        spec = EXPERIMENTS[f"{m}_mlft_full"]
        if "mlft" not in spec["features"]:
            raise ValueError("mlft_full không còn nhóm mlft")
        EXPERIMENTS[f"{m}_mlft_full_{NEG_FULL}{s}"] = spec | {"features": [f"mlft_{NEG_FULL}{s}" if g == "mlft" else g for g in spec["features"]],
                                                             "base": f"{m}_mlft_full"}
    EXPERIMENTS[f"mlft_full_{NEG_FULL}{s}"] = dict(ranker="ens", members=[f"{m}_mlft_full_{NEG_FULL}{s}" for m in ("ltr", "logreg")], t2="stack_llm", base="mlft_full")
    NEG_RUN += [f"ltr_mlft_full_{NEG_FULL}{s}", f"logreg_mlft_full_{NEG_FULL}{s}", f"mlft_full_{NEG_FULL}{s}"]
RUN_EXPERIMENTS = [n for n in RUN_EXPERIMENTS if n not in {"ltr_mt2sub", "logreg_mt2sub", "mt2_late"}] + MT2_DE_RUN + MLFT_RUN + MLFT_FULL_RUN + NEG_RUN
EXPORT_EXPERIMENTS = ["mlft_full"]  # các bản mới không nộp
