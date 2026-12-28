# ---------- "ml_open": br_s10 thêm 4 cột MiniLM chấm trên bản dịch của mô hình mở; "ml_only": cùng thiết kế với bản dịch Claude ----------
# Đăng ký trước trong PROGRESS.md (2026-12-28). Chỉ để đọc kết quả cho paper, không dùng để chọn cấu hình.
VERSION = "5.22.0"
OPEN_MT_FILES = {}  # {}: hai tệp đi kèm mã nguồn (rerank/data/claims_<lang>_open.json); hoặc {"ar": đường dẫn, "de": đường dẫn}
OPEN_LEVEL = 97.5   # chừa một phép so cho mô hình dịch thứ hai
OPEN_SETS = {"open": "minilm_open", "only": "minilm_mt2de"}
for tag, column in OPEN_SETS.items():
    four = [f"{column}{part}" for part in ("", "__z", "__rk", "__gap")]
    EXPERIMENTS |= {
        f"ltr_ml_{tag}":    dict(ranker="lgbm", features=BR + four, label="A", seeds=10, t2="nliFT", base="ltr_br_s10"),
        f"logreg_ml_{tag}": dict(ranker="logreg", features=BR + four, label="A", t2="nliFT", base="logreg_v4_br"),
        f"ml_{tag}":        dict(ranker="ens", members=[f"ltr_ml_{tag}", f"logreg_ml_{tag}"], t2="nliFT", base="br_s10"),
    }
RUN_EXPERIMENTS = ([n for n in RUN_EXPERIMENTS if n not in {"ltr_mt2sub", "logreg_mt2sub", "mt2_late"}] + MT2_DE_RUN + MLFT_RUN
                   + [n for tag in OPEN_SETS for n in (f"ltr_ml_{tag}", f"logreg_ml_{tag}", f"ml_{tag}")])
EXPORT_EXPERIMENTS = ["mlft"]  # hai cấu hình ablation không nộp
