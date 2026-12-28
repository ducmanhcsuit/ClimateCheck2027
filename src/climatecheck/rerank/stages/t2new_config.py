# ---------- "final_t2": thứ hạng của final_full, stack Task 2 dùng điểm q27c và dlft thay cho q9c. Các thí nghiệm khác đúng như phiên F của notebook 08 ----------
# Đăng ký trước trong PROGRESS.md (2026-12-28).
VERSION = "5.23.0"
RUN_FINAL, RUN_MLFT_FULL, RUN_FINAL_FULL = "mlft", True, True
T2NEW_FILES = ["q27c.jsonl", "dlft.jsonl"]  # tên tệp điểm trong output của notebook 17 và 18; mỗi dòng {"pair": [lang, claim, abstract], "p": [S, R, NEI]}
T2NEW_LABELERS = {"final_t2": ["q27c", "dlft"], "final_q27": ["q27c"]}  # thí nghiệm -> các cột điểm; thí nghiệm đầu là phép so chính
T2NEW_MAX_DROP = 0.003  # quy tắc: so với final_full, Δ T2 e2e TB có CI 95% trên 0 và không ngôn ngữ nào giảm quá mức này
T2NEW_ANCHOR = {"T1 ar": .4306, "T1 de": .4614, "T2 ar": .5559, "T2 de": .5648}  # final_full ở phiên F (v5.12.0); {} = không kiểm (mock)
