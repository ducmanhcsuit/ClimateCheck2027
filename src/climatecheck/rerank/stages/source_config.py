# ---------- "src_*", "nce_*": bỏ từng nguồn tín hiệu truy hồi khỏi thứ hạng của cấu hình chính (mlft_full) ----------
# Đăng ký trước trong PROGRESS.md (2026-12-27). Chỉ để viết paper, không dùng để chọn cấu hình.
VERSION = "5.17.0"
SOURCE_RUN_ID = "cc27-v5.10.0-E4-20261226T112518166953Z"  # lượt notebook 08 đã ghi bảng feature (phiên D) · "": chấp nhận lượt bất kỳ
SOURCE_REFERENCE = {"ar": .4306, "de": .4614}             # T1 OOF của mlft_full ở lượt đó
SOURCE_TOLERANCE = .002
SOURCE_MARGIN = .005  # biên để viết "đóng góp riêng, nếu có, nhỏ hơn 0,005"
SOURCE_SEEDS = 10     # số seed LightGBM, như mlft_full

# Nguồn của từng danh sách truy hồi. "lex": khớp từ · "dense": vector · "orig": truy vấn là claim gốc · "trans": truy vấn là bản dịch
# (hoặc văn bản LLM sinh từ claim gốc và bản dịch). graph_ppr gieo từ top 20 BM25 và thực thể khớp chuỗi nên thuộc "lex".
SOURCE_BRANCHES = {
    "bm25_prf": "lex trans", "splade": "lex trans", "hyde_bm25": "lex trans", "graph_ppr": "lex trans",
    "jina_en": "dense trans", "qwen_en": "dense trans", "hyde": "dense trans", "multi_query": "dense trans",
    "decomposition": "dense trans", "colbertv2": "dense trans", "jina_orig": "dense orig", "qwen_orig": "dense orig"}
SOURCE_DROPS = {"src_all": "", "src_no_lex": "lex", "src_no_dense": "dense", "src_no_orig": "orig", "src_no_trans": "trans", "src_no_ret": "ret",
                "nce_all": "ce", "nce_no_lex": "ce lex", "nce_no_dense": "ce dense", "nce_no_orig": "ce orig", "nce_no_trans": "ce trans"}
SOURCE_MAIN = ["src_no_lex", "src_no_dense", "src_no_orig", "src_no_trans"]
SOURCE_LEVEL = 100 - 5 / len(SOURCE_MAIN)
SOURCE_ORDER = ["src_all", *SOURCE_MAIN, "nce_all", "src_no_ret", "nce_no_lex", "nce_no_dense", "nce_no_orig", "nce_no_trans"]  # hết giờ thì bỏ từ cuối
RUN_EXPERIMENTS, EXPORT_EXPERIMENTS = [], []  # stage source_table điền, sau khi biết cột của bảng
