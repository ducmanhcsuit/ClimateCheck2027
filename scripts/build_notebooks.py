"""Sinh các notebook độc lập của V5 từ src/climatecheck: 00-08 là pipeline, từ 09 là các thí nghiệm riêng.

    python scripts/build_notebooks.py            ghi lại notebooks/*.ipynb
    python scripts/build_notebooks.py --check    chỉ kiểm tra notebook có khớp mã nguồn không

Sửa mã ở src/climatecheck rồi chạy lại script này, không sửa trực tiếp trong notebook. Mỗi notebook chứa sẵn đúng những module nó
cần (dò theo câu import), nên chỉ cần tải một tệp .ipynb lên Kaggle."""
import ast
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE, TARGET = ROOT / "src", ROOT / "notebooks"
REMOTE = "/tmp/cc27_src"  # ngoài /kaggle/working để mã không lẫn vào output
HF, SK = "transformers>=4.56.2,<6", "scikit-learn>=1.2"

RERANK_INPUTS = ["Output notebook 00, 01, 02, 03, 04, 05 và 06, đúng các bản đã gắn cho notebook 08",
                 "Output notebook 08 của **phiên D** hoặc phiên A (thư mục `cc27-cache`, có sẵn trọng số `mlft`), chỉ gắn **một** bản"]
# Notebook 17 và 18 chỉ đọc các tệp này, không import mã rerank: cặp cần chấm và điểm q9c, bản dịch Claude, nguyên văn prompt Task 2.
LABELING_DATA = [f"climatecheck/rerank/{n}" for n in ("data/t2_q9.json", "data/claims_ar_mt2.json", "data/claims_de_mt2.json", "stages/task2.py")]

NOTEBOOKS = {
    "00_shared_preprocessing": dict(
        title="00 · Shared Preprocessing", module="climatecheck.preprocessing.build_shared", gpu=False,
        requires=[HF, "sentencepiece>=0.2,<1", "protobuf>=3.20", "pyarrow>=14"],
        purpose="Đọc dữ liệu chính thức **một lần**, chuẩn hóa, dịch claim và chia 5 fold theo `claim_id`. Mọi notebook sau dùng đúng bản này.",
        inputs=["Dữ liệu cuộc thi: corpus 394.269 abstract và claim train/test của AR, DE",
                "*(nên có)* output notebook V4.4, để dùng lại bản dịch NLLB cũ"],
        outputs=[("shared/corpus.parquet", "abstract_id, tiêu đề, văn bản, năm, số trích dẫn, thực thể OpenAlex"),
                 ("shared/claims.parquet", "claim gốc, bản dịch thống nhất, split, fold"),
                 ("shared/judgments.parquet", "nhãn train"), ("shared/shared_manifest.json", "`shared_key` nhận diện phiên bản dữ liệu")],
        accelerator="None (CPU) khi gắn output V4.4; GPU T4 x2 và Internet nếu phải dịch lại",
        time="≈ 5 phút nếu có sẵn bản dịch; ≈ 20–30 phút nếu phải dịch lại",
        notes="Chạy xong thì **không chạy lại** trừ khi đổi dữ liệu. Nếu `shared_key` đổi, notebook 06 sẽ từ chối các nhánh cũ.",
        config=[("TIME_BUDGET_HOURS", 11.0, "quá ngân sách thì dừng sạch, giữ phần đã tính"),
                ("CORPUS_FILES", [], "để trống: tự tìm trong /kaggle/input"), ("CLAIM_FILES", {}, "để trống: tự tìm")],
        show='import json\nfrom pathlib import Path\nprint(Path(work, "shared/shared_manifest.json").read_text(encoding="utf-8"))'),
    "01_sparse_retrieval": dict(
        title="01 · Sparse Retrieval", module="climatecheck.retrieval.sparse", gpu=True, requires=[HF, SK, "scipy>=1.10", "pyarrow>=14"],
        purpose="Tìm theo từ khóa bằng bản dịch tiếng Anh.",
        inputs=["Output notebook 00"],
        outputs=[("branches/bm25.parquet, bm25_rare.parquet", "hai nhánh BM25 của V4 (bắt buộc cho notebook 06)"),
                 ("branches/bm25_prf.parquet", "BM25 mở rộng truy vấn kiểu RM3 từ top 10 của chính nó"),
                 ("branches/splade.parquet", "SPLADE (`Splade_PP_en_v2`, Apache-2.0)"), ("splade_index/, bm25-*.sqlite", "chỉ mục, dùng lại được")],
        time="≈ 0,5–1 giờ, phần lớn là lập chỉ mục SPLADE",
        notes="Không có GPU thì bỏ `\"splade\"` khỏi `RETRIEVERS`; ba nhánh còn lại chạy bằng CPU trong vài phút.",
        config=[("RETRIEVERS", ["bm25", "bm25_rare", "bm25_prf", "splade"], "bm25 và bm25_rare là bắt buộc"),
                ("PRF_DOCS", 10, ""), ("PRF_TERMS", 20, ""), ("PRF_ALPHA", 0.5, "trọng số truy vấn gốc"),
                ("TIME_BUDGET_HOURS", 11.0, "")], show="branches"),
    "02_dense_retrieval": dict(
        title="02 · Dense Retrieval", module="climatecheck.retrieval.dense", gpu=True, requires=[HF, "safetensors>=0.4", "pyarrow>=14"],
        purpose="Tìm theo nghĩa bằng ba encoder, mỗi encoder tìm bằng claim gốc (`_orig`) và bản dịch (`_en`).",
        inputs=["Output notebook 00", "*(nên có)* Dataset vector corpus đã mã hóa sẵn (xem `scripts/package_vectors.py`): đỡ được phần lâu nhất"],
        outputs=[("branches/{e5,jina,qwen}_{orig,en}.parquet", "e5 và jina là bắt buộc cho notebook 06"),
                 ("vectors/<encoder>/", "vector corpus, dùng lại ở notebook 05 và 07")],
        time="≈ 4–7 giờ khi mã hóa cả ba encoder từ đầu; ≈ 10 phút khi đã có vector",
        notes="Corpus được mã hóa theo khối 4.096 abstract. Hết ngân sách thì gắn output của phiên này làm Input và chạy lại.",
        config=[("ENCODERS", ["e5", "jina", "qwen"], "muốn chia nhiều phiên: chạy từng encoder, xem README"),
                ("VIEWS", ["orig", "en"], ""), ("TIME_BUDGET_HOURS", 11.0, "")], show="branches"),
    "03_graph_retrieval": dict(
        title="03 · Graph Retrieval", module="climatecheck.retrieval.graph", gpu=False, requires=[SK, "scipy>=1.10", "pyarrow>=14"],
        purpose="Nối abstract với thực thể (từ khóa, khái niệm, chủ đề OpenAlex) rồi lan truyền từ claim bằng Personalized PageRank.",
        inputs=["Output notebook 00", "*(tùy chọn)* output notebook 01, để dùng lại chỉ mục BM25"],
        outputs=[("branches/graph_ppr.parquet", "thứ hạng theo PageRank")],
        time="≈ 10–20 phút, **chỉ cần CPU**",
        notes="Tên thực thể được dò lại trong mọi abstract, nên abstract thiếu metadata OpenAlex vẫn có trong đồ thị.",
        config=[("SEED_DOCS", 20, "số abstract BM25 làm mầm"), ("SEED_SHARE", 0.5, "khối lượng mầm đặt vào abstract; còn lại vào thực thể của claim"),
                ("RESTART", 0.5, "xác suất quay về mầm"), ("MAX_DF", 0.05, "bỏ thực thể có trong hơn 5% corpus")], show="branches"),
    "04_colbert_retrieval": dict(
        title="04 · Late Interaction (ColBERT)", module="climatecheck.retrieval.colbert", gpu=True, requires=[HF, "safetensors>=0.4", "pyarrow>=14"],
        purpose="So khớp từng token của claim với từng token của abstract (MaxSim) bằng ColBERTv2, trên toàn corpus.",
        inputs=["Output notebook 00"],
        outputs=[("branches/colbertv2.parquet", "thứ hạng MaxSim chính xác"), ("colbert_blocks/", "kết quả từng khối, để chạy tiếp")],
        time="≈ 0,5–1,5 giờ",
        notes="Không lưu chỉ mục token (cần khoảng 20 GB): mỗi lô abstract được mã hóa rồi chấm ngay.",
        config=[("QUERY_LENGTH", 48, ""), ("DOC_LENGTH", 300, ""), ("DOC_BATCH", 32, "giảm nếu hết bộ nhớ GPU"), ("TIME_BUDGET_HOURS", 11.0, "")],
        show="branches"),
    "05_generative_retrieval": dict(
        title="05 · Generative Retrieval", module="climatecheck.retrieval.generative", gpu=True,
        requires=[HF, SK, "scipy>=1.10", "safetensors>=0.4", "pyarrow>=14"],
        purpose="LLM (`Qwen3-4B-Instruct-2507`) viết đoạn giả định (HyDE), nhiều cách diễn đạt và mệnh đề con; các văn bản này chỉ dùng để tìm.",
        inputs=["Output notebook 00", "Output notebook 02 (vector jina). Thiếu thì notebook tự mã hóa lại corpus, mất thêm vài giờ"],
        outputs=[("branches/hyde.parquet", "HyDE + jina"), ("branches/hyde_bm25.parquet", "claim lặp 5 lần + đoạn HyDE, tìm bằng BM25 (kiểu Query2doc)"),
                 ("branches/multi_query.parquet, decomposition.parquet", "nhiều truy vấn gộp bằng RRF"), ("generated_queries.json", "văn bản LLM sinh ra")],
        time="≈ 1–2 giờ khi đã có vector jina",
        notes="Prompt chỉ có claim gốc và bản dịch của chính claim đó, không dùng claim của ngôn ngữ kia.",
        config=[("RETRIEVERS", ["hyde", "hyde_bm25", "multi_query", "decomposition"], ""), ("ENCODER", "jina", ""),
                ("N_QUERIES", 4, "số cách diễn đạt"), ("CLAIM_REPEAT", 5, "trọng số claim trong hyde_bm25"), ("LLM_BATCH", 16, "giảm nếu hết bộ nhớ GPU"),
                ("TIME_BUDGET_HOURS", 11.0, "")], show="branches"),
    "06_candidate_fusion": dict(
        title="06 · Candidate Fusion", module="climatecheck.fusion.fuse", gpu=False, requires=[SK, "scipy>=1.10", "pyarrow>=14"],
        purpose="Đọc mọi nhánh, đo đóng góp riêng của từng nhánh và dựng pool cho các thí nghiệm E0–E4.",
        inputs=["Output notebook 00", "Output notebook 01 và 02 (bắt buộc)", "Output notebook 03, 04, 05 (có nhánh nào gắn nhánh đó; thiếu thì thí nghiệm liên quan bị bỏ qua)"],
        outputs=[("pools/{V44,E0…E4}.parquet", "pool ứng viên: 280 ứng viên gốc của V4 + 120 do logistic regression ngoài fold chọn"),
                 ("fusion/branches.csv", "recall và số cặp gold chỉ nhánh đó tìm được"), ("fusion/experiments.csv", "recall từng pool, Δ so với V44 kèm CI 90%")],
        time="≈ 10–30 phút, **chỉ cần CPU**",
        notes="`V44` dựng lại đúng pool của V4.4 (recall ≈ 0,795 AR / 0,840 DE) và là mốc so sánh.",
        config=[("EXPERIMENTS", {"E0": ["sparse", "dense"], "E1": ["sparse", "dense", "graph"], "E2": ["sparse", "dense", "colbert"],
                                 "E3": ["sparse", "dense", "generative"], "E4": ["sparse", "dense", "graph", "colbert", "generative"]}, ""),
                ("EXTEND", 120, "số ứng viên thêm vào pool gốc; giữ bằng nhau để so sánh công bằng"), ("EXCLUDE", [], 'bỏ nhánh theo tên, ví dụ ["hyde"]')],
        show='import pandas as pd\ndisplay(pd.read_csv(work / "fusion/branches.csv"))\ndisplay(pd.read_csv(work / "fusion/experiments.csv"))'),
    "07_adaptive_agent": dict(
        title="07 · Adaptive Retrieval Agent", module="climatecheck.fusion.agent", gpu=True, requires=[HF, SK, "scipy>=1.10", "safetensors>=0.4", "pyarrow>=14"],
        purpose="Với từng claim, LLM đọc các abstract đầu bảng rồi quyết định **đủ bằng chứng** hay **cần tìm thêm**; nếu thiếu thì viết truy vấn mới và tìm lại.",
        inputs=["Output notebook 00", "Output notebook 06", "Output notebook 02 (vector corpus)",
                "Output của mọi nhánh có trong pool `BASE_POOL` (mặc định E4: notebook 01–05), để dựng pool đối chứng"],
        outputs=[("pools/E5.parquet", "pool E4 + ứng viên agent tìm thêm"), ("pools/E5_control.parquet", "cùng số ứng viên thêm nhưng không dùng agent"),
                 ("fusion/agent_decisions.parquet", "quyết định, truy vấn và điểm đọc của từng claim"), ("fusion/agent_report.json", "số liệu so sánh")],
        time="≈ 1–3 giờ",
        notes="Agent có ích khi `E5` hơn `E5_control`; hơn E4 chưa đủ, vì chỉ riêng việc thêm ứng viên đã làm tăng recall. "
              "Xem `share_searched` trong báo cáo: gần 0 hoặc gần 1 nghĩa là `THRESHOLD` không phân biệt được claim nào, cần đổi ngưỡng (chọn theo tỷ lệ này, không theo nhãn).",
        config=[("BASE_POOL", "E4", "đổi thành pool tốt nhất của notebook 06 nếu không chạy đủ 5 nhánh"), ("MAX_ROUNDS", 2, "số lần được tìm thêm"),
                ("READ", 5, "số abstract đọc mỗi vòng"), ("ENOUGH", 2, "số abstract có bằng chứng để coi là đủ"), ("THRESHOLD", 0.5, ""),
                ("ADD", 60, "tối đa số ứng viên thêm cho mỗi claim"), ("LLM_BATCH", 8, "giảm nếu hết bộ nhớ GPU"), ("TIME_BUDGET_HOURS", 11.0, "")],
        show='print((work / "fusion/agent_report.json").read_text(encoding="utf-8"))'),
    "08_rerank_verify_submit": dict(
        title="08 · Rerank, Verify, Submit", module="climatecheck.rerank.run", gpu=True,
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        optional={"RUN_T2_STRONG": ["bitsandbytes>=0.51", "accelerate>=1.1"]},  # chỉ cài khi khóa này bật
        purpose="Chấm và xếp hạng **một** pool bằng phần rerank của V4.4.1, gán nhãn Supports / Refutes / NEI và xuất ZIP nộp bài.",
        inputs=["Output notebook 00 (đã gồm corpus, claim và nhãn, không cần gắn lại dữ liệu cuộc thi)", "Output notebook 06 (pool V44, E0–E4) hoặc 07 (pool E5, E5_control)",
                "Output notebook 01, 02, 03, 04, 05 (thêm 07 với pool E5): hạng và điểm của từng nhánh, cho các thí nghiệm `_br` và `no_*`. Phải đúng phiên bản mà notebook 06 đã đọc",
                "Output notebook V4.4, hoặc output của chính notebook này ở lần chạy trước: thư mục `cc27-cache` giữ mọi điểm đã chấm",
                "Chỉ phiên B: vector jina (`vectors/jina`). Output notebook 02 thường đã có; nếu thiếu, ô chạy báo ngay và cần gắn thêm Dataset vector"],
        outputs=[("submissions-<RUN_ID>.zip", "gói tải về: các ZIP nộp bài `exp_<pool>_<thí nghiệm>.zip` + manifest + dự đoán OOF + log"),
                 ("cc27-cache/", "điểm đã chấm; `cc27-cache/pairs/` lưu theo từng cặp nên pool khác cũng dùng lại được")],
        time="≈ 1,5–2 giờ với pool E4 khi gắn output lượt E4 trước; lâu hơn nếu pool có nhiều cặp chưa chấm",
        notes="Mỗi lần chạy chấm một pool. Các thí nghiệm `_br` chỉ khác thí nghiệm cùng tên không có `_br` ở nhóm feature `branches` (hạng và điểm của các nhánh mới). "
              "`mt2` giữ nguyên pool và mọi feature của `br_s10`, chỉ thêm feature tính từ bản dịch thứ hai của claim Ả Rập (đi kèm notebook, không cần gắn thêm Input). "
              "`mt2_late` học ranker riêng cho mỗi bản dịch rồi trung bình thứ hạng; đây là phép so phụ, chỉ xét khi `mt2` không đạt. "
              "Notebook in sẵn dòng **CẤU HÌNH THEO QUY TẮC** theo các ngưỡng đặt trước. "
              "`COMBO_BASE` bật lượt gộp (`qwenft` + rerank hai lượt); lượt này cần gắn thêm Dataset vector của notebook 02, và có dòng **QUY TẮC LƯỢT GỘP** riêng. "
              "`RUN_MT2_FULL` bật thí nghiệm `mt2_full`, có dòng **QUY TẮC MT2_FULL** riêng; không cần gắn thêm Input. "
              "`RUN_MT2_DE` bật thí nghiệm `mt2_de` (bản dịch thứ hai của claim Đức, đi kèm notebook), có dòng **QUY TẮC MT2_DE** riêng. "
              "`RUN_T2_STRONG` bật thí nghiệm `t2_strong` (thứ hạng của `mt2`, nhãn Task 2 dùng Qwen3-14B 4-bit), có dòng **QUY TẮC T2_STRONG** riêng. "
              "`RUN_T2_Q9` bật thí nghiệm `t2_q9` (thứ hạng của `mt2`, nhãn Task 2 dùng điểm chấm sẵn của Qwen3.5-9B đi kèm notebook, không tốn thêm GPU), có dòng **QUY TẮC T2_Q9** riêng. "
              "`RUN_MLFT` bật thí nghiệm `mlft` (`mt2_de` thêm MiniLM tinh chỉnh trên bản dịch thứ hai; tự chạy kèm `mt2_de`), có dòng **QUY TẮC MLFT** riêng. "
              "`RUN_FINAL` bật lượt gộp cuối (dòng **QUY TẮC FINAL**), `RUN_MLFT_FULL` bật `mlft_full` (dòng **QUY TẮC MLFT_FULL**), `RUN_FINAL_FULL` bật `final_full` (dòng **QUY TẮC FINAL_FULL**). "
              "Các thí nghiệm `no_*` của v5.2.0 vẫn chạy được khi thêm tên vào `RUN_EXPERIMENTS`. "
              "**Chọn cấu hình theo T1 OOF trên train, không theo điểm Codabench.**",
        config=[("POOL_EXPERIMENT", "E4", "V44 · E0 · E1 · E2 · E3 · E4 (notebook 06) · E5 · E5_control (notebook 07)"),
                ("RUN_EXPERIMENTS", ["ltr_ft_nliFT", "ltr_v4", "logreg_v4", "v4_ens_llm", "ltr_v4_br", "logreg_v4_br", "v4_ens_br_llm",
                                     "ltr_br_s10", "br_s10", "ltr_mt2", "logreg_mt2", "mt2", "ltr_mt2sub", "logreg_mt2sub", "mt2_late"],
                 "br_s10: v4_ens_br_llm với 10 seed · mt2: br_s10 thêm feature bản dịch thứ hai · mt2_late: gộp muộn hai bản dịch"),
                ("EXPORT_EXPERIMENTS", ["br_s10", "mt2", "mt2_late"],
                 "thí nghiệm được xuất ZIP: exp_<pool>_<tên>.zip; \"all\" = xuất hết"),
                ("COMBO_BASE", "", "để trống ở lượt mt2 · lượt gộp: \"mt2\", \"mt2_late\" hoặc \"br_s10\", theo dòng CẤU HÌNH THEO QUY TẮC của lượt trước"),
                ("RUN_MT2_FULL", False, "True: chạy thêm mt2_full (BGE, NLI, Qwen3-Reranker trên bản dịch AR thứ hai), so với mt2"),
                ("RUN_MT2_DE", False, "True: chạy thêm mt2_de (bản dịch DE thứ hai cho claim Đức), so với mt2"),
                ("RUN_T2_STRONG", False, "True: chạy thêm t2_strong (LLM gán nhãn Task 2 lớn hơn, cùng thứ hạng với mt2), so với mt2"),
                ("RUN_T2_Q9", False, "True: chạy thêm t2_q9 (nhãn Task 2 từ điểm chấm sẵn của Qwen3.5-9B, cùng thứ hạng với mt2), so với mt2"),
                ("RUN_MLFT", False, "True: chạy thêm mt2_de và mlft (MiniLM tinh chỉnh trên bản dịch thứ hai của AR và DE), so với mt2_de và mt2"),
                ("RUN_FINAL", "", "lượt gộp cuối: \"mlft\" khi combo không đạt, \"mlft_combo\" khi combo đạt; nhãn Task 2 từ điểm chấm sẵn (t2_q9), so với mt2"),
                ("RUN_MLFT_FULL", False, "True: chạy thêm mlft_full (mlft + scorer của mt2_full), so với mlft; cần mlft trong lượt chạy"),
                ("RUN_FINAL_FULL", False, "True: chạy thêm final_full (thứ hạng mlft_full + nhãn của final), so với final; cần RUN_FINAL và RUN_MLFT_FULL"),
                ("ALLOW_COLD_START", False, "True: chấp nhận chạy không có cache (rất lâu)"), ("TIME_BUDGET_HOURS", 11.0, "")],
        # Mỗi phiên là một bộ khóa đã đăng ký trước trong PROGRESS.md. Các phiên độc lập: cùng Input, chạy theo thứ tự nào cũng được.
        phases=[("A", {"RUN_MLFT": True, "RUN_T2_Q9": True}, "mt2_de + mlft + t2_q9, khoảng 3–4 giờ. Chạy trước"),
                ("B", {"COMBO_BASE": "mt2"}, "lượt gộp combo (qwenft + rerank hai lượt), tới 7,5 giờ"),
                ("C", {"RUN_T2_STRONG": True}, "t2_strong (nhãn Task 2 từ Qwen3-14B), khoảng 3,5–4,5 giờ"),
                ("D", {"RUN_FINAL": "mlft", "RUN_MLFT_FULL": True}, "lượt gộp cuối khi phiên B KHÔNG ĐẠT (thứ hạng mlft + nhãn t2_q9), kèm mlft_full"),
                ("E", {"RUN_FINAL": "mlft_combo", "RUN_MLFT_FULL": True}, "lượt gộp cuối khi phiên B ĐẠT (mlft + combo + nhãn t2_q9), kèm mlft_full"),
                ("F", {"RUN_FINAL": "mlft", "RUN_MLFT_FULL": True, "RUN_FINAL_FULL": True}, "như D, thêm final_full (thứ hạng mlft_full + nhãn của final), khoảng 2,5–3 giờ")],
        preflight=True, show="verdict"),
    "09_exp_llm_rel": dict(
        title="09 · Thí nghiệm llm_rel", module="climatecheck.rerank.run_llm_rel", gpu=True,
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2", "bitsandbytes>=0.51", "accelerate>=1.1"],
        purpose="Một LLM chấm mức bằng chứng 0–9 cho top 30 của mỗi claim; điểm này là feature mới cho ranker (thí nghiệm `mlft_rel`). So với `mlft` trên cùng pool và fold.",
        inputs=RERANK_INPUTS,
        outputs=[("submissions/rel_gate-<RUN_ID>.json", "kết quả cổng 400 cặp và điểm từng cặp"),
                 ("submissions-<RUN_ID>.zip", "chỉ có khi qua cổng: ZIP nộp bài của `mlft` và `mlft_rel`, manifest, dự đoán OOF, log"),
                 ("cc27-cache/", "điểm đã chấm; gắn lại làm Input để chạy tiếp nếu hết giờ")],
        time="≈ 15–25 phút nếu không qua cổng; ≈ 9–12 giờ nếu qua cổng, có thể phải chạy tiếp ở phiên thứ hai (57.360 cặp, suy từ tốc độ Qwen3-14B ở phiên C)",
        notes="**Bước 1, cổng:** mô hình chấm 400 cặp đã dùng cho Claude Opus 5.6 (đạt, 0.603) và Qwen3.5-9B (không đạt, 0.530). Cần xác suất thắng ≥ 0.60 và cận dưới CI 90% > 0.55. "
              "Không đạt thì notebook **tự dừng**, không tốn GPU cho bản đủ; đó là kết quả hợp lệ, không phải lỗi. "
              "**Bước 2:** chấm bản đủ, học ranker và in dòng **QUY TẮC MLFT_REL**: Δ T1 TB so với `mlft` có CI 95% trên 0, không ngôn ngữ nào giảm quá 0.003.\n\n"
              "Hết `TIME_BUDGET_HOURS` thì notebook dừng sạch: gắn output của nó làm Input rồi chạy lại, phần đã chấm được bỏ qua. "
              "Đổi `REL_MODEL` là một phép thử mới, cần đăng ký trong `PROGRESS.md` trước khi chạy; không thử nhiều mô hình rồi chọn mô hình qua cổng.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"),
                ("REL_MODEL", ["Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"], "repo và revision của LLM chấm điểm"),
                ("T2S_QUANT", "nf4", "4-bit; \"\" = fp16, chỉ cho mô hình nhỏ"), ("T2S_BATCH", 4, "giảm nếu hết bộ nhớ GPU"),
                ("TIME_BUDGET_HOURS", 9.5, "chừa khoảng 2 giờ cho bước học ranker trong giới hạn 12 giờ của Kaggle")],
        preflight=True, show="conclusion"),
    "10_exp_mt2_br": dict(
        title="10 · Thí nghiệm mt2_br", module="climatecheck.rerank.run_mt2_br", gpu=True, before=("climatecheck.retrieval.mt2_branches", "RETRIEVAL"),
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2", "scipy>=1.10", "safetensors>=0.4"],
        purpose="Chạy lại RM3, SPLADE, ColBERTv2, jina và Qwen3-Embedding với bản dịch thứ hai của claim Ả Rập, rồi thêm hạng và điểm của chúng làm feature (thí nghiệm `mlft_br`). So với `mlft` trên cùng pool và fold.",
        inputs=[*RERANK_INPUTS, "Vector corpus `vectors/jina` và `vectors/qwen`, chỉ mục `splade_index/`: đã nằm trong output notebook 02 và 01. Thiếu vector thì notebook báo ngay"],
        outputs=[("branches/<nhánh>_mt2.parquet", "5 nhánh chạy trên bản dịch thứ hai"),
                 ("submissions-<RUN_ID>.zip", "ZIP nộp bài của `mlft` và `mlft_br`, manifest, dự đoán OOF, log"), ("cc27-cache/", "điểm đã chấm")],
        time="≈ 3–4 giờ (truy hồi ≈ 0,5–1 giờ, trong đó ColBERT mất 19 phút ở lượt cũ; phần rerank ≈ 2–2,5 giờ theo phiên D)",
        notes="Pool và mọi feature cũ giữ nguyên; claim Đức dùng lại giá trị cũ. Notebook tìm lại cả claim Đức bằng câu cũ để kiểm tra bước truy hồi có tái lập nhánh cũ không, lệch thì báo lỗi. "
              "Kết luận ở dòng **QUY TẮC MLFT_BR**: Δ T1 AR so với `mlft` có CI 95% trên 0 và T1 DE không giảm quá 0.003.\n\n"
              "Sàng lọc trên pool A **không đạt, sát ngưỡng** (Δ T1 AR +0.0038, CI 90% [−0.0002, +0.0078]), nên khả năng đạt trên `E4` không cao.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 5.0, "cho bước rerank")],
        before_config=[("ALLOW_ENCODE", False, "True: chấp nhận mã hóa lại corpus khi thiếu vector, thêm vài giờ"), ("DOC_BATCH", 32, "ColBERT; giảm nếu hết bộ nhớ GPU"),
                       ("TIME_BUDGET_HOURS", 6.0, "cho bước truy hồi")],
        preflight=True, show="conclusion"),
    "11_exp_mlft_seed": dict(
        title="11 · Thí nghiệm mlft_seed", module="climatecheck.rerank.run_mlft_seed", gpu=True,
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        purpose="Lặp lại `mlft` với hai seed tinh chỉnh MiniLM khác (127 và 227), mọi thứ khác giữ nguyên, để biết mức tăng của `mlft` có phụ thuộc seed không. Mốc là `mt2_de`.",
        inputs=RERANK_INPUTS,
        outputs=[("submissions-<RUN_ID>.zip", "manifest, dự đoán OOF, log và ZIP của `mlft` để đối chiếu; hai bản seed mới không có ZIP"),
                 ("cc27-cache/", "trọng số và điểm của hai seed mới")],
        time="≈ 4–5 giờ (tinh chỉnh và chấm ≈ 53 phút mỗi seed, suy từ phiên A; còn lại theo phiên D)",
        notes="Kết luận ở dòng **QUY TẮC MLFT_SEED**: trung bình T1 của hai seed mới so với `mt2_de` có CI 95% trên 0 và không ngôn ngữ nào giảm quá 0.003. "
              "Lượt này chỉ kiểm tra độ ổn định: không chọn seed, không đổi cấu hình chính.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 9.0, "")],
        preflight=True, show="conclusion"),
    "12_exp_ml_only": dict(
        title="12 · Thí nghiệm ml_only", module="climatecheck.rerank.run_ml_only", gpu=True,
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        purpose="Lặp lại trên `E4` ablation của bản dịch thứ hai: `ml_only` chỉ thêm 4 cột MiniLM vào `br_s10`, `ml_rest` là `mt2_de` bỏ đúng 4 cột đó.",
        inputs=RERANK_INPUTS,
        outputs=[("submissions-<RUN_ID>.zip", "manifest, dự đoán OOF, log và ZIP của `mlft` để đối chiếu; hai cấu hình ablation không có ZIP"),
                 ("cc27-cache/", "điểm đã chấm, để lượt sau dùng lại")],
        time="≈ 2,5–3,5 giờ (không tinh chỉnh mô hình nào; chủ yếu là bước truy hồi và học ranker, suy từ phiên D)",
        notes="Kết luận ở dòng **QUY TẮC ML_ONLY**, đọc theo hai phép so đã đăng ký, CI 97,5%: `ml_only` − `br_s10` và `mt2_de` − `ml_rest`. "
              "Lượt này chỉ để viết paper: không đổi cấu hình chính.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 9.0, "")],
        preflight=True, show="conclusion"),
    "13_exp_ablate": dict(
        title="13 · Thí nghiệm ablate", module="climatecheck.rerank.run_ablate", gpu=True,
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        inputs=RERANK_INPUTS,
        purpose="Bỏ lần lượt từng nguồn feature (prior, nhánh truy hồi, MiniLM, BGE, NLI, Qwen) khỏi thứ hạng của cấu hình chính `mlft_full`, để có bảng ablation cho paper.",
        outputs=[("submissions-<RUN_ID>.zip", "manifest, dự đoán OOF, log và ZIP của `mlft_full` để đối chiếu; các bản bỏ nhóm không có ZIP"),
                 ("cc27-cache/", "điểm đã chấm, để lượt sau dùng lại")],
        time="≈ 4 giờ (không tinh chỉnh mô hình nào; chủ yếu là học ranker, suy từ phiên D)",
        notes="Kết luận ở sáu dòng **QUY TẮC ABLATE**, CI 99,17%. Chưa phát hiện đóng góp riêng không có nghĩa là nhóm vô ích. Lượt này không đổi cấu hình chính.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 9.0, "")],
        preflight=True, show="conclusion"),
    "14_exp_full_seed": dict(
        title="14 · Thí nghiệm full_seed", module="climatecheck.rerank.run_full_seed", gpu=True,
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        inputs=RERANK_INPUTS,
        purpose="Lặp lại mức tăng của `mlft_full` so với `mlft` với hai seed tinh chỉnh MiniLM khác (127 và 227), để biết nó có phụ thuộc seed không.",
        outputs=[("submissions-<RUN_ID>.zip", "manifest, dự đoán OOF, log và ZIP của `mlft_full` để đối chiếu; các bản seed mới không có ZIP"),
                 ("cc27-cache/", "trọng số và điểm của hai seed mới")],
        time="≈ 5–5,5 giờ (suy từ notebook 11, 4,5 giờ, cộng thêm phần học ranker của `mlft_full`)",
        notes="Kết luận ở dòng **QUY TẮC FULL_SEED**. Dòng QUY TẮC MLFT_SEED phải ra như notebook 11. Lượt này không chọn seed, không đổi cấu hình chính.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 9.0, "")],
        preflight=True, show="conclusion"),
    "15_exp_source_ablation": dict(
        title="15 · Thí nghiệm source_ablation", module="climatecheck.rerank.run_source_ablation", gpu=False,
        requires=[SK, "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08",
                "Output notebook 08 của **phiên D** (v5.10.0): cần `v5_store/features.parquet` và `submissions/manifest-*.json`"],
        purpose="Bỏ lần lượt tín hiệu từ vựng, dense, claim gốc và bản dịch khỏi thứ hạng của cấu hình chính `mlft_full`, khi có và khi không có cross-encoder.",
        outputs=[("submissions-<RUN_ID>.zip", "manifest, top 10 OOF và log; không có ZIP nộp bài")],
        time="≈ 2,5–4 giờ CPU (12 cấu hình; suy từ thời gian học ranker của phiên F)",
        notes="Kết luận ở bốn dòng **QUY TẮC SOURCE**, CI 98,75%. Dòng MỐC mlft_full phải ghi KHỚP. Không dùng GPU, không đổi cấu hình chính.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 10.0, "hết giờ thì bỏ các cấu hình mô tả cuối danh sách")],
        show="from climatecheck.common.launch import submission_table\nfrom climatecheck.rerank.run_source_ablation import summary\nsummary(work)\nsubmission_table(work)"),
    "16_exp_factorial": dict(
        title="16 · Thí nghiệm factorial", module="climatecheck.rerank.run_factorial", gpu=False,
        requires=[SK, "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08",
                "Output notebook 08 của **phiên D** (v5.10.0): cần `v5_store/features.parquet` và `submissions/manifest-*.json`"],
        purpose="Bật tắt đủ 16 tổ hợp của bốn họ cross-encoder (MiniLM, BGE, NLI, Qwen3-Reranker) trong `mlft_full`, để biết chúng trùng thông tin nhau tới đâu.",
        outputs=[("submissions-<RUN_ID>.zip", "manifest, top 10 OOF và log; không có ZIP nộp bài")],
        time="≈ 3–4 giờ CPU (16 cấu hình; suy từ thời gian học ranker của notebook 11)",
        notes="Kết luận ở bốn dòng **QUY TẮC FAC**, CI 98,75%. Dòng MỐC mlft_full phải ghi KHỚP. Không dùng GPU, không đổi cấu hình chính.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 10.0, "hết giờ thì bỏ các cấu hình bật hai họ")],
        show="from climatecheck.common.launch import submission_table\nfrom climatecheck.rerank.run_factorial import summary\nsummary(work)\nsubmission_table(work)"),
    "17_exp_t2_llm_large": dict(
        title="17 · Thí nghiệm t2_llm_large", module="climatecheck.labeling.t2_llm_large", gpu=True,
        requires=["pyarrow>=14"], data=LABELING_DATA,
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "*(khi chạy tiếp)* output cũ của chính notebook này"],
        purpose="Chấm lại các cặp của bộ gán nhãn Task 2 bằng Qwen3.6-27B (4-bit, llama.cpp), cùng prompt với Qwen3.5-9B của cấu hình chính.",
        outputs=[("labeling/q27c.jsonl", "xác suất S/R/NEI của 6.046 cặp train và 5.052 cặp test"),
                 ("labeling/manifest_q27c.json", "mô hình, điều kiện hợp lệ, sha256"), ("labeling/server_*.log", "log của llama-server")],
        time="≈ 4–8 giờ GPU, gồm khoảng 15–30 phút build llama.cpp và tải mô hình",
        notes="Trước khi chấm, notebook thử lại 40 cặp bằng Qwen3.5-9B; điểm khác bản đã lưu thì tự dừng. Kết luận đạt hay không được tính tại máy bằng `scripts/llm_gate/t2_new_scores.py`.",
        config=[("TIME_BUDGET_HOURS", 10.5, "hết giờ thì dừng, giữ phần đã chấm"), ("WORKERS", 4, "số cặp chấm song song"), ("LIMIT", 0, "> 0: chỉ để thử mã")],
        show="from climatecheck.labeling.inputs import summary\nsummary(work)"),
    "18_exp_t2_nli_large": dict(
        title="18 · Thí nghiệm t2_nli_large", module="climatecheck.labeling.t2_nli_large", gpu=True,
        requires=[HF, "sentencepiece>=0.2,<1", "protobuf>=3.20", "pyarrow>=14"], data=LABELING_DATA,
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "*(khi chạy tiếp)* output cũ của chính notebook này"],
        purpose="Tinh chỉnh DeBERTa-v3-large (NLI) trên abstract × bản dịch Claude theo 5 fold, xuất xác suất S/R/NEI làm feature cho bộ gán nhãn Task 2.",
        outputs=[("labeling/dlft.jsonl", "xác suất OOF của 6.046 cặp train, trung bình 5 mô hình của 5.052 cặp test"),
                 ("labeling/manifest_dlft.json", "công thức huấn luyện, loss từng fold, sha256"), ("labeling/dlft_fold*.json", "điểm từng fold, để chạy tiếp")],
        time="≈ 3–5 giờ GPU T4 x2",
        notes="Công thức huấn luyện chốt trước, không dò tham số. Kết luận đạt hay không được tính tại máy bằng `scripts/llm_gate/t2_new_scores.py`.",
        config=[("TIME_BUDGET_HOURS", 10.5, "hết giờ thì dừng, giữ các fold đã xong"), ("LIMIT", 0, "> 0: chỉ để thử mã")],
        show="from climatecheck.labeling.inputs import summary\nsummary(work)"),
    "19_exp_mlft_neg": dict(
        title="19 · Thí nghiệm mlft_neg", module="climatecheck.rerank.run_mlft_neg", gpu=True,
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        inputs=RERANK_INPUTS,
        purpose="Tinh chỉnh MiniLM với negative lấy ở vùng hạng sâu ([100, 280)) hoặc ở đầu danh sách ([0, 50)) thay cho [20, 200), mỗi vùng hai seed, để biết negative chưa nhãn ở đầu danh sách có làm hại không.",
        outputs=[("submissions-<RUN_ID>.zip", "manifest (có T1 từng claim của mỗi bản MiniLM), dự đoán OOF, log và ZIP của `mlft_full` để đối chiếu; các bản mới không có ZIP"),
                 ("cc27-cache/", "trọng số và điểm của bốn bản tinh chỉnh mới")],
        time="≈ 6–7 giờ (bốn lần tinh chỉnh và chấm, ≈ 56 phút mỗi lần theo notebook 11; còn lại là truy hồi và học ranker)",
        notes="Kết luận ở dòng **QUY TẮC MLFT_NEG**. Quy tắc nhận vào cấu hình chính so với notebook 14 nên được tính tại máy. Lượt này không tự đổi cấu hình chính.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 10.5, "")],
        preflight=True, show="conclusion"),
    "20_exp_open_mt": dict(
        title="20 · Thí nghiệm open_mt", module="climatecheck.rerank.run_open_mt", gpu=True,
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        inputs=RERANK_INPUTS,
        purpose="Lặp lại `ml_only` với bản dịch của mô hình mở Index-Translate-9B thay cho bản dịch Claude: thêm 4 cột MiniLM vào `br_s10`, để biết mức tăng có cần mô hình đóng không.",
        outputs=[("submissions-<RUN_ID>.zip", "manifest, dự đoán OOF, log và ZIP của `mlft` để đối chiếu; hai cấu hình ablation không có ZIP"),
                 ("cc27-cache/", "điểm đã chấm, để lượt sau dùng lại")],
        time="≈ 2,5–3,5 giờ (không tinh chỉnh mô hình nào; suy từ notebook 12, 2,4 giờ)",
        notes="Bản dịch làm sẵn tại máy bằng `scripts/rerank_trial/mt_index.py`, nằm trong `claims_ar_open.json` và `claims_de_open.json`. "
              "Kết luận ở dòng **QUY TẮC OPEN_MT**, CI 97,5%. Lượt này chỉ để viết paper: không đổi cấu hình chính.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 9.0, "")],
        preflight=True, show="conclusion"),
    "21_exp_final_t2": dict(
        title="21 · Lượt final_t2", module="climatecheck.rerank.run_final_t2", gpu=True,
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        inputs=[*RERANK_INPUTS, "Output notebook 17 (`labeling/q27c.jsonl`) và notebook 18 (`labeling/dlft.jsonl`)"],
        purpose="Giữ nguyên thứ hạng của `final_full`, thay điểm Qwen3.5-9B trong bộ gán nhãn Task 2 bằng điểm Qwen3.6-27B (`q27c`) và DeBERTa-v3-large tinh chỉnh (`dlft`).",
        outputs=[("submissions-<RUN_ID>.zip", "gói tải về: ZIP nộp bài của `final_t2`, `final_q27`, `final_full` và các mốc, manifest, dự đoán OOF, log"),
                 ("cc27-cache/", "điểm đã chấm, để lượt sau dùng lại")],
        time="≈ 2,7 giờ (như phiên F của notebook 08, không chấm mô hình lớn nào)",
        notes="Kết luận ở dòng **QUY TẮC FINAL_T2**, chỉ có giá trị khi mốc `final_full` KHỚP phiên F. `final_q27` (chỉ `q27c`) là mô tả. T1 không đổi so với `final_full`.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 9.0, "")],
        preflight=True, show="conclusion"),
    "22_exp_rel27_rank": dict(
        title="22 · Thí nghiệm rel27: danh sách và quy tắc", module="climatecheck.rerank.run_rel27", gpu=False,
        requires=[SK, "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08",
                "Output notebook 08 của **phiên D** (v5.10.0): cần `v5_store/features.parquet` và `submissions/manifest-*.json`",
                "*(lượt hai)* output lượt một của chính notebook này (`rel27_pairs.json`) và output cuối của notebook 23 (`labeling/rel27.jsonl`)"],
        purpose="Chạy hai lần. Lượt một dựng lại thứ hạng `mlft_full` và xuất danh sách top 20 của mọi claim. Lượt hai xếp lại danh sách đó bằng điểm của Qwen3.6-27B và áp quy tắc nhận.",
        outputs=[("submissions/rel27_pairs.json", "lượt một: 38.240 cặp cần chấm và thứ tự claim"),
                 ("submissions/rel27_ranking.json", "lượt hai, chỉ khi ĐẠT: thứ hạng mới của train (OOF) và test"),
                 ("submissions-<RUN_ID>.zip", "manifest, top 10 OOF và log; không có ZIP nộp bài")],
        time="≈ 20 phút CPU cho lượt một, ≈ 40 phút cho lượt hai (suy từ thời gian học ranker của phiên D)",
        notes="Dòng MỐC mlft_full phải ghi KHỚP. Kết luận của lượt hai ở các dòng **QUY TẮC**, CI 97,5%. Không dùng GPU.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 10.0, "")],
        show="from climatecheck.common.launch import submission_table\nfrom climatecheck.rerank.run_rel27 import summary\nsummary(work)\nsubmission_table(work)"),
    "23_exp_rel27_score": dict(
        title="23 · Thí nghiệm rel27: chấm điểm", module="climatecheck.labeling.rel_llm_large", gpu=True,
        requires=["pyarrow>=14"], data=[*(n for n in LABELING_DATA if "t2_q9" not in n), "climatecheck/rerank/stages/rel_gate.py"],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "Output lượt một của notebook 22 (`rel27_pairs.json`)", "Output notebook 17 (`labeling/q27c.jsonl`)",
                "*(khi chạy tiếp)* output cũ của chính notebook này"],
        purpose="Chấm mức bằng chứng 0–9 cho top 20 của mọi claim bằng Qwen3.6-27B (4-bit, llama.cpp), để xếp lại Task 1.",
        outputs=[("labeling/rel27.jsonl", "điểm của tới 38.240 cặp"), ("labeling/q27c_rel27.jsonl", "xác suất S/R/NEI của các cặp test chưa có trong `q27c`"),
                 ("labeling/interim_rel27.json", "kết quả ở điểm dừng giữa kỳ"), ("labeling/manifest_rel27.json", "mô hình, prompt, điều kiện hợp lệ, sha256")],
        time="≈ 10 giờ GPU mỗi nửa `PART`; nửa A chỉ ≈ 6,5 giờ nếu dừng giữa kỳ",
        notes="Sau 40% claim train, notebook tự tính Δ T1 của `rel27_mix`; Δ ≤ 0 thì tự dừng. Nửa B không có điểm dừng này. Hết giờ thì gắn output làm Input và chạy lại. Quy tắc nhận nằm ở lượt hai của notebook 22.",
        config=[("TIME_BUDGET_HOURS", 9.5, "hết giờ thì dừng, giữ phần đã chấm"), ("WORKERS", 4, "số cặp chấm song song"), ("PART", "", "\"A\" và \"B\": hai nửa không chồng nhau, chạy song song ở hai kernel"), ("LIMIT", 0, "> 0: chỉ để thử mã, số claim mỗi tập")],
        show="from climatecheck.labeling.inputs import summary\nsummary(work)"),
    "24_exp_final_rel27": dict(
        title="24 · Lượt final_rel27", module="climatecheck.rerank.run_final_rel27", gpu=True,
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        inputs=[*RERANK_INPUTS, "Output notebook 17 (`labeling/q27c.jsonl`) và notebook 18 (`labeling/dlft.jsonl`)",
                "Output nửa B của notebook 23 (`labeling/q27c_rel27.jsonl`) và lượt hai của notebook 22 (`rel27_ranking.json`)"],
        purpose="Chạy lại pipeline của `final_t2`, thay thứ hạng Task 1 bằng thứ hạng do notebook 22 chọn, gán nhãn Task 2 lại bằng điểm Qwen3.6-27B và tạo ZIP nộp bài.",
        outputs=[("submissions-<RUN_ID>.zip", "gói tải về: ZIP nộp bài của `final_rel27` và các mốc, manifest, dự đoán OOF, log"),
                 ("cc27-cache/", "điểm đã chấm, để lượt sau dùng lại")],
        time="≈ 2,7 giờ (như notebook 21)",
        notes="Chỉ chạy khi notebook 22 lượt hai ghi ĐẠT. Kết luận ở dòng **QUY TẮC FINAL_REL27**, chỉ có giá trị khi mốc `final_full` KHỚP phiên F.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 9.0, "")],
        preflight=True, show="conclusion"),
    "25_exp_dlrel_score": dict(
        title="25 · Thí nghiệm dlrel: tinh chỉnh và chấm điểm", module="climatecheck.labeling.rel_nli_large", gpu=True,
        requires=[HF, "sentencepiece>=0.2,<1", "protobuf>=3.20", "pyarrow>=14"], data=[*(n for n in LABELING_DATA if "claims_" in n)],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "Output notebook 08 của **phiên D** (`v5_store/features.parquet`)",
                "Output lượt một của notebook 22 (`rel27_pairs.json`)", "*(khi chạy tiếp)* output cũ của chính notebook này"],
        purpose="Tinh chỉnh DeBERTa-v3-large theo 5 fold để chấm abstract có bằng chứng về claim hay không, cho top 20 của mọi claim, dùng cho Task 1.",
        outputs=[("labeling/dlrel.jsonl", "điểm của 38.240 cặp: OOF ở train, trung bình 5 mô hình ở test"),
                 ("labeling/manifest_dlrel.json", "công thức huấn luyện, loss từng fold, sha256"), ("labeling/dlrel_fold*.json", "điểm từng fold, để chạy tiếp")],
        time="≈ 4 giờ GPU T4 x2",
        notes="Công thức huấn luyện chốt trước, không dò tham số. Quy tắc nhận nằm ở notebook 26.",
        config=[("TIME_BUDGET_HOURS", 6.0, "hết giờ thì dừng, giữ các fold đã xong"), ("LIMIT", 0, "> 0: chỉ để thử mã")],
        show="from climatecheck.labeling.inputs import summary\nsummary(work)"),
    "26_exp_dlrel_rule": dict(
        title="26 · Thí nghiệm dlrel: quy tắc nhận", module="climatecheck.rerank.run_dlrel", gpu=False,
        requires=[SK, "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "Output notebook 08 của **phiên D** (v5.10.0)", "Output lượt một của notebook 22 (`rel27_pairs.json`)",
                "Output cuối của notebook 23 (`labeling/rel27.jsonl`) và notebook 25 (`labeling/dlrel.jsonl`)"],
        purpose="Thêm điểm của notebook 25 vào ranker của `rel27`, học lại và so với `rel27` theo quy tắc đã đăng ký.",
        outputs=[("submissions/rel27_ranking.json", "chỉ khi ĐẠT: thứ hạng mới của train (OOF) và test, cùng định dạng với notebook 22"),
                 ("submissions-<RUN_ID>.zip", "manifest, top 10 OOF và log; không có ZIP nộp bài")],
        time="≈ 1 giờ CPU",
        notes="Hai dòng MỐC phải ghi KHỚP. Kết luận ở dòng **QUY TẮC DLREL**, CI 95%. Không dùng GPU.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 10.0, "")],
        show="from climatecheck.common.launch import submission_table\nfrom climatecheck.rerank.run_dlrel import summary\nsummary(work)\nsubmission_table(work)"),
    "27_exp_srn27_score": dict(
        title="27 · Thí nghiệm srn27: chấm điểm", module="climatecheck.labeling.rel_srn_large", gpu=True,
        requires=["pyarrow>=14"], data=[*(n for n in LABELING_DATA if "t2_q9" not in n), "climatecheck/rerank/stages/rel_gate.py"],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "Output lượt một của notebook 22 (`rel27_pairs.json`)", "Output notebook 17 (`labeling/q27c.jsonl`)",
                "*(khi chạy tiếp)* output cũ của chính notebook này"],
        purpose="Chấm xác suất S/R/NEI cho top 15 của mọi claim train bằng Qwen3.6-27B (4-bit, llama.cpp), làm feature cho Task 1.",
        outputs=[("labeling/srn27.jsonl", "xác suất của tới 20.389 cặp train chưa có trong `q27c`"),
                 ("labeling/manifest_srn27.json", "mô hình, điều kiện hợp lệ, danh sách claim đã chấm đủ, sha256")],
        time="≈ 9,5 giờ GPU T4 x2, chia được nhiều phiên",
        notes="Hết giờ thì notebook dừng sạch; gắn output làm Input và chạy lại để chấm tiếp.",
        config=[("TIME_BUDGET_HOURS", 4.8, "hết giờ thì dừng, giữ phần đã chấm"), ("WORKERS", 4, "số cặp chấm song song"), ("LIMIT", 0, "> 0: chỉ để thử mã, số claim")],
        show="from climatecheck.labeling.inputs import summary\nsummary(work)"),
    "28_exp_final_cpu": dict(
        title="28 · Gói nộp cho thứ hạng đã chọn, bằng CPU", module="climatecheck.rerank.run_final_cpu", gpu=False,
        requires=[HF, SK, "sentencepiece>=0.2,<1", "protobuf>=3.20", "faiss-cpu>=1.9,<2", "pyarrow>=14", "lightgbm>=4,<5", "pandas>=2"],
        inputs=[RERANK_INPUTS[0], "Output notebook 24 (`cc27-cache`, `v5_store/features.parquet`, `submissions/`), thay cho output notebook 08; chỉ gắn **một** bản cache",
                "Output notebook 17 (`labeling/q27c.jsonl`) và notebook 18 (`labeling/dlft.jsonl`)",
                "Output nửa B của notebook 23 (`labeling/q27c_rel27.jsonl`) và notebook 26 (`rel27_ranking.json`)"],
        purpose="Như notebook 24, cho thứ hạng của notebook 26 (`dlrel`), và không cần GPU: truy hồi và thứ hạng nền được dựng lại từ output notebook 24, điểm mô hình lấy từ cache.",
        outputs=[("submissions-<RUN_ID>.zip", "gói tải về: ZIP nộp bài của `final_dlrel` và các mốc, manifest, dự đoán OOF, log")],
        time="≈ 1 giờ CPU",
        notes="Chỉ chạy khi notebook 26 ghi ĐẠT. Kết luận ở dòng **QUY TẮC FINAL_DLREL**, chỉ có giá trị khi mốc `final_full` KHỚP phiên F và pool dựng lại TRÙNG lượt trước.",
        config=[("POOL_EXPERIMENT", "E4", "pool đã đăng ký, không đổi"), ("TIME_BUDGET_HOURS", 9.0, "")],
        preflight=True, show="conclusion"),
    "29_exp_mbrel_score": dict(
        title="29 · Thí nghiệm mbrel: tinh chỉnh và chấm điểm", module="climatecheck.labeling.rel_nli_modern", gpu=True,
        requires=[HF, "pyarrow>=14"], data=[*(n for n in LABELING_DATA if "claims_" in n)],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "Output notebook 08 của **phiên D** (`v5_store/features.parquet`)",
                "Output lượt một của notebook 22 (`rel27_pairs.json`)", "*(khi chạy tiếp)* output cũ của chính notebook này"],
        purpose="Như notebook 25 nhưng với ModernBERT-large: chấm top 20 của mọi claim bằng một kiến trúc khác, dùng cho Task 1.",
        outputs=[("labeling/mbrel.jsonl", "điểm của 38.240 cặp: OOF ở train, trung bình 5 mô hình ở test"),
                 ("labeling/manifest_mbrel.json", "công thức huấn luyện, loss từng fold, sha256"), ("labeling/dlrel_fold*.json", "điểm từng fold, để chạy tiếp")],
        time="≈ 4 giờ GPU T4 x2 (ước lượng)",
        notes="Công thức giữ nguyên của notebook 25, không dò tham số.",
        config=[("TIME_BUDGET_HOURS", 9.0, "hết giờ thì dừng, giữ các fold đã xong"), ("LIMIT", 0, "> 0: chỉ để thử mã")],
        show="from climatecheck.labeling.inputs import summary\nsummary(work)"),
    "30_exp_dlhard_score": dict(
        title="30 · Thí nghiệm dlhard: tinh chỉnh và chấm điểm", module="climatecheck.labeling.rel_nli_hard", gpu=True,
        requires=[HF, "sentencepiece>=0.2,<1", "protobuf>=3.20", "pyarrow>=14"], data=[*(n for n in LABELING_DATA if "claims_" in n)],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "Output notebook 08 của **phiên D** (`v5_store/features.parquet`)",
                "Output lượt một của notebook 22 (`rel27_pairs.json`)", "*(khi chạy tiếp)* output cũ của chính notebook này"],
        purpose="Như notebook 25, nhưng negative chưa nhãn lấy trong chính top 20 của claim thay vì hạng 21–200. Dùng cho Task 1.",
        outputs=[("labeling/dlhard.jsonl", "điểm của 38.240 cặp: OOF ở train, trung bình 5 mô hình ở test"),
                 ("labeling/manifest_dlhard.json", "công thức huấn luyện, loss từng fold, sha256"), ("labeling/dlrel_fold*.json", "điểm từng fold, để chạy tiếp")],
        time="≈ 4 giờ GPU T4 x2 (ước lượng)",
        notes="Công thức giữ nguyên của notebook 25, chỉ đổi nơi lấy negative; không dò tham số.",
        config=[("TIME_BUDGET_HOURS", 9.0, "hết giờ thì dừng, giữ các fold đã xong"), ("LIMIT", 0, "> 0: chỉ để thử mã")],
        show="from climatecheck.labeling.inputs import summary\nsummary(work)"),
    "31_exp_lw27_score": dict(
        title="31 · Thí nghiệm lw27: xếp cả danh sách", module="climatecheck.labeling.rel_list_large", gpu=True,
        requires=["pyarrow>=14"], data=[*(n for n in LABELING_DATA if "t2_q9" not in n), "climatecheck/rerank/stages/rel_gate.py"],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "Output lượt một của notebook 22 (`rel27_pairs.json`)", "Output notebook 17 (`labeling/q27c.jsonl`)",
                "*(khi chạy tiếp)* output cũ của chính notebook này"],
        purpose="Qwen3.6-27B (4-bit, llama.cpp) đọc cả 20 bài của một claim trong một lượt rồi xếp thứ tự theo mức bằng chứng, làm feature cho Task 1.",
        outputs=[("labeling/lw27.jsonl", "mỗi dòng một danh sách: thứ tự, log xác suất được chọn đầu tiên"),
                 ("labeling/manifest_lw27.json", "mô hình, prompt, điều kiện hợp lệ, sha256")],
        time="phần A ≈ 4,5 giờ, phần B ≈ 9 giờ GPU T4 x2 (ước lượng)",
        notes="Chạy phần A trước; chỉ chạy phần B khi `scripts/rerank_trial/lw27_interim.py` ghi TIẾP TỤC. Hết giờ thì gắn output làm Input và chạy lại.",
        config=[("PART", "A", "\"A\": 40% claim train đầu; \"B\": train còn lại và test"), ("TIME_BUDGET_HOURS", 9.5, "hết giờ thì dừng, giữ phần đã xếp"),
                ("WORKERS", 2, "số danh sách xếp song song"), ("LIMIT", 0, "> 0: chỉ để thử mã, số claim")],
        show="from climatecheck.labeling.inputs import summary\nsummary(work)"),
    "32_exp_dl50_score": dict(
        title="32 · Thí nghiệm dl50: tinh chỉnh và chấm top 50", module="climatecheck.labeling.rel_nli_deep", gpu=True,
        requires=[HF, "sentencepiece>=0.2,<1", "protobuf>=3.20", "pyarrow>=14"], data=[*(n for n in LABELING_DATA if "claims_" in n)],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "Output notebook 08 của **phiên D** (`v5_store/features.parquet`)",
                "Danh sách top 50 (`dl50_pairs.json`)", "*(khi chạy tiếp)* output cũ của chính notebook này"],
        purpose="Như notebook 25, nhưng chấm top 50 của mọi claim thay vì top 20, để bài đúng ở hạng 21–50 có cơ hội vào top 10. Dùng cho Task 1.",
        outputs=[("labeling/dl50.jsonl", "điểm của 95.600 cặp: OOF ở train, trung bình 5 mô hình ở test"),
                 ("labeling/manifest_dl50.json", "công thức huấn luyện, loss từng fold, sha256"), ("labeling/dlrel_fold*.json", "điểm từng fold, để chạy tiếp")],
        time="≈ 4,5 giờ GPU T4 x2 (ước lượng)",
        notes="Công thức giữ nguyên của notebook 25, chỉ đổi danh sách cần chấm; không dò tham số.",
        config=[("TIME_BUDGET_HOURS", 9.0, "hết giờ thì dừng, giữ các fold đã xong"), ("LIMIT", 0, "> 0: chỉ để thử mã")],
        show="from climatecheck.labeling.inputs import summary\nsummary(work)"),
    "33_exp_dl4_score": dict(
        title="33 · Thí nghiệm dl4: DeBERTa bốn lớp cho cả hai task", module="climatecheck.labeling.rel_nli_four", gpu=True,
        requires=[HF, "sentencepiece>=0.2,<1", "protobuf>=3.20", "pyarrow>=14"], data=[*(n for n in LABELING_DATA if "claims_" in n)],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "Output notebook 08 của **phiên D** (`v5_store/features.parquet`)",
                "Output lượt một của notebook 22 (`rel27_pairs.json`)", "*(khi chạy tiếp)* output cũ của chính notebook này"],
        purpose="Như notebook 25, nhưng bài chưa chấm có lớp riêng thay vì gộp vào NEI. Chấm hợp hai danh sách top 20 của AR và DE cùng mọi cặp train có nhãn.",
        outputs=[("labeling/dl4.jsonl", "xác suất bốn lớp: OOF ở train, trung bình 5 mô hình ở test"),
                 ("labeling/manifest_dl4.json", "công thức huấn luyện, loss từng fold, sha256"), ("labeling/dl4_fold*.json", "xác suất từng fold, để chạy tiếp")],
        time="≈ 4 giờ GPU T4 x2 mỗi seed (ước lượng)",
        notes="Đăng ký trước hai seed 27 và 127, mỗi seed một phiên; không dò tham số.",
        config=[("SEED", 27, "27 hoặc 127"), ("TIME_BUDGET_HOURS", 7.0, "hết giờ thì dừng, giữ các fold đã xong"), ("LIMIT", 0, "> 0: chỉ để thử mã")],
        show="from climatecheck.labeling.inputs import summary\nsummary(work)"),
    "34_exp_gm31_score": dict(
        title="34 · Thí nghiệm gm31: LLM lớn thứ hai chấm điểm", module="climatecheck.labeling.rel_llm_second", gpu=True,
        requires=["pyarrow>=14"], data=[*(n for n in LABELING_DATA if "t2_q9" not in n), "climatecheck/rerank/stages/rel_gate.py"],
        inputs=["Output notebook 00, đúng bản đã gắn cho notebook 08", "Output lượt một của notebook 22 (`rel27_pairs.json`)", "*(khi chạy tiếp)* output cũ của chính notebook này"],
        purpose="Gemma 4 31B (4-bit, llama.cpp) chấm mức bằng chứng 0–9 cho top 20 của mọi claim tiếng Đức, cùng prompt với notebook 23, làm feature cho Task 1.",
        outputs=[("labeling/gm31.jsonl", "điểm của tới 19.120 cặp"), ("labeling/gm31_check.jsonl", "40 cặp chung của hai nửa, để so máy"),
                 ("labeling/manifest_gm31.json", "mô hình, prompt, điều kiện hợp lệ, sha256")],
        time="≈ 5 giờ GPU T4 x2 mỗi nửa (ước lượng)",
        notes="Chạy hai nửa song song ở hai kernel. Hết giờ thì gắn output làm Input và chạy lại. Quy tắc nhận chạy tại máy: `scripts/rerank_trial/gm31.py`.",
        config=[("PART", "A", "\"A\" và \"B\": hai nửa không chồng nhau"), ("TIME_BUDGET_HOURS", 9.5, "hết giờ thì dừng, giữ phần đã chấm"), ("WORKERS", 4, "số cặp chấm song song"), ("LIMIT", 0, "> 0: chỉ để thử mã, số claim mỗi tập")],
        show="from climatecheck.labeling.inputs import summary\nsummary(work)"),
}
SHOW = {"branches": "from climatecheck.common.launch import branch_table\nbranch_table(work)",
        "verdict": "from climatecheck.common.launch import submission_table\nfrom climatecheck.rerank.session import verdict\nverdict(work)\nsubmission_table(work)",
        "conclusion": "from climatecheck.common.launch import submission_table\nfrom climatecheck.rerank.extra import conclusion\nconclusion(work)\nsubmission_table(work)",
        "submissions": "from climatecheck.common.launch import submission_table\nsubmission_table(work)"}


def module_path(name):
    base = SOURCE / Path(*name.split("."))
    return base / "__init__.py" if base.is_dir() else base.with_suffix(".py")


def needed_files(entry, *others):
    """Các tệp nguồn mà module `entry` cần, dò theo câu import nội bộ; kèm __init__.py của từng gói và các stage của notebook 08."""
    queue, found = [entry, *others, "climatecheck.common.launch"], set()
    while queue:
        name = queue.pop()
        path = module_path(name)
        if path in found:
            continue
        found.add(path)
        parts = name.split(".")
        queue += [".".join(parts[:i]) for i in range(1, len(parts))]
        package = parts if path.name == "__init__.py" else parts[:-1]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = package[:len(package) - node.level + 1] + (node.module.split(".") if node.module else [])
                if module_path(".".join(base)).is_file():
                    queue.append(".".join(base))
                if not node.module:  # "from . import a, b": tên được import có thể là module
                    queue += [name for name in (".".join([*base, a.name]) for a in node.names) if module_path(name).is_file()]
    if entry.startswith("climatecheck.rerank.run"):
        sys.path.insert(0, str(SOURCE))
        runner = importlib.import_module(entry)
        found |= {SOURCE / "climatecheck/rerank/stages" / f"{s}.py" for s in (*runner.STAGES, *getattr(runner, "BORROWED", ()))}
        found.add(SOURCE / "climatecheck/rerank/session.py")
        found |= {SOURCE / "climatecheck/rerank/data" / name for name in runner.DATA_FILES}
    return sorted(found)


def phase_cell(phases):
    return "\n".join(["# CHỈ ĐỔI CHỮ CÁI Ở DÒNG NÀY, rồi Save Version -> Save & Run All.", f'PHIEN = "{phases[0][0]}"', "",
                      *[f"# {key}: {text}" for key, _, text in phases], '# "": không dùng phiên có sẵn, tự sửa CONFIG ở ô dưới'])


def config_cell(items, phases=(), variable="CONFIG"):
    import pprint
    head = "Ô này không cần sửa: PHIEN ở ô trên tự bật đúng các khóa." if phases else "Chỉ sửa ở ô này. Khóa gõ sai tên sẽ báo lỗi ngay khi chạy."
    lines = [f"# {head}", f"{variable} = dict("]
    for name, value, comment in items:
        text = pprint.pformat(value, width=110, sort_dicts=False).replace("\n", "\n" + " " * (5 + len(name)))
        lines.append(f"    {name}={text},{f'  # {comment}' if comment else ''}")
    if phases:
        tail = [")", "PHASES = {", *[f"    {key!r}: {keys!r}," for key, keys, _ in phases], "}",
                "if PHIEN and PHIEN not in PHASES:", "    raise ValueError(f'PHIEN={PHIEN!r} không có; dùng một trong {list(PHASES)}')",
                "CONFIG.update(PHASES.get(PHIEN, {}))", "print('PHIÊN', PHIEN or '(tự chỉnh)', PHASES.get(PHIEN, {}))"]
        return "\n".join([*lines, *tail])
    return "\n".join([*lines, ")"])


def intro(name, nb):
    flow = ("Vị trí trong pipeline: `00` → (`01` `02` `03` `04` `05`, độc lập với nhau) → `06` → `07` → `08`.")
    rows = "\n".join(f"| `{path}` | {text} |" for path, text in nb["outputs"])
    return f"""# ClimateCheck 2027 · {nb['title']}

{nb['purpose']}

{flow}

**Input cần gắn**

""" + "\n".join(f"- {i}" for i in nb["inputs"]) + f"""

**Output** (trong `/kaggle/working`)

| Tệp | Nội dung |
|---|---|
{rows}

**Accelerator:** {nb.get('accelerator') or ('GPU T4 x2, bật Internet' if nb['gpu'] else 'None (CPU)')} · **Thời gian:** {nb['time']} *(ước lượng, chưa đo trên Kaggle)*

{nb['notes']}

Cách chạy: gắn Input, {'đổi chữ cái `PHIEN` ở ô đầu' if nb.get('phases') else 'sửa ô `CONFIG` nếu cần'}, chọn **Save Version → Save & Run All**. Mã nguồn nằm ở `src/climatecheck` của repo; notebook này được sinh bằng `scripts/build_notebooks.py`.
"""


def cell(kind, text, **metadata):
    lines = text.rstrip("\n").split("\n")
    out = {"cell_type": kind, "metadata": metadata, "source": [x + "\n" for x in lines[:-1]] + [lines[-1]]}
    return out if kind == "markdown" else out | {"execution_count": None, "outputs": []}


def build(name, nb):
    before = nb.get("before", ())  # (module chạy trước, tên biến cấu hình của nó)
    files = sorted({*needed_files(nb["module"], *before[:1]), *(SOURCE / name for name in nb.get("data", ()))})
    remote = [f"{REMOTE}/{p.relative_to(SOURCE).as_posix()}" for p in files]
    folders = sorted({r.rsplit("/", 1)[0] for r in remote})
    hidden = {"jupyter": {"source_hidden": True}, "_kg_hide-input": True, "_kg_hide-output": True}
    phases = nb.get("phases", ())
    cells = [cell("markdown", intro(name, nb)), cell("markdown", "## 1. Cấu hình"), *([cell("code", phase_cell(phases))] if phases else []),
             *([cell("code", config_cell(nb["before_config"], variable=before[1]))] if before else []),
             cell("code", config_cell(nb["config"], phases), **(hidden if phases else {})),
             cell("markdown", f"## 2. Mã nguồn\nMỗi ô dưới đây (đã thu gọn) ghi một tệp của `src/climatecheck` vào `{REMOTE}`. Không cần sửa."),
             cell("code", "import os\n" + f"for folder in {json.dumps(folders, indent=4)}:\n    os.makedirs(folder, exist_ok=True)", **hidden)]
    for path, target in zip(files, remote):
        cells.append(cell("code", f"%%writefile {target}\n" + path.read_text(encoding="utf-8"), **hidden))
    extra = "".join(f" + ({json.dumps(v)} if CONFIG.get('{k}') else [])" for k, v in nb.get("optional", {}).items())
    check = "preflight(CONFIG)\n" if nb.get("preflight") else ""
    cells += [cell("markdown", "## 3. Chạy"),
              cell("code", f"""import sys
sys.path.insert(0, "{REMOTE}")
from climatecheck.common.launch import prepare, run
{'from climatecheck.rerank.session import preflight' + chr(10) if check else ''}
{check}prepare({json.dumps(nb['requires'])}{extra}, gpu={nb['gpu']})
{f'run("{before[0]}", {before[1]})' + chr(10) if before else ''}work = run("{nb['module']}", CONFIG)"""),
              cell("markdown", "## 4. Kết quả"), cell("code", SHOW.get(nb["show"], nb["show"]))]
    for i, c in enumerate(cells):
        c["id"] = f"cc27-{name[:2]}-{i:02d}"
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"},
        "kaggle": {"accelerator": "nvidiaTeslaT4" if nb["gpu"] else "none", "isInternetEnabled": True, "isGpuEnabled": nb["gpu"]}}}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    stale = []
    for name, nb in NOTEBOOKS.items():
        path, text = TARGET / f"{name}.ipynb", json.dumps(build(name, nb), ensure_ascii=False, indent=1) + "\n"
        if "--check" in sys.argv:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(path.name)
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"{path.name:<36}{len(needed_files(nb['module'], *nb.get('before', ())[:1])):>3} tệp nguồn {len(text.encode()) / 1024:>6.0f} KB")
    if stale:
        sys.exit(f"Notebook không khớp mã nguồn: {stale}. Chạy python scripts/build_notebooks.py")


if __name__ == "__main__":
    main()
