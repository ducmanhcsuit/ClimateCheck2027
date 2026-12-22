"""V1: ablation feature prior trên dữ liệu thật (OOF, pool A = cache v3 phiên 3). Chỉ dùng CPU.

Chạy từ thư mục gốc repo: python scripts/paper/run_prior_ablation.py
Ghi điểm từng dòng vào outputs/paper/prior_ablation.scores.pkl; phân tích bằng scripts/paper/analyze_local.py.
Ranker, fold và tham số lấy nguyên từ notebooks/archive/v4_src/offline/experiments.py (harness đã tái lập số của Kaggle).
"""
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, "notebooks/archive/v4_src/offline")
from experiments import N_FOLDS, Data, FoldFeatures, evaluate, run  # noqa: E402

if sys.platform == "win32":  # nhường CPU cho việc khác trên máy
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)

OUT = Path("outputs/paper/prior_ablation.scores.pkl")
data = Data("outputs/results (1)/v3_store/features.parquet", "data/raw", "outputs/results (1)/cc27-cache")
columns = list(data.F.columns)
group = lambda prefix: [c for c in columns if c.startswith(prefix)]  # noqa: E731
FT = ([c for c in columns if c.startswith(("rank_", "score_", "pool_"))]
      + ["n_top50", "abs_len", "title_len", "meta_cites", "lang_ar"]
      + group("bge0_") + group("minilm_") + group("qwen4_") + group("nli0_") + group("bgeft_") + group("nliFT_"))

source = FoldFeatures(data, 20)
started = time.time()
cached = {f: source.columns(f) for f in range(N_FOLDS)}
print(f"prior theo fold: {time.time() - started:.0f}s", flush=True)


class Subset:
    """Chỉ đưa một nhóm cột prior vào ranker."""

    def __init__(self, prefixes):
        self.prefixes = prefixes

    def columns(self, outer):
        return {c: v for c, v in cached[outer].items() if c.startswith(self.prefixes)}


ARMS = {"none": None, "pop": Subset(("prior_",)), "nn": Subset(("nn_",)), "full": Subset(("prior_", "nn_"))}
SEEDS, SEEDS_2 = (27, 28, 29, 30, 31), (32, 33, 34, 35, 36)
jobs = [(f"logreg|{arm}", dict(ranker="logreg", fold_feats=feats)) for arm, feats in ARMS.items()]
jobs += [(f"lgbm|{arm}", dict(fold_feats=feats, seeds=SEEDS)) for arm, feats in ARMS.items()]
jobs += [(f"lgbm2|{arm}", dict(fold_feats=ARMS[arm], seeds=SEEDS_2)) for arm in ("none", "full")]
jobs += [("ltr_ft_nliFT", dict())]
scores, results = {}, {}
for name, options in jobs:
    started = time.time()
    scores[name] = run(data, FT, **options)
    evaluate(data, scores[name], name, results)
    print(f"  {time.time() - started:.0f}s", flush=True)
    OUT.write_bytes(pickle.dumps(scores))
print("Xong", flush=True)
