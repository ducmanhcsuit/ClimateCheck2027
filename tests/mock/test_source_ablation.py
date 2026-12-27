"""Kiểm tra notebook 15 trên output mock của run_extra.py.
    py -3.14 tests/mock/test_source_ablation.py <root mock> <lượt đủ seed> <lượt đủ cấu hình> <lượt 08 làm mốc>
Lượt đủ seed chạy 10 seed với SOURCE_ORDER ngắn; lượt đủ cấu hình chạy mọi cấu hình với ít seed cho nhanh."""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1]).resolve()
manifest = lambda p: json.loads(next((p / "submissions").glob("manifest-*.json")).read_text(encoding="utf-8"))  # noqa: E731
exact, full = (manifest(root / n / "output") for n in sys.argv[2:4])
old = manifest(root / sys.argv[4] / "output/08")["experiments"]

# 1. Đọc từ bảng mà ra đúng T1 từng claim của notebook 08, cả hai ranker lẫn ensemble; danh sách feature không đổi.
for n in ("ltr_mlft_full", "logreg_mlft_full", "mlft_full"):
    assert exact["experiments"][n]["per_claim_t1_A"] == old[n]["per_claim_t1_A"], n
    assert exact["experiments"][n]["info"].get("features") == old[n]["info"].get("features"), n
assert exact["validation"]["source_rule"]["reference"]["claims_changed"] == 0

# 2. Mỗi cấu hình bỏ đúng cột: đọc tên cột theo mẫu viết lại độc lập với stage source_table.
E, base = full["experiments"], old["ltr_mlft_full"]["info"]["features"]
LEX = ("rank_bm25", "score_bm25", "mt2de_rank_bm25", "mt2de_score_bm25", "br_bm25_prf", "br_splade", "br_hyde_bm25", "br_graph_ppr")
DENSE = ("rank_dense", "score_dense", "mt2de_rank_dense", "mt2de_score_dense", "br_jina", "br_qwen", "br_hyde__", "br_multi_query", "br_decomposition", "br_colbertv2")
ORIG = ("rank_dense_orig", "score_dense_orig", "br_jina_orig", "br_qwen_orig", "bge0_orig", "bgeft_orig", "qwen4_orig")
CE = ("bge0", "bgeft", "minilm", "mlft", "qwen4", "nli")
MERGED = {"pool_rrf", "pool_rank", "n_top50", "mt2de_pool_rrf", "mt2de_pool_rank", "mt2de_n_top50", "br_best_rank", "br_n_top10", "br_n_top50", "br_rrf"}
PRIORS = ("nn_", "prior_")
single = [c for c in base if c not in MERGED and c != "pool_src" and not c.startswith(PRIORS)]
free = [c for c in single if c.startswith(("abs_len", "title_len", "meta_", "lang_ar"))]
gone = {"lex": {c for c in single if c.startswith(LEX)}, "dense": {c for c in single if c.startswith(DENSE)}, "orig": {c for c in single if c.startswith(ORIG)},
        "ce": {c for c in single if c.startswith(CE)}}
gone["ret"], gone["trans"] = gone["lex"] | gone["dense"], set(single) - set(free) - gone["orig"]
assert not gone["lex"] & gone["dense"] and len(gone["lex"]) == 20 and len(gone["dense"]) == 30 and len(gone["orig"]) == 20
drops = full["settings"]["drops"]
for name, text in drops.items():
    d = set(text.split())
    want = set(single) - set().union(*(gone[x] for x in d))
    merged = set() if "ret" in d else MERGED - {m for m in MERGED if m.startswith("mt2de_") and "trans" in d}
    for ranker in ("ltr", "logreg"):
        got = E[f"{ranker}_{name}"]["info"]["features"]
        plain = [c.split("@")[0] for c in got if not c.startswith(PRIORS)]
        assert set(plain) == want | merged and len(plain) == len(set(plain)), (name, set(plain) ^ (want | merged))
        assert {c.split("@")[0] for c in got if "@" in c} == merged | ({c for c in want if c.startswith("qwen4_mt2")} if "orig" in d else set()), name
        assert sum(c.startswith(PRIORS) for c in got) == (6 if "trans" in d else 12)
    assert E[name]["info"]["members"] == [f"ltr_{name}", f"logreg_{name}"]

# 3. Δ, CI và cách đọc khớp phép tính viết lại độc lập (trọng số đếm thay cho chỉ số).
rule = full["validation"]["source_rule"]


def check(r, scale=1):
    per = [[E[n]["per_claim_t1_A"] for n in names] for names in (r["new"], r["old"])]
    ids = sorted({k[3:] for k in per[0][0]})
    draws = np.random.default_rng(27).integers(0, len(ids), size=(10000, len(ids)))
    counts = np.stack([np.bincount(d, minlength=len(ids)) for d in draws])
    boot = {}
    for lang in ("ar", "de"):
        has = np.asarray([f"{lang}:{q}" in per[0][0] for q in ids])
        diff = scale * np.asarray([np.mean([p[f"{lang}:{q}"] for p in per[0]]) - np.mean([p[f"{lang}:{q}"] for p in per[1]]) if h else 0. for q, h in zip(ids, has)])
        assert abs(diff.sum() / has.sum() - r["delta"][lang]) < 3e-5, (r["new"], r["old"], lang)
        boot[lang] = counts @ diff / (counts @ has)
    boot["avg"] = (boot["ar"] + boot["de"]) / 2
    tail = (100 - r["level"]) / 2
    for lang, values in boot.items():
        assert np.allclose(np.percentile(values, [tail, 100 - tail]), r["ci"][lang], atol=8e-5), (r["new"], r["old"], lang)


assert list(rule["main"]) == ["src_no_lex", "src_no_dense", "src_no_orig", "src_no_trans"] and len(rule["describe"]) == 11 and len(rule["shrink"]) == 4
for name, r in rule["main"].items():
    assert r["new"] == ["src_all"] and r["old"] == [name] and r["level"] == 98.75
    check(r)
    low, high = r["ci"]["avg"]
    assert ("CÓ đóng góp" in r["reading"]) == (low > 0) and ("nhỏ hơn" in r["reading"]) == (low > -.005 and high < .005)
for r in rule["describe"].values():
    check(r)
for name, r in rule["shrink"].items():
    bare = name.replace("src", "nce")
    for lang in ("ar", "de", "avg"):  # (nce_all − nce_no_X) − (src_all − src_no_X)
        assert abs(r["delta"][lang] - (rule["describe"][f"nce_all − {bare}"]["delta"][lang] - rule["main"][name]["delta"][lang])) < 1e-9
    check(r, 2)
assert full["validation"]["source_rule"]["top10"]["src_all"]["same_as_src_all"] == 10 and not rule["skipped"]
print("mlft_full trùng notebook 08 ở từng claim; 11 cấu hình bỏ đúng cột; quy tắc khớp phép tính lại\nĐẠT")
