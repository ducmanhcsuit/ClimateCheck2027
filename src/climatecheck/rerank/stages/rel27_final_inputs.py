# Thứ hạng của notebook 22 lượt hai và điểm S/R/N bổ sung của notebook 23, đọc ngay ở đầu phiên để thiếu thì dừng trước khi tốn GPU.
from climatecheck.labeling.rel_blend import read_pairs

REL27_META, REL27_RANKING = read_pairs(one_file("rel27_ranking.json", "notebook 22 lượt hai (chỉ có khi ĐẠT quy tắc)"))
if REL27_META["shared_key"] != SHARED["shared_key"]:
    raise ValueError("rel27_ranking.json được tạo từ output notebook 00 khác với bản đang gắn.")
path = one_file("q27c_rel27.jsonl", "notebook 23, phần có tập test")
extra_rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
extra_scores = {(r["pair"][0], r["pair"][1], int(r["pair"][2])): r["p"] for r in extra_rows}
if len(extra_scores) != len(extra_rows) or set(extra_scores) & set(T2NEW_ROWS["q27c"]) or any(abs(sum(p) - 1) > 1e-3 or min(p) < 0 for p in extra_scores.values()):
    raise ValueError(f"{path}: trùng cặp hoặc xác suất hỏng.")
T2NEW_ROWS["q27c"] |= extra_scores
T2NEW_SHA["q27c_rel27"] = hashlib.sha256(path.read_bytes()).hexdigest()
split_of = pq.read_table(SHARED_DIR / "claims.parquet", columns=["claim_id", "split"]).to_pydict()
test_ids = {q for q, s in zip(split_of["claim_id"], split_of["split"]) if s == "test"}
absent = [(*k, d) for k, docs in REL27_RANKING.items() if k[1] in test_ids for d in docs[:10] if (*k, d) not in T2NEW_ROWS["q27c"]]
if absent:
    raise ValueError(f"Thiếu điểm S/R/N của {len(absent)} cặp trong top 10 test, ví dụ {absent[:3]}")
print(f"Thứ hạng {REL27_META['name']}: {len(REL27_RANKING):,} claim, {REL27_META['pool']} bài mỗi claim · {len(extra_scores):,} cặp S/R/N bổ sung")
