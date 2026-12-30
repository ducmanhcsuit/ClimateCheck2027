# Điểm q27c và dlft: tìm và đọc ngay ở đầu phiên, để thiếu Input thì dừng trước khi tốn thời gian.
import hashlib

T2NEW_ROWS, T2NEW_SHA = {}, {}
for filename in T2NEW_FILES:
    path = one_file(filename, "notebook 17 (q27c) hoặc 18 (dlft)")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    scores = {(r["pair"][0], r["pair"][1], int(r["pair"][2])): r["p"] for r in rows}
    if len(scores) != len(rows) or not all(len(p) == 3 and abs(sum(p) - 1) < 1e-3 and min(p) >= 0 for p in scores.values()):
        raise ValueError(f"{path}: trùng cặp hoặc xác suất hỏng.")
    T2NEW_ROWS[path.stem], T2NEW_SHA[path.stem] = scores, hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"Điểm {path.stem}: {len(scores):,} cặp · {path} · sha256 {T2NEW_SHA[path.stem][:12]}")
if {c for columns in T2NEW_LABELERS.values() for c in columns} - set(T2NEW_ROWS):
    raise ValueError("T2NEW_LABELERS dùng cột không có trong T2NEW_FILES.")
