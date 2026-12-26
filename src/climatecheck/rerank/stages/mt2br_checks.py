# Tìm 5 nhánh mới trong output của chính phiên này hoặc của phiên trước, và kiểm tra chúng dùng đúng dữ liệu và bản dịch.
import hashlib

MT2BR_KEY = hashlib.sha256(json.dumps([SHARED["shared_key"], MT2["texts_key"]]).encode()).hexdigest()  # như retrieval/mt2_branches.py
MT2BR_FILES, absent = {}, []
for b, old in MT2BR_SOURCE.items():
    if old not in BRANCH_FILES:
        raise ValueError(f"Pool {POOL_EXPERIMENT} không có nhánh {old}, không so được với bản dịch cũ.")
    for path in sorted({p.resolve() for root in (WORK_DIR, INPUT_ROOT) for p in root.rglob(f"branches/{b}_mt2.parquet")}):
        if json.loads(pq.read_schema(path).metadata[b"cc27"])["shared_key"] == MT2BR_KEY:
            MT2BR_FILES[b] = path
            break
    else:
        absent.append(f"{b}_mt2")
if absent:
    raise BudgetExceeded(f"Bước truy hồi chưa xong, còn thiếu {absent}. Gắn output của phiên này làm Input rồi chạy lại.")
print("Nhánh trên bản dịch AR thứ hai:", {b: str(p) for b, p in MT2BR_FILES.items()})
