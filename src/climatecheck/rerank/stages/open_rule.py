# Đọc kết quả theo mục đăng ký trước (PROGRESS.md, 2026-12-28): một phép so chính, còn lại là mô tả.
alone = {f"alone_{c}": {"per_claim_A": r[1]} for c, r in OPEN_ALONE.items()}
RESULTS.update(alone)
try:
    rule = VALIDATION["open_mt_rule"] = {"main": paired_t1("ml_open", "br_s10", OPEN_LEVEL), "describe": {
        "ml_open − ml_only (Claude)": paired_t1("ml_open", "ml_only", 95), "ml_only − br_s10": paired_t1("ml_only", "br_s10", 95),
        "đứng riêng, bản mở − NLLB": paired_t1("alone_minilm_open", "alone_minilm_en", 95),
        "đứng riêng, bản mở − Claude": paired_t1("alone_minilm_open", "alone_minilm_mt2de", 95)}}
finally:
    for n in alone:
        del RESULTS[n]
r = rule["main"]
low, high = r["ci"]["avg"]
rule["reading"] = "bản dịch mở CŨNG cho mức tăng" if low > 0 else "CHƯA THẤY mức tăng với bản dịch mở" if high >= 0 else "bản dịch mở LÀM GIẢM T1"
show_paired("ml_open − br_s10", r)
for label, found in rule["describe"].items():
    show_paired(label, found)
print(f"QUY TẮC OPEN_MT: {rule['reading']} (ml_open − br_s10: Δ T1 TB {r['delta']['avg']:+.4f}, CI {OPEN_LEVEL}% [{low:+.4f}, {high:+.4f}]). Không đổi cấu hình chính.", flush=True)
