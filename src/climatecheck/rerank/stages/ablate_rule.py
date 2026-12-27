# Đọc kết quả theo mục đăng ký trước (PROGRESS.md, 2026-12-27). Δ dương nghĩa là nhóm bị bỏ có ích.
rule = VALIDATION["ablate_rule"] = {"base": "mlft_full", "level": AB_LEVEL, "main": {n: paired_t1("mlft_full", n, AB_LEVEL) for n in AB_NAMES},
                                    "describe": {n: paired_t1("mlft_full", n, 95) for n in [*AB_NAMES, "br_s10"]}}
for n, r in rule["describe"].items():
    show_paired(f"mlft_full − {n}", r)
for n, r in rule["main"].items():
    low, high = r["ci"]["avg"]
    r["reading"] = "CÓ đóng góp riêng" if low > 0 else "bỏ đi thì T1 cao hơn (chỉ quan sát)" if high < 0 else "chưa phát hiện đóng góp riêng"
    print(f"QUY TẮC ABLATE {n}: {r['reading']} (mlft_full − {n}: Δ T1 TB {r['delta']['avg']:+.4f}, CI {AB_LEVEL:.2f}% [{low:+.4f}, {high:+.4f}])", flush=True)
