# Đọc kết quả theo mục đăng ký trước (PROGRESS.md, 2026-12-28). paired_t1 đọc T1 từng claim trong RESULTS, nên thêm tạm các scorer đứng riêng vào đó.
standalone = {f"alone_{n}": {"per_claim_A": NEG_PER_CLAIM[c]} for n, c in [("minilm", "minilm_en"), ("mlft", "mlft_en"), *((n, f"mlft_{n}_en") for n in NEG_NAMES)]}
pick = lambda w: [f"alone_{w}{s}" for s in NEG_SEEDS]  # noqa: E731
RESULTS.update(standalone)
try:
    rule = VALIDATION["mlft_neg_rule"] = {
        "main": paired_t1(pick("deep"), pick("top"), 95),
        "describe": {**{f"đứng riêng, deep − top, seed {s}": paired_t1(f"alone_deep{s}", f"alone_top{s}", 95) for s in NEG_SEEDS},
                     **{f"đứng riêng, {w} (TB hai seed) − mlft seed {SEED}": paired_t1(pick(w), "alone_mlft", 95) for w in NEG_WINDOWS},
                     **{f"mlft_full_{NEG_FULL}{s} − mlft_full (seed {SEED})": paired_t1(f"mlft_full_{NEG_FULL}{s}", "mlft_full", 95) for s in NEG_SEEDS}}}
finally:
    for n in standalone:
        del RESULTS[n]
r, signs = rule["main"], [rule["describe"][f"đứng riêng, deep − top, seed {s}"]["delta"]["avg"] > 0 for s in NEG_SEEDS]
low, high = r["ci"]["avg"]
rule["reading"] = ("CHƯA KẾT LUẬN" if low <= 0 <= high or len(set(signs)) > 1 else
                   "negative ở đầu danh sách làm hại (khớp giải thích false negative)" if low > 0 else "negative khó CÓ ÍCH dù nhãn thiếu")
show_paired("đứng riêng, deep − top, TB hai seed", r)
for label, found in rule["describe"].items():
    show_paired(label, found)
print(f"QUY TẮC MLFT_NEG: {rule['reading']} (MiniLM đứng riêng, deep − top, TB seed {NEG_SEEDS}: Δ T1 TB {r['delta']['avg']:+.4f}, CI 95% [{low:+.4f}, {high:+.4f}]). "
      "Quy tắc nhận vào cấu hình chính cần T1 từng claim của notebook 14, tính tại máy.", flush=True)
