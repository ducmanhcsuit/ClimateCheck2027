# Đọc kết quả theo mục đăng ký trước (PROGRESS.md, 2026-12-27). Δ dương nghĩa là nguồn bị bỏ có ích.
got = {l: RESULTS["mlft_full"]["t1_oof_A"][l]["mean"] for l in LANGUAGES}
old = SOURCE["experiments"]["mlft_full"]["per_claim_t1_A"]
rule = VALIDATION["source_rule"] = {"base": "src_all", "level": SOURCE_LEVEL, "margin": SOURCE_MARGIN, "reference": {
    "t1": got, "valid": all(abs(got[l] - SOURCE_REFERENCE[l]) <= SOURCE_TOLERANCE for l in LANGUAGES),
    "claims_changed": sum(abs(m["mean"] - old[f"{k[0]}:{k[1]}"]) > 1e-4 for k, m in RESULTS["mlft_full"]["per_claim_A"].items())}, "skipped": SKIPPED}
print(f"MỐC mlft_full: {'KHỚP lượt gốc' if rule['reference']['valid'] else 'LỆCH lượt gốc: KHÔNG dùng kết quả này'} "
      f"{ {l: round(v, 4) for l, v in got.items()} }, {rule['reference']['claims_changed']} claim có T1 khác lượt gốc", flush=True)

rule["main"] = {n: paired_t1("src_all", n, SOURCE_LEVEL) for n in SOURCE_MAIN if n in RESULTS}
for n, r in rule["main"].items():
    low, high = r["ci"]["avg"]
    r["contributes"], r["within_margin"] = low > 0, -SOURCE_MARGIN < low and high < SOURCE_MARGIN
    r["reading"] = " và ".join([*(["CÓ đóng góp riêng"] if low > 0 else ["bỏ đi thì T1 cao hơn (chỉ quan sát)"] if high < 0 else []),
                                *([f"đóng góp riêng nhỏ hơn {SOURCE_MARGIN}"] if r["within_margin"] else [])]) or "CHƯA KẾT LUẬN"
    print(f"QUY TẮC SOURCE {n}: {r['reading']} (src_all − {n}: Δ T1 TB {r['delta']['avg']:+.4f}, CI {SOURCE_LEVEL:.2f}% [{low:+.4f}, {high:+.4f}])", flush=True)

pairs = {"mlft_full − src_all": ("mlft_full", "src_all"), "src_all − src_no_ret": ("src_all", "src_no_ret"), "src_all − nce_all": ("src_all", "nce_all"),
         **{f"src_all − {n}": ("src_all", n) for n in SOURCE_MAIN}, **{f"nce_all − {n.replace('src', 'nce')}": ("nce_all", n.replace("src", "nce")) for n in SOURCE_MAIN}}
rule["describe"] = {label: paired_t1(a, b, 95) for label, (a, b) in pairs.items() if a in RESULTS and b in RESULTS}
# Hiệu của hai hiệu: đóng góp khi chưa có cross-encoder trừ đóng góp khi đã có. paired_t1 lấy trung bình hai vế nên nhân đôi.
rule["shrink"] = {}
for n in SOURCE_MAIN:
    bare = n.replace("src", "nce")
    if {n, bare, "src_all", "nce_all"} <= set(RESULTS):
        r = paired_t1(["nce_all", n], [bare, "src_all"], 95)
        rule["shrink"][n] = r | {"delta": {l: 2 * v for l, v in r["delta"].items()}, "ci": {l: [2 * v for v in c] for l, c in r["ci"].items()}}
for label, r in (*rule["describe"].items(), *((f"(chưa có CE) − (đã có CE), {n}", r) for n, r in rule["shrink"].items())):
    show_paired("MÔ TẢ " + label, r)

# Thiên lệch nhãn: ứng viên gán nhãn được chọn bằng mô hình cùng họ với MiniLM, nên xem cấu hình nào đưa nhiều abstract có nhãn lên top 10.
top = {n: {k: r["train_rank"][k][:TOP_K] for k in r["per_claim_A"]} for n, r in RESULTS.items()}
rule["top10"] = {n: {"judged": float(np.mean([np.mean([i in judgments[k] for i in t]) for k, t in ranks.items()])),
                     "same_as_src_all": float(np.mean([len(set(t) & set(top["src_all"][k])) for k, t in ranks.items()]))} for n, ranks in top.items() if "src_all" in top}
for n in ("mlft_full", *SOURCE_ORDER):
    if n in rule["top10"]:
        print(f"MÔ TẢ {n}: T1 " + " / ".join(f"{RESULTS[n]['t1_oof_A'][l]['mean']:.4f}" for l in LANGUAGES)
              + f" · có nhãn trong top 10 {rule['top10'][n]['judged']:.1%} · trùng top 10 của src_all {rule['top10'][n]['same_as_src_all']:.2f}/10", flush=True)
