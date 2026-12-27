# Học ranker cho từng cấu hình bằng đúng run_learned và run_ens của notebook 08. Hết ngân sách thì bỏ các cấu hình cuối danh sách, vẫn xuất phần đã xong.
RESULTS, SKIPPED = {}, []
for name in RUN_EXPERIMENTS:
    spec = EXPERIMENTS[name]
    if time.time() > RUN_START + TIME_BUDGET_HOURS * 3600 or any(m not in RESULTS for m in spec.get("members", [])):
        SKIPPED.append(name)
        continue
    started = time.perf_counter()
    train_rank, test_rank, info = (run_ens if spec["ranker"] == "ens" else run_learned)(name, spec)
    if set(train_rank) != set(train_keys) or set(test_rank) != set(test_keys):
        raise ValueError(f"{name}: thiếu claim trong thứ hạng")
    t1_A, per_A = t1_report(train_keys, train_rank, "A")
    RESULTS[name] = {"spec": spec, "info": info, "train_rank": train_rank, "test_rank": test_rank, "t1_oof_A": t1_A,
                     "t1_oof_B": t1_report(train_keys, train_rank, "B")[0], "per_claim_A": per_A, "seconds": round(time.perf_counter() - started, 1)}
    print(f"{name:<20} OOF T1(A) " + " ".join(f"{l}={m['mean']:.4f}" for l, m in t1_A.items()) + f" · {RESULTS[name]['seconds']:.0f}s", flush=True)
    if name == "ltr_mlft_full" and info["features"] != FULL_FEATURES:
        raise ValueError("Danh sách feature của mlft_full khác lượt gốc.")
if SKIPPED:
    print(f"CẢNH BÁO: hết TIME_BUDGET_HOURS={TIME_BUDGET_HOURS}, chưa chạy {SKIPPED}", flush=True)
