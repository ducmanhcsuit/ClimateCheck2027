# Học và chấm "mlft" với seed khác. Dùng chính mã của train_mlft, chỉ thay SEED mà nó đọc, nên công thức không thể lệch.
import types


def mlft_trainer(seed):
    return types.FunctionType(train_mlft.__code__, {**globals(), "SEED": seed}, f"train_mlft_s{seed}")


for s in MLFT_SEEDS:
    FT_SPECS[f"mlft{s}"] = FT_SPECS["mlft"] | {"train": mlft_trainer(s), "config": [*FT_SPECS["mlft"]["config"], f"seed-{s}"]}
    SCORES[f"mlft{s}_en"] = oof_layers(f"mlft{s}", POOL_LAYERS, ce_scorer("mt2both"), ["score"], MINI_BATCH, suffix="_en")["score"]
    if set(SCORES[f"mlft{s}_en"]) != set(SCORES["mlft_en"]):
        raise ValueError(f"mlft{s}_en: điểm không phủ đúng pool")
    VALIDATION["mlft_t1_alone"][f"mlft{s}_en"] = {l: round(m["mean"], 4) for l, m in t1_report(
        train_keys, {k: order_by(k, f"mlft{s}_en", POOL[k]) for k in train_keys})[0].items() if m}
print("T1 OOF khi đứng riêng, theo seed tinh chỉnh:", json.dumps(VALIDATION["mlft_t1_alone"]), flush=True)
