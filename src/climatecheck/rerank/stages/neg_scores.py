# Học và chấm "mlft" với vùng negative và seed khác. Dùng chính mã của train_mlft và bge_steps, chỉ thay hai biến mà chúng đọc.
# FT_NEG_RANKS được đọc trong bge_steps, nên phải thay ở cả hai hàm; chỉ thay ở train_mlft thì vùng negative không đổi.
import types


def rebind(function, **names):
    return types.FunctionType(function.__code__, {**globals(), **names}, function.__name__)


def neg_trainer(window, seed):
    return rebind(train_mlft, SEED=seed, bge_steps=rebind(bge_steps, FT_NEG_RANKS=window))


def neg_config(window, seed):
    """Như chữ ký của mlft, nhưng ghi đúng vùng negative đã dùng và danh sách ứng viên tới cuối vùng đó."""
    config = list(FT_SPECS["mlft"]["config"])
    if config[3] != mlft_negatives or config[6] != FT_NEG_RANKS:
        raise ValueError("Thứ tự chữ ký của mlft đã đổi.")
    config[3] = fingerprint([[k[0], k[1], [doc_ids[i] for i in CASCADE[k][:window[1]]]] for k in train_keys])
    config[6] = window
    return [*config, f"seed-{seed}"]


JUDGED_ANYWHERE = {i for k in train_keys for i in judgments[k]}
GOLD_ANYWHERE = {i for k in train_keys for i in gold(k)}
VALIDATION["mlft_neg"] = neg = {"windows": {"mlft": list(FT_NEG_RANKS), **{w: list(r) for w, r in NEG_WINDOWS.items()}}, "seeds": list(NEG_SEEDS), "sampled": {}, "t1_alone": {}}
if min(len(CASCADE[k]) for k in train_keys) < NEG_WINDOWS["deep"][0] + 5 * FT_GROUP and not ALLOW_COLD_START:
    raise ValueError(f"Cascade ngắn nhất chỉ có {min(len(CASCADE[k]) for k in train_keys)} ứng viên, không đủ cho vùng deep.")


def unjudged_ranks(steps):
    """Hạng trong cascade của các negative chưa annotation đã rút (positive ở vị trí 0 bị bỏ qua)."""
    found = []
    for k, group in steps:
        rank = {i: r for r, i in enumerate(CASCADE[k])}
        found += [(rank[i], i) for i in group[1:] if i not in judgments[k]]
    return found


NEG_PER_CLAIM = {}
for w, window in NEG_WINDOWS.items():
    for s in NEG_SEEDS:
        name = f"mlft_{w}{s}"
        drawn = [x for f in range(N_FOLDS) for x in unjudged_ranks(rebind(bge_steps, FT_NEG_RANKS=window)(f, random.Random(s * 100 + f)))]
        if not drawn or not all(window[0] <= r < window[1] for r, _ in drawn):
            raise ValueError(f"{name}: negative nằm ngoài vùng {window}")
        neg["sampled"][name] = {"n": len(drawn), "mean_rank": round(float(np.mean([r for r, _ in drawn])), 1),
                                "judged_for_other_claim": round(float(np.mean([i in JUDGED_ANYWHERE for _, i in drawn])), 4),
                                "gold_for_other_claim": round(float(np.mean([i in GOLD_ANYWHERE for _, i in drawn])), 4)}
        FT_SPECS[name] = FT_SPECS["mlft"] | {"train": neg_trainer(window, s), "config": neg_config(window, s)}
        SCORES[f"{name}_en"] = oof_layers(name, POOL_LAYERS, ce_scorer("mt2both"), ["score"], MINI_BATCH, suffix="_en")["score"]
        if set(SCORES[f"{name}_en"]) != set(SCORES["mlft_en"]):
            raise ValueError(f"{name}_en: điểm không phủ đúng pool")
for column in ("minilm_en", "mlft_en", *(f"mlft_{n}_en" for n in NEG_NAMES)):
    report, NEG_PER_CLAIM[column] = t1_report(train_keys, {k: order_by(k, column, POOL[k]) for k in train_keys})
    neg["t1_alone"][column] = {l: round(m["mean"], 4) for l, m in report.items() if m}
neg["per_claim_alone"] = {c: {f"{l}/{q}": v["mean"] for (l, q), v in per.items()} for c, per in NEG_PER_CLAIM.items()}
print("Negative đã rút:", json.dumps(neg["sampled"]), flush=True)
print("T1 OOF khi đứng riêng, theo vùng negative:", json.dumps(neg["t1_alone"]), flush=True)
