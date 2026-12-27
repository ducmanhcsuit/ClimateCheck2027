# Δ T1 ghép cặp theo claim_id, dùng cho notebook 13 và 14. Claim AR và DE song song luôn được lấy mẫu cùng nhau, như ci95_t1_avg.
def paired_t1(new_names, old_names, level):
    """Mỗi vế là một hoặc nhiều thí nghiệm (nhiều: trung bình T1 từng claim). Trả về Δ và CI `level`% của AR, DE và trung bình."""
    sides = [[n] if isinstance(n, str) else list(n) for n in (new_names, old_names)]
    per = [[RESULTS[n]["per_claim_A"] for n in names] for names in sides]
    ids = sorted({k[1] for k in per[0][0]})
    value = lambda side, key: np.mean([p[key]["mean"] for p in side]) if all(key in p for p in side) else np.nan  # noqa: E731
    diff = {l: np.asarray([value(per[0], (l, q)) - value(per[1], (l, q)) for q in ids]) for l in ("ar", "de")}
    draws = np.random.default_rng(SEED).integers(0, len(ids), size=(10000, len(ids)))
    means = {l: np.nanmean(d[draws], axis=1) for l, d in diff.items()}
    means["avg"] = (means["ar"] + means["de"]) / 2
    delta = {l: float(np.nanmean(d)) for l, d in diff.items()}
    delta["avg"] = (delta["ar"] + delta["de"]) / 2
    tail = (100 - level) / 2
    return {"new": sides[0], "old": sides[1], "level": level, "delta": delta,
            "ci": {l: [float(v) for v in np.percentile(m, [tail, 100 - tail])] for l, m in means.items()}}


def show_paired(label, r):
    print(f"{label}, CI {r['level']:.4g}%: " + " · ".join(
        f"{l} {r['delta'][l]:+.4f} [{r['ci'][l][0]:+.4f}, {r['ci'][l][1]:+.4f}]" for l in ("ar", "de", "avg")), flush=True)
