%%cc_stage 06_pool
def rrf(views, k=RRF_K):
    scores = defaultdict(float)
    for weight, ranking in views:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] += weight / (k + rank)
    return sorted(scores, key=lambda idx: (-scores[idx], doc_ids[idx]))


def branch_views(key):
    """Trọng số RRF của từng nhánh; với một view nllb600 thì trùng fusion v2 (sparse weight 0.40)."""
    share = 1 / len(VIEWS)
    views = [(POOL_WEIGHTS["dense_orig"], BRANCHES["dense_orig"][key][0])]
    for view in VIEWS:
        full, rare = BRANCHES[f"bm25_{view}"][key][0], BRANCHES[f"bm25rare_{view}"][key][0]
        if rare:
            views += [(POOL_WEIGHTS["bm25"] * share, full), (POOL_WEIGHTS["bm25rare"] * share, rare)]
        else:
            views.append(((POOL_WEIGHTS["bm25"] + POOL_WEIGHTS["bm25rare"]) * share, full))
        views.append((POOL_WEIGHTS["dense"] * share, BRANCHES[f"dense_{view}"][key][0]))
    return views


QUOTA = max(1, round(POOL_K / 2 / (1 + 3 * len(VIEWS))))  # = 35 khi POOL_K=280 và một view (như v2)


def fuse(key, limit=POOL_K):
    views = branch_views(key)
    fused = rrf(views)
    mandatory = set(i for _, r in views for i in r[:QUOTA])  # giữ top đầu của mọi nhánh
    selected = set(mandatory)
    for i in fused:
        if len(selected) >= limit:
            break
        selected.add(i)
    return [i for i in fused if i in selected]


POOL = {k: fuse(k) for k in tqdm(CLAIM_ORDER, desc="Pool")}


def gold(key, scheme="A"):
    wanted = LABELS if scheme == "B" else LABELS[:2]
    return {i for i, label in judgments[key].items() if label in wanted}


def judged_nonrelevant(key, scheme="A"):
    return set(judgments[key]) - gold(key, scheme)


def recall_at(keys, ranks, cut, scheme="A"):
    vals = [len(set(ranks[k][:cut]) & gold(k, scheme)) / len(gold(k, scheme)) for k in keys if gold(k, scheme)]
    return float(np.mean(vals)) if vals else None


def t1_report(keys, ranks, scheme="A"):
    """Proxy Task 1 tách theo ngôn ngữ. Giả định chưa xác minh với scorer chính thức:
    scheme A: relevant = Supports/Refutes, NEI = judged non-relevant · scheme B: mọi cặp có annotation là relevant.
    Recall@K chuẩn hóa theo min(R, K); B-Pref (Buckley & Voorhees 2004) trên top 10; điểm = trung bình bốn chỉ số."""
    per_claim = {}
    for k in keys:
        rel = gold(k, scheme)
        if not rel:
            continue
        top, non = ranks[k][:TOP_K], judged_nonrelevant(k, scheme)
        R, N = len(rel), len(non)
        m = {f"r@{c}": len(set(top[:c]) & rel) / min(R, c) for c in (2, 5, 10)}
        seen_non, total = 0, 0.
        for i in top:
            if i in rel:
                total += 1. if min(R, N) == 0 else 1 - min(seen_non, min(R, N)) / min(R, N)
            elif i in non:
                seen_non += 1
        m["bpref"] = total / R
        m["mean"] = (m["r@2"] + m["r@5"] + m["r@10"] + m["bpref"]) / 4
        per_claim[k] = m
    summary = {}
    for lang in LANGUAGES:
        rows_l = [m for k, m in per_claim.items() if k[0] == lang]
        summary[lang] = ({name: float(np.mean([m[name] for m in rows_l])) for name in ("r@2", "r@5", "r@10", "bpref", "mean")}
                         | {"n_claims": len(rows_l)}) if rows_l else None
    return summary, per_claim


def by_lang(keys, lang):
    return [k for k in keys if k[0] == lang]


# Chẩn đoán truy hồi trên toàn bộ train (không chọn tham số nào ở đây).
VALIDATION = {"pool": {
    "quota": QUOTA,
    "branch_recall@600": {lang: {b: recall_at(by_lang(train_keys, lang), {k: BRANCHES[b][k][0] for k in train_keys}, BRANCH_K)
                                 for b in sorted(BRANCHES)} for lang in LANGUAGES},
    "candidate_recall_curve": {lang: {cut: recall_at(by_lang(train_keys, lang), {k: fuse(k, cut) for k in by_lang(train_keys, lang)}, cut)
                                      for cut in (50, 100, 200, 280, 400, 600) if cut <= BRANCH_K} for lang in LANGUAGES},
    "pool_recall_B": {lang: recall_at(by_lang(train_keys, lang), POOL, POOL_K, "B") for lang in LANGUAGES},
    "mean_pool_size": float(np.mean([len(POOL[k]) for k in CLAIM_ORDER])),
}}
print("Recall pool theo K (train, scheme A):", json.dumps(VALIDATION["pool"]["candidate_recall_curve"]))
