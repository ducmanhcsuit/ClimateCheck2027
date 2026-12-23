# ---------- v5.1: hạng và điểm của các nhánh mới (jina, SPLADE, ColBERT...) làm feature cho ranker cuối ----------
# Đọc branches/*.parquet của notebook 01-05 (07 với pool E5), chỉ giữ các cặp trong pool. Không nhánh nào học từ nhãn.
# Cascade học được (STAGE1) KHÔNG dùng các feature này: scorer đắt chấm đúng các cặp như khi không có chúng, nên thí nghiệm
# "_br" và thí nghiệm nền chỉ khác nhau ở nhóm feature "branches", và điểm trong cache dùng lại được.
BRANCH_FEATURES = {}  # tên cột -> mảng theo thứ tự [(claim, abstract) cho claim trong CLAIM_ORDER, abstract trong POOL]
BRANCH_GROUPS = {}    # nhóm feature -> tên cột: "branches" (đủ nhánh) và "branches-<họ>" (bỏ một họ nhánh)


def read_branch(path, gid_of, wanted, order):
    """(hạng, điểm, khoảng cách tới điểm đầu bảng) của nhánh cho từng cặp trong pool; NaN nếu nhánh không trả về cặp đó."""
    found = pq.read_table(path, columns=["claim_id", "lang", "abstract_id", "score", "rank"]).to_pandas()
    gid = pd.MultiIndex.from_arrays([found["lang"].astype(str), found["claim_id"].astype(str)]).map(gid_of).to_numpy(dtype="float64")
    row = found["abstract_id"].map(id_to_row).to_numpy(dtype="float64")
    if np.isnan(gid).any() or np.isnan(row).any():
        raise ValueError(f"{path} có claim hoặc abstract ngoài dữ liệu dùng chung.")
    gid, score, rank = gid.astype("int64"), found["score"].to_numpy("float64"), found["rank"].to_numpy("float64")
    top = np.full(len(CLAIM_ORDER), np.nan)
    top[gid[rank == 1]] = score[rank == 1]
    codes = gid * len(doc_ids) + row.astype("int64")
    at = np.clip(np.searchsorted(wanted, codes), 0, len(wanted) - 1)
    hit = wanted[at] == codes
    out = np.full((3, len(wanted)), np.nan)
    out[:, order[at[hit]]] = np.stack([rank, score, score - top[gid]])[:, hit]
    return out


def branch_summary(ranks, suffix=""):
    """4 cột tổng hợp trên các nhánh trong ranks (nhánh × cặp). Bỏ một họ nhánh thì phải tính lại: các cột này gộp hạng của mọi
    nhánh, giữ bản cũ là tín hiệu của họ đã bỏ vẫn lọt vào ranker."""
    best = ranks.min(0)
    return {f"br_best_rank{suffix}": np.log1p(np.where(np.isinf(best), np.nan, best)),
            f"br_n_top10{suffix}": (ranks <= 10).sum(0), f"br_n_top50{suffix}": (ranks <= 50).sum(0),
            f"br_rrf{suffix}": (1 / (RRF_K + ranks)).sum(0)}


if BRANCH_FILES:
    pool_pairs = [(g, i) for g, k in enumerate(CLAIM_ORDER) for i in POOL[k]]
    pair_codes = np.asarray([g * len(doc_ids) + i for g, i in pool_pairs], dtype="int64")
    pair_order = np.argsort(pair_codes)
    pair_ranks = []
    for name, path in BRANCH_FILES.items():
        rank, score, gap = read_branch(path, {k: g for g, k in enumerate(CLAIM_ORDER)}, pair_codes[pair_order], pair_order)
        pair_ranks.append(rank)
        BRANCH_FEATURES |= {f"br_{name}__rank": np.log1p(rank), f"br_{name}__score": score, f"br_{name}__gap": gap}
    pair_ranks = np.stack(pair_ranks)
    ranks_or_inf = np.where(np.isnan(pair_ranks), np.inf, pair_ranks)
    best = ranks_or_inf.min(0)
    BRANCH_FEATURES |= branch_summary(ranks_or_inf)
    BRANCH_GROUPS["branches"] = list(BRANCH_FEATURES)
    for group, family in BRANCH_DROPS.items():
        kept = [b for b in BRANCH_FILES if BRANCH_FAMILY[b] != family]
        summary = branch_summary(ranks_or_inf[[list(BRANCH_FILES).index(b) for b in kept]], f"__no_{family}")
        BRANCH_FEATURES |= summary
        BRANCH_GROUPS[group] = [f"br_{b}__{part}" for b in kept for part in ("rank", "score", "gap")] + list(summary)
        print(f"{group}: còn {len(BRANCH_GROUPS[group])} cột từ {kept}")
    # Mọi ứng viên mở rộng đều đến từ một nhánh nào đó. Thiếu nhiều nghĩa là đang gắn output nhánh khác bản mà notebook 06 đã đọc.
    old_branches = {k: set(chain.from_iterable(found[k][0] for found in BRANCHES.values())) for k in CLAIM_ORDER}
    added = np.asarray([POOL_SOURCE[CLAIM_ORDER[g], i] != 0 for g, i in pool_pairs])
    orphan = added & np.isinf(best) & np.asarray([i not in old_branches[CLAIM_ORDER[g]] for g, i in pool_pairs])
    VALIDATION["branch_features"] = {
        "files": {n: str(p) for n, p in BRANCH_FILES.items()}, "families": BRANCH_FAMILY, "groups": BRANCH_GROUPS, "orphan_added_pairs": int(orphan.sum()), "added_pairs": int(added.sum()),
        "coverage": {n: round(float((~np.isnan(r)).mean()), 4) for n, r in zip(BRANCH_FILES, pair_ranks)}}
    print(f"Feature nhánh mới: {len(BRANCH_GROUPS['branches'])} cột từ {len(BRANCH_FILES)} nhánh · tỷ lệ cặp trong pool mà nhánh trả về:",
          VALIDATION["branch_features"]["coverage"])
    if orphan.sum() > 0.02 * max(1, added.sum()):
        raise ValueError(f"{orphan.sum():,}/{added.sum():,} ứng viên mở rộng không có trong nhánh nào: output notebook 01-05 (07) "
                         "đang gắn khác phiên bản với output notebook 06.")
