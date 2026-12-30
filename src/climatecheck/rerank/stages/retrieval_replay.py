# ---------- Thay stage retrieval khi chạy bằng CPU: dựng lại các nhánh từ bảng feature của lượt trước ----------
# Khóa cache của mọi scorer phụ thuộc đúng danh sách ứng viên. Mã hóa truy vấn e5 bằng fp32 trên CPU cho hạng hơi khác fp16 trên GPU, làm lệch
# khóa và phải chấm lại toàn bộ. Bảng feature giữ hạng (log1p) và điểm (float32) của từng nhánh cho mọi cặp trong pool, đủ để dựng lại y nguyên.
# Bài một nhánh trả về nhưng nằm ngoài pool không còn trong bảng: chỗ đó đặt một chỉ số âm riêng, không trùng abstract nào. Vì vậy các số chẩn đoán
# recall của nhánh (branch_recall@600, candidate_recall_curve ở K > 280) thấp hơn thật; pool, feature và thứ hạng không đổi.
import ast  # noqa: E402

_source = ast.parse((DATA_DIR.parent / "stages/retrieval.py").read_text(encoding="utf-8")).body
_wanted = [n for n in _source if (isinstance(n, ast.FunctionDef) and n.name == "terms")
           or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in ("stopwords", "expansions"))]
if len(_wanted) != 3:
    raise ValueError("Stage retrieval không còn đủ stopwords, expansions, terms.")
exec(compile(ast.Module(_wanted, []), "retrieval.py", "exec"), globals())

REPLAY_FILE = one_file("v5_store/features.parquet", "của lượt có cc27-cache đang gắn")
_view = VIEWS[0]
_prefixes = {"": {f"bm25_{_view}": f"bm25_{_view}", f"bm25rare_{_view}": f"bm25rare_{_view}", f"dense_{_view}": f"dense_{_view}", "dense_orig": "dense_orig"},
             "mt2_": {n: n for n in ("bm25", "bm25rare", "dense")}, "mt2de_": {n: n for n in ("bm25", "bm25rare", "dense")}}
if len(VIEWS) != 1 or not (MT2_NEEDED and MT2_DE_NEEDED):
    raise ValueError("retrieval_replay chỉ dành cho cấu hình một view, có mt2 và mt2_de.")
REPLAY = pd.read_parquet(REPLAY_FILE, columns=["gid", "idx", "pool_src", "pool_rank", "lang", "claim_id", "abstract_id",
                                               *(f"{p}pool_rrf" for p in _prefixes),
                                               *(f"{p}{kind}_{b}" for p, names in _prefixes.items() for b in names for kind in ("rank", "score"))])
if ([(lang, str(q)) for lang, q in REPLAY.groupby("gid", sort=True)[["lang", "claim_id"]].first().itertuples(index=False)] != CLAIM_ORDER
        or not np.array_equal(REPLAY["abstract_id"].to_numpy(), np.asarray(doc_ids)[REPLAY["idx"].to_numpy()])):
    raise ValueError(f"{REPLAY_FILE} không cùng claim hoặc corpus với output notebook 00.")
_bounds = np.flatnonzero(np.r_[True, np.diff(REPLAY["gid"].to_numpy()) != 0, True])


def replay_branch(column):
    """{claim: (chỉ số abstract theo hạng, điểm)} của một nhánh; hạng không có trong bảng nhận chỉ số âm riêng và điểm NaN."""
    ranks = np.rint(np.expm1(REPLAY[f"{column[0]}rank_{column[1]}"].to_numpy("float64")))
    scores, rows, out = REPLAY[f"{column[0]}score_{column[1]}"].to_numpy("float64"), REPLAY["idx"].to_numpy(), {}
    for g, k in enumerate(CLAIM_ORDER):
        part = slice(_bounds[g], _bounds[g + 1])
        have = np.flatnonzero(~np.isnan(ranks[part])) + _bounds[g]
        depth = int(ranks[have].max()) if len(have) else 0
        if len(set(ranks[have])) != len(have) or depth > BRANCH_K:
            raise ValueError(f"Hạng của nhánh {column} ở claim {k} không hợp lệ.")
        # Mỗi nhánh dùng một dải chỉ số âm riêng, để chỗ trống của hai nhánh không cộng điểm RRF cho nhau.
        items, values = [-(replay_branch.band * BRANCH_K + r + 1) for r in range(depth)], [float("nan")] * depth
        for j in have:
            items[int(ranks[j]) - 1], values[int(ranks[j]) - 1] = int(rows[j]), float(scores[j])
        out[k] = (items, values)
    replay_branch.band += 1
    return out


replay_branch.band = 0
BRANCHES = {b: replay_branch(("", b)) for b in _prefixes[""]}
MT2_BRANCHES = {b: replay_branch(("mt2_", b)) for b in _prefixes["mt2_"]}
MT2_DE_BRANCHES = {b: replay_branch(("mt2de_", b)) for b in _prefixes["mt2de_"]}


def restore_rare(branches, prefix):
    """Nhánh từ hiếm có kết quả nhưng mọi bài đều ngoài pool thì bảng trông như nhánh rỗng, trong khi trọng số RRF của BM25 khác nhau (0.30 và 0.40).
    So với điểm RRF đã lưu để biết trường hợp nào; nhánh có kết quả thì đặt lại một chỗ trống. Trả về số claim phải đặt lại."""
    full, rare, dense = branches
    stored, rows, fixed = REPLAY[f"{prefix}pool_rrf"].to_numpy("float64"), REPLAY["idx"].to_numpy(), 0
    for g, k in enumerate(CLAIM_ORDER):
        if rare[k][0]:
            continue
        part, errors = slice(_bounds[g], _bounds[g + 1]), []
        for weight in (POOL_WEIGHTS["bm25"] + POOL_WEIGHTS["bm25rare"], POOL_WEIGHTS["bm25"]):
            score = defaultdict(float)
            for w, ranking in ((POOL_WEIGHTS["dense_orig"], BRANCHES["dense_orig"][k][0]), (weight, full[k][0]), (POOL_WEIGHTS["dense"], dense[k][0])):
                for r, i in enumerate(ranking, start=1):
                    score[i] += w / (RRF_K + r)
            errors.append(max(abs(score[int(i)] - s) for i, s in zip(rows[part], stored[part])))
        if min(errors) > 1e-7:
            raise ValueError(f"Không dựng lại được điểm RRF {prefix or 'gốc'} của claim {k}: lệch {min(errors):.1e}")
        if errors[1] < errors[0]:
            rare[k], fixed = ([-(replay_branch.band * BRANCH_K + 1)], [float("nan")]), fixed + 1
    replay_branch.band += 1
    return fixed


_fixed = [restore_rare(tuple(found.values()), prefix) for prefix, found in
          (("", {n: BRANCHES[f"{n}_{_view}"] for n in ("bm25", "bm25rare", "dense")}), ("mt2_", MT2_BRANCHES), ("mt2de_", MT2_DE_BRANCHES))]
MT2_KEYS, MT2_DE_KEYS = ([k for k in CLAIM_ORDER if k[0] == lang] for lang in ("ar", "de"))
print(f"Dựng lại {sum(map(len, _prefixes.values()))} nhánh từ {REPLAY_FILE}: {len(REPLAY):,} cặp, không chạy BM25 và e5; nhánh từ hiếm nằm hẳn ngoài pool: {_fixed} claim")
