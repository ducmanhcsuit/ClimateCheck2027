# ---------- Thay stage experiments khi chạy bằng CPU: đọc lại thứ hạng mà lượt trước (notebook 24) đã xuất, không học lại ranker ----------
# LightGBM học lại trên loại máy khác cho cây hơi khác, nên vài cặp test vào top 10 mà chưa có điểm Task 2 chấm sẵn. Các bước sau chỉ dùng top 10 và hạng của
# cặp train có nhãn, đều có trong gói của lượt trước. Vị trí còn lại không được lưu: lấp bằng danh sách rel27 rồi tới thứ tự pool, chỉ ảnh hưởng hạng sâu hơn 10 của bài chưa nhãn.
import io  # noqa: E402

_defs = [n for n in ast.parse((DATA_DIR.parent / "stages/experiments.py").read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef)]
exec(compile(ast.Module(_defs, []), "experiments.py", "exec"), globals())

REPLAY_DIR = REPLAY_FILE.parent.parent / "submissions"
REPLAY_MANIFEST = json.loads(next(REPLAY_DIR.glob("manifest-*.json")).read_text(encoding="utf-8"))
RUN_EXPERIMENTS = [n for n in ("mt2", "mlft", "final", "mlft_full", "final_full") if n in RUN_EXPERIMENTS]
if len(RUN_EXPERIMENTS) != 5 or REPLAY_MANIFEST["input_sha256"] != input_hashes:
    raise ValueError("experiments_replay cần đủ 5 thí nghiệm của lượt trước, cùng dữ liệu gốc.")
REFERENCE = "mt2"
EXPORT_EXPERIMENTS = list(RUN_EXPERIMENTS)
_known = {}  # (thí nghiệm, claim) -> {hạng: abstract}
for _stem in ("oof_gold", "oof_top10"):
    _table = pd.read_parquet(next(REPLAY_DIR.glob(f"{_stem}-*.parquet")), columns=["experiment", "lang", "claim_id", "rank", "abstract_id"])
    _table = _table[_table["experiment"].isin(RUN_EXPERIMENTS) & _table["rank"].notna()]
    for n, lang, qid, rank, aid in _table.itertuples(index=False):
        if _known.setdefault((n, (lang, qid)), {}).setdefault(int(rank), id_to_row[aid]) != id_to_row[aid]:
            raise ValueError(f"{n}: hai abstract cùng hạng {rank} ở claim {lang} {qid}")
for n in RUN_EXPERIMENTS:
    with zipfile.ZipFile(REPLAY_DIR / REPLAY_MANIFEST["experiments"][n]["archive"]["archive"]) as _zip:
        for lang in LANGUAGES:
            for r in csv.DictReader(io.StringIO(_zip.read(f"predictions_{lang}.csv").decode("utf-8"))):
                _known.setdefault((n, (lang, r["claim_id"])), {})[int(r["rank"])] = id_to_row[int(r["abstract_id"])]


def replay_order(name, key):
    """Thứ hạng đủ pool: hạng đã lưu đúng chỗ, các chỗ trống lấp theo danh sách rel27 rồi thứ tự pool."""
    fixed = _known[name, key]
    placed = set(fixed.values())
    if not set(range(1, TOP_K + 1)) <= set(fixed) or not placed <= set(POOL[key]) or len(placed) != len(fixed) or max(fixed) > len(POOL[key]):
        raise ValueError(f"{name}: thứ hạng đã lưu của claim {key} không hợp lệ")
    rest = iter(dict.fromkeys(i for i in chain((id_to_row[d] for d in REL27_RANKING[key]), POOL[key]) if i not in placed))
    return [fixed[r] if r in fixed else next(rest) for r in range(1, len(POOL[key]) + 1)]


RESULTS = {}
for name in RUN_EXPERIMENTS:
    ranks = {k: replay_order(name, k) for k in CLAIM_ORDER}
    train_rank, test_rank = {k: ranks[k] for k in train_keys}, {k: ranks[k] for k in test_keys}
    t1_A, per_A = t1_report(train_keys, train_rank, "A")
    RESULTS[name] = {"spec": EXPERIMENTS[name], "info": {"replay_of": REPLAY_MANIFEST["run_id"]}, "train_rank": train_rank, "test_rank": test_rank, "t1_oof_A": t1_A,
                     "t1_oof_B": t1_report(train_keys, train_rank, "B")[0], "per_claim_A": per_A, "seconds": 0.}
    for part, got in (("t1_oof_A", t1_A), ("t1_oof_B", RESULTS[name]["t1_oof_B"])):
        if any(abs(got[l]["mean"] - REPLAY_MANIFEST["experiments"][name][part][l]["mean"]) > 1e-9 for l in LANGUAGES):
            raise ValueError(f"{name}: {part} dựng lại khác manifest của lượt trước")
rng, rng_base = np.random.default_rng(SEED), np.random.default_rng(SEED)
for name, result in RESULTS.items():
    result["vs_reference"] = {l: paired_bootstrap(result["per_claim_A"], RESULTS[REFERENCE]["per_claim_A"], l, rng) for l in LANGUAGES} if name != REFERENCE else None
    base = EXPERIMENTS[name].get("base")
    result["vs_base"] = {"base": base} | compare_t1(result["per_claim_A"], RESULTS[base]["per_claim_A"], rng_base) if base in RESULTS else None
VALIDATION |= {n: REPLAY_MANIFEST["validation"][n] for n in ("mt2_rule", "mlft_rule", "mlft_full_rule", "final_rule")}
print(f"Đọc lại thứ hạng của {RUN_EXPERIMENTS} từ {REPLAY_MANIFEST['run_id']}: T1 TRÙNG manifest", flush=True)
