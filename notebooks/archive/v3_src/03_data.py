%%cc_stage 03_data
def clean(value):
    if value is None:
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(value)).split())


def rows(path, columns):
    if path.suffix.lower() == ".parquet":
        table = pq.ParquetFile(path)
        names = [c for c in columns if c in table.schema_arrow.names]
        for batch in table.iter_batches(batch_size=2048, columns=names):
            yield from batch.to_pylist()
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)
    elif path.suffix.lower() in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix.lower() == ".json":
        with path.open("rb") as f:
            if not f.peek(4096).lstrip().startswith(b"["):
                return
            yield from ijson.items(f, "item")
    else:
        raise ValueError(f"Định dạng chưa hỗ trợ: {path}")


def path_words(path):
    return set(re.findall(r"[a-z0-9]+", str(path.relative_to(INPUT_ROOT)).lower()))


def resolve_files(configured, candidates, description):
    if isinstance(configured, (str, Path)):
        configured = [configured]
    selected = [Path(p) for p in configured] if configured else sorted(candidates)
    if not selected or any(not p.is_file() for p in selected):
        raise FileNotFoundError(f"Kiểm tra đường dẫn {description} ở ô cấu hình: {selected}")
    if len(set(selected)) != len(selected):
        raise ValueError(f"Tệp lặp trong {description}: {selected}")
    return selected


def paper_id(value):
    if not re.fullmatch(r"\d+", str(value)):
        raise ValueError(f"abstract_id không hợp lệ: {value!r}")
    return int(value)


def require_count(actual, expected, source):
    if actual == 0 or (expected is not None and actual != expected):
        raise ValueError(f"{source}: đọc được {actual}, số lượng cấu hình là {expected}.")


formats = {".parquet", ".csv", ".jsonl", ".ndjson", ".json"}
cache_roots = [Path(p) for p in CACHE_IMPORT] + [CACHE_DIR]
files = sorted(p for p in INPUT_ROOT.rglob("*") if p.is_file() and p.suffix.lower() in formats
               and not any(r == p or r in p.parents for r in cache_roots))
language_names = {"ar": {"ar", "arabic"}, "de": {"de", "german", "deutsch"}}


def first_fields(path):
    if path.suffix.lower() == ".parquet":
        return set(pq.ParquetFile(path).schema_arrow.names)
    return set(next(rows(path, ()), {}))


def nearest_tags(path, groups):
    for part in reversed(path.relative_to(INPUT_ROOT).parts):
        words = set(re.findall(r"[a-z0-9]+", part.lower()))
        tags = {name for name, aliases in groups.items() if words & aliases}
        if tags:
            return tags
    return set()


def claim_paths(split, lang, configured):
    if configured.get(lang):
        return resolve_files(configured[lang], [], f"{split}/{lang}")
    native, shared = [], []
    split_tags = {"test": {"test", "testing"}, "train": {"train", "training"}}
    for path in files:
        if path in corpus_paths or nearest_tags(path, split_tags) != {split}:
            continue
        fields = first_fields(path)
        if not {"claim_id", "claim"} <= fields:
            continue
        tags = nearest_tags(path, language_names)
        if tags == {lang}:
            native.append(path)
        elif (not tags or lang in tags) and fields & {"language", "lang"}:
            shared.append(path)
    if not (native or shared):
        roots = sorted(p.name for p in INPUT_ROOT.iterdir()) if INPUT_ROOT.is_dir() else []
        print(f"[chẩn đoán] Không thấy file claim {split}/{lang}. Input đang gắn: {roots}", flush=True)
    return resolve_files([], native or shared, f"{split}/{lang}")


def corpus_schema(path):
    fields = first_fields(path)
    return {"abstract_id", "abstract"} <= fields and "claim" not in fields


if CORPUS_FILES:
    corpus_paths = resolve_files(CORPUS_FILES, [], "CORPUS_FILES")
else:
    named = [p for p in files if path_words(p) & {"corpus", "publications"}]
    candidates = [p for p in named if corpus_schema(p)]
    if not candidates:
        candidates = [p for p in files if p.suffix.lower() in {".parquet", ".csv", ".jsonl", ".ndjson"}
                      and corpus_schema(p)]
    corpus_paths = resolve_files([], candidates, "CORPUS_FILES")
# v3 cần TRAIN chính thức (LTR và fold); thiếu thì dừng.
sources = {split: {lang: claim_paths(split, lang, configured) for lang in LANGUAGES}
           for split, configured in (("test", TEST_FILES), ("train", TRAIN_FILES))}

all_paths = set(corpus_paths).union(*(group for by_lang in sources.values() for group in by_lang.values()))
input_hashes = {str(path): file_hash(path) for path in sorted(all_paths)}
corpus_key = fingerprint(["title-abstract-nfkc-v1", [input_hashes[str(p)] for p in corpus_paths]])
META_FIELDS = {"year": ("year", "publication_year"), "cites": ("cited_by_count", "citation_count", "citationCount")}
doc_ids, documents, doc_titles, id_to_row = [], [], [], {}
doc_meta = {name: [] for name in META_FIELDS}


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


for path in corpus_paths:
    wanted = ("abstract_id", "title", "abstract") + tuple(c for cs in META_FIELDS.values() for c in cs)
    for row in rows(path, wanted):
        aid, abstract = paper_id(row["abstract_id"]), clean(row["abstract"])
        if not abstract or aid in id_to_row:
            raise ValueError(f"Abstract trống hoặc ID lặp trong {path}: {aid}")
        title = clean(row.get("title"))
        id_to_row[aid] = len(documents)
        doc_ids.append(aid)
        doc_titles.append(title)
        documents.append(f"{title}. {abstract}" if title else abstract)
        for name, columns in META_FIELDS.items():
            doc_meta[name].append(next((as_float(row[c]) for c in columns if row.get(c) not in (None, "")), float("nan")))
require_count(len(doc_ids), EXPECTED_CORPUS, "Corpus")
doc_meta = {name: np.asarray(values, dtype="float32") for name, values in doc_meta.items()
            if np.isfinite(np.asarray(values, dtype="float32")).any()}
print("Metadata corpus có:", sorted(doc_meta) or "không có")

queries, judgments = {"test": {}, "train": {}}, defaultdict(dict)
for split, by_lang in sources.items():
    for lang, paths in by_lang.items():
        for path in paths:
            for row in rows(path, ("claim_id", "claim", "language", "lang", "split", "abstract_id", "annotation")):
                tag = clean(row.get("language") or row.get("lang")).lower()
                if tag and tag not in language_names[lang]:
                    continue
                if clean(row.get("split")).lower() not in {"", split}:
                    continue
                qid, claim = row["claim_id"], clean(row["claim"])
                if not isinstance(qid, str) or not qid.strip() or not claim:
                    raise ValueError(f"Claim thiếu nội dung hoặc ID trong {path}.")
                key = (lang, qid)
                previous = queries[split].get(key)
                if previous is not None and (previous != claim or split == "test"):
                    raise ValueError(f"Claim lặp hoặc không nhất quán: {key}")
                queries[split][key] = claim
                label = clean(row.get("annotation"))
                if split == "train":
                    aid = paper_id(row["abstract_id"])
                    if aid not in id_to_row or label not in LABELS:
                        raise ValueError(f"Cặp train không hợp lệ: {key}, {aid}, {label}")
                    idx = id_to_row[aid]
                    if judgments[key].setdefault(idx, label) != label:
                        raise ValueError(f"Nhãn train mâu thuẫn: {key}, {aid}")
                elif label or clean(row.get("abstract_id")):
                    raise ValueError(f"Tệp test chứa cặp có chú thích: {path}")
        count = sum(k[0] == lang for k in queries[split])
        require_count(count, EXPECTED_TEST_PER_LANGUAGE if split == "test" else None, f"{split}/{lang}")
        print(split, lang, count, [p.name for p in paths])
    if len(LANGUAGES) == 2:
        ids = [{k[1] for k in queries[split] if k[0] == lang} for lang in LANGUAGES]
        if ids[0] != ids[1]:
            raise ValueError(f"ID {split} của hai ngôn ngữ lệch nhau.")
if {k[1] for k in queries["test"]} & {k[1] for k in queries["train"]}:
    raise ValueError("Train và test trùng claim_id.")
claims = {**queries["train"], **queries["test"]}
train_keys, test_keys = list(queries["train"]), list(queries["test"])
SPLIT = {k: "train" for k in train_keys} | {k: "test" for k in test_keys}
CLAIM_ORDER = sorted(claims)

# GroupKFold theo claim_id: xáo trộn cố định theo SEED, chia vòng tròn. AR/DE cùng claim_id luôn cùng fold.
group_ids = sorted({k[1] for k in train_keys})
if len(group_ids) < N_FOLDS * 2:
    raise ValueError("Quá ít claim train cho số fold đã chọn.")
random.Random(SEED).shuffle(group_ids)
FOLD = {qid: i % N_FOLDS for i, qid in enumerate(group_ids)}
print(f"{len(doc_ids):,} abstract · {len(claims):,} truy vấn · {len(group_ids)} claim train chia {N_FOLDS} fold")
