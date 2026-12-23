"""Đọc corpus, claim và nhãn từ output notebook 00. Không cần gắn lại dữ liệu gốc của cuộc thi."""


def clean(value):
    if value is None:
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(value)).split())


def paper_id(value):
    if not re.fullmatch(r"\d+", str(value)):
        raise ValueError(f"abstract_id không hợp lệ: {value!r}")
    return int(value)


# Mã băm tệp gốc mà notebook 00 đã đọc: corpus trước, bốn tệp claim sau. corpus_key tính như V4 để dùng lại chỉ mục BM25 và vector e5.
input_hashes = SHARED["input_sha256"]
corpus_key = fingerprint(["title-abstract-nfkc-v1", list(input_hashes.values())[:-4]])

corpus = pq.read_table(SHARED_DIR / "corpus.parquet", columns=["abstract_id", "title", "document", "year", "citation_count"])
doc_ids, doc_titles, documents = (corpus[c].to_pylist() for c in ("abstract_id", "title", "document"))
id_to_row = {aid: i for i, aid in enumerate(doc_ids)}
if len(doc_ids) != EXPECTED_CORPUS or len(id_to_row) != len(doc_ids):
    raise ValueError(f"Corpus có {len(doc_ids):,} dòng, {len(id_to_row):,} ID khác nhau; cần {EXPECTED_CORPUS:,}.")
doc_meta = {name: np.asarray([np.nan if v is None else v for v in corpus[column].to_pylist()], dtype="float32")
            for name, column in (("year", "year"), ("cites", "citation_count"))}
doc_meta = {name: values for name, values in doc_meta.items() if np.isfinite(values).any()}
del corpus
print("Metadata corpus có:", sorted(doc_meta) or "không có")

queries, judgments, shared_fold = {"train": {}, "test": {}}, defaultdict(dict), {}
for row in pq.read_table(SHARED_DIR / "claims.parquet").to_pylist():  # giữ thứ tự dòng: chữ ký cache bản dịch phụ thuộc thứ tự này
    if row["lang"] in LANGUAGES:
        queries[row["split"]][row["lang"], row["claim_id"]] = row["claim"]
        if row["split"] == "train":
            shared_fold[row["claim_id"]] = row["fold"]
for row in pq.read_table(SHARED_DIR / "judgments.parquet").to_pylist():
    if row["lang"] in LANGUAGES:
        judgments[row["lang"], row["claim_id"]][id_to_row[row["abstract_id"]]] = row["label"]
for split in queries:
    ids = {lang: {k[1] for k in queries[split] if k[0] == lang} for lang in LANGUAGES}
    if len(set(map(frozenset, ids.values()))) != 1 or not ids[LANGUAGES[0]]:
        raise ValueError(f"ID {split} của hai ngôn ngữ lệch nhau hoặc trống.")
    if split == "test" and any(len(v) != EXPECTED_TEST_PER_LANGUAGE for v in ids.values()):
        raise ValueError(f"Cần {EXPECTED_TEST_PER_LANGUAGE} claim test mỗi ngôn ngữ.")
if set(judgments) != set(queries["train"]):
    raise ValueError("Nhãn train không khớp danh sách claim train.")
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
if FOLD != shared_fold:
    raise ValueError("Cách chia fold khác notebook 00: kiểm tra SEED và N_FOLDS.")
print(f"{len(doc_ids):,} abstract · {len(claims):,} truy vấn · {len(group_ids)} claim train chia {N_FOLDS} fold")
