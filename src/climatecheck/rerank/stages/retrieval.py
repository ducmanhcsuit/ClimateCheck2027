# ---------- BM25 (SQLite FTS5, title-aware; cùng tên cache với v2.2) ----------
fts_path = CACHE_DIR / f"bm25-title-v2-{corpus_key}.sqlite"
if not fts_path.exists():
    check_budget("dựng chỉ mục BM25")
    with TemporaryDirectory(dir=CACHE_DIR) as tmpdir:
        building = Path(tmpdir) / "bm25.sqlite"
        with closing(sqlite3.connect(building)) as db:
            db.execute("CREATE VIRTUAL TABLE papers USING fts5(title, body, content='', tokenize='porter unicode61')")
            db.executemany("INSERT INTO papers(rowid,title,body) VALUES (?,?,?)",
                           ((i + 1, t, d) for i, (t, d) in enumerate(zip(doc_titles, documents))))
            db.execute("INSERT INTO papers(papers) VALUES ('optimize')")
            db.execute("CREATE VIRTUAL TABLE vocabulary USING fts5vocab(papers, 'row')")
            db.commit()
        building.replace(fts_path)
stopwords = set("a an and are as at be been but by for from has have in into is it its of on or that the their this to was were which with will would can could should they we you these those than then also about how what when there more most some such".split())
expansions = {"co2": "carbon dioxide", "ch4": "methane", "n2o": "nitrous oxide", "carbon dioxide": "co2",
              "methane": "ch4", "nitrous oxide": "n2o", "global warming": "climate change",
              "sea level rise": "sea level", "greenhouse gas": "ghg", "ghg": "greenhouse gas"}


def terms(text):
    return [s for s in re.findall(r"[a-z0-9]+", clean(text).lower()) if s not in stopwords]


def lexical_query(db, text):
    """Trả về (nhánh đầy đủ, nhánh từ hiếm); mỗi nhánh là (danh sách chỉ số, điểm = -bm25)."""
    normalized = clean(text).lower()
    extra = [alias for phrase, alias in expansions.items() if re.search(r"\b" + re.escape(phrase) + r"\b", normalized)]
    words = list(dict.fromkeys(terms(" ".join([normalized, *extra]))))[:64]
    if not words:
        return ([], []), ([], [])

    def search(ws, title_weight):
        if not ws:
            return [], []
        expr = " OR ".join(f'"{w}"' for w in ws)
        sql = "SELECT rowid, bm25(papers, ?, 1.0) FROM papers WHERE papers MATCH ? ORDER BY 2 LIMIT ?"
        found = db.execute(sql, (title_weight, expr, BRANCH_K)).fetchall()
        return [r - 1 for r, _ in found], [-s for _, s in found]

    marks = ",".join("?" for _ in words)
    dfs = dict(db.execute(f"SELECT term, doc FROM vocabulary WHERE term IN ({marks})", words))
    rare = sorted(dfs, key=lambda w: (dfs[w], w))[:8]
    return search(words, 2.0), (search(rare, 3.0) if len(rare) >= 3 else ([], []))


BRANCHES = {}  # tên nhánh -> {claim key: (chỉ số abstract, điểm)}
with closing(sqlite3.connect(fts_path)) as db:
    for view in VIEWS:
        full, rare = {}, {}
        for k in tqdm(claims, desc=f"BM25 {view}"):
            full[k], rare[k] = lexical_query(db, VIEW_TEXT[view][k])
        BRANCHES[f"bm25_{view}"], BRANCHES[f"bm25rare_{view}"] = full, rare
    # Nhánh của bản dịch AR thứ hai để riêng: BRANCHES quyết định pool gốc và cascade, vốn phải giữ nguyên. Claim DE lấy lại nhánh cũ.
    MT2_KEYS = [k for k in CLAIM_ORDER if k[0] == "ar"] if MT2_NEEDED else []
    MT2_BRANCHES = {name: dict(BRANCHES[f"{name}_{VIEWS[0]}"]) for name in ("bm25", "bm25rare")} if MT2_NEEDED else {}
    for k in tqdm(MT2_KEYS, desc="BM25 mt2", disable=not MT2_NEEDED):
        MT2_BRANCHES["bm25"][k], MT2_BRANCHES["bm25rare"][k] = lexical_query(db, VIEW_TEXT["mt2"][k])
    # Như MT2_BRANCHES, nhưng claim DE dùng nhánh của bản dịch DE thứ hai (chỉ khi chạy mt2_de).
    MT2_DE_KEYS = [k for k in CLAIM_ORDER if k[0] == "de"] if MT2_DE_NEEDED else []
    MT2_DE_BRANCHES = {name: dict(MT2_BRANCHES[name]) for name in ("bm25", "bm25rare")} if MT2_DE_NEEDED else {}
    for k in tqdm(MT2_DE_KEYS, desc="BM25 mt2de", disable=not MT2_DE_NEEDED):
        MT2_DE_BRANCHES["bm25"][k], MT2_DE_BRANCHES["bm25rare"][k] = lexical_query(db, VIEW_TEXT["mt2de"][k])

# ---------- Dense (multilingual-e5-base; cùng chữ ký cache vector corpus với v2.2) ----------
dense_key = fingerprint([corpus_key, model_ids["dense"], DENSE_LENGTH, BLOCK_SIZE, "e5-mean-l2-v1",
                         metadata.version("transformers"), metadata.version("tokenizers")])
dense_dir = CACHE_DIR / f"e5-{dense_key}"
dense_dir.mkdir(exist_ok=True)


def encode(texts, tokenizer, model, device):
    pieces = []
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for positions in batches(order, DENSE_BATCH):
        tokens = tokenizer([texts[i] for i in positions], padding=True, truncation=True,
                           max_length=DENSE_LENGTH, return_tensors="pt").to(device)
        hidden = model(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        mean = (hidden * mask).sum(1, dtype=torch.float32) / mask.sum(1).clamp(min=1)
        vectors = torch.nn.functional.normalize(mean, dim=-1)
        if not torch.isfinite(vectors).all():
            raise ValueError("Vector dense không hợp lệ.")
        pieces.append(vectors.cpu().numpy())
    return np.concatenate(pieces)[np.argsort(order)]


def dense_job(job, tokenizer, model, device):
    kind, part = job
    if kind != "corpus":
        vectors = encode(["query: " + VIEW_TEXT[kind][k] for k in part], tokenizer, model, device)
        return {(kind, k): v for k, v in zip(part, vectors, strict=True)}
    chunk = documents[part:part + BLOCK_SIZE]
    vectors = encode(["passage: " + text for text in chunk], tokenizer, model, device)
    dest = dense_dir / f"{part}.npy"
    temp = dest.with_suffix(f".{RUN_ID}.tmp")
    with temp.open("wb") as f:
        np.save(f, vectors.astype("float16"), allow_pickle=False)
    temp.replace(dest)
    return {}


starts = list(range(0, len(documents), BLOCK_SIZE))
corpus_jobs = [("corpus", i) for i in starts if not (dense_dir / f"{i}.npy").is_file()]
if corpus_jobs:
    check_budget("encode corpus")
dense_kinds = ["original"] + VIEWS
jobs = corpus_jobs + [(kind, keys) for kind in dense_kinds for keys in batches(CLAIM_ORDER, DENSE_BATCH * 4)]
jobs += [("mt2", keys) for keys in batches(MT2_KEYS, DENSE_BATCH * 4)]  # để cuối: các lô cũ giữ nguyên thành phần
jobs += [("mt2de", keys) for keys in batches(MT2_DE_KEYS, DENSE_BATCH * 4)]
query_vectors = dict(chain.from_iterable(x.items() for x in parallel_inference("dense", jobs, dense_job)))
index = faiss.IndexFlatIP(next(iter(query_vectors.values())).shape[0])
for start in starts:
    block = np.load(dense_dir / f"{start}.npy", allow_pickle=False).astype("float32")
    if block.shape != (min(BLOCK_SIZE, len(documents) - start), index.d):
        raise ValueError(f"Sai kích thước khối dense tại {start}.")
    faiss.normalize_L2(block)
    index.add(block)
for kind in dense_kinds:
    matrix = np.stack([query_vectors[kind, k] for k in CLAIM_ORDER]).astype("float32")
    sims, neighbors = index.search(matrix, min(BRANCH_K, index.ntotal))
    name = "dense_orig" if kind == "original" else f"dense_{kind}"
    BRANCHES[name] = {k: (n.tolist(), s.tolist()) for k, n, s in zip(CLAIM_ORDER, neighbors, sims, strict=True)}
if MT2_NEEDED:
    sims, neighbors = index.search(np.stack([query_vectors["mt2", k] for k in MT2_KEYS]).astype("float32"), min(BRANCH_K, index.ntotal))
    MT2_BRANCHES["dense"] = BRANCHES[f"dense_{VIEWS[0]}"] | {k: (n.tolist(), s.tolist()) for k, n, s in zip(MT2_KEYS, neighbors, sims, strict=True)}
if MT2_DE_NEEDED:
    sims, neighbors = index.search(np.stack([query_vectors["mt2de", k] for k in MT2_DE_KEYS]).astype("float32"), min(BRANCH_K, index.ntotal))
    MT2_DE_BRANCHES["dense"] = MT2_BRANCHES["dense"] | {k: (n.tolist(), s.tolist()) for k, n, s in zip(MT2_DE_KEYS, neighbors, sims, strict=True)}
del index, block, query_vectors
print("Nhánh truy hồi:", sorted(BRANCHES))
