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
    mandatory = set(i for _, r in views for i in r[:QUOTA])  # giữ top đầu của mọi nhánh (quota cố định như v3)
    selected = set(mandatory)
    for i in fused:
        if len(selected) >= limit:
            break
        selected.add(i)
    return [i for i in fused if i in selected]



def gold(key, scheme="A"):
    wanted = LABELS if scheme == "B" else LABELS[:2]
    return {i for i, label in judgments[key].items() if label in wanted}


def judged_nonrelevant(key, scheme="A"):
    return set(judgments[key]) - gold(key, scheme)


# ---------- Prior từ annotation train (CPU), lồng theo fold ----------
class PriorIndex:
    """Abstract có annotation với claim train khác, và với claim train láng giềng (TF-IDF trên view chính).

    columns(outer): feature cho mọi dòng khi model "ngoài fold outer". Dòng của claim fold g chỉ thấy nhãn của
    các fold ngoài {g, outer}; dòng test và dòng fold outer thấy mọi fold khác outer. outer=None: chỉ loại fold
    của chính dòng (dùng cho pool). Đếm theo claim_id (AR và DE cùng claim_id có cùng nhãn), chuẩn hóa theo số
    claim nguồn. Không dùng nhãn test (không có), không dùng điểm Codabench."""
    COLUMNS = ("nn_j_max", "nn_sr_max", "nn_sr_sum", "prior_j", "prior_nei", "prior_sr")  # thứ tự như phép đo offline

    def __init__(self, knn):
        self.knn = knn
        self.ids = sorted({k[1] for k in train_keys})
        self.id_fold = np.asarray([FOLD[q] for q in self.ids])
        self.fold_size = np.bincount(self.id_fold, minlength=N_FOLDS).astype("float64")
        labels = defaultdict(dict)
        for k in train_keys:
            labels[k[1]].update(judgments[k])
        self.sr_count = defaultdict(lambda: np.zeros(N_FOLDS))
        self.j_count = defaultdict(lambda: np.zeros(N_FOLDS))
        self.sr_claims, self.j_claims = defaultdict(list), defaultdict(list)
        for pos, q in enumerate(self.ids):
            f = FOLD[q]
            for idx, label in labels[q].items():
                self.j_count[idx][f] += 1
                self.j_claims[idx].append(pos)
                if label in LABELS[:2]:
                    self.sr_count[idx][f] += 1
                    self.sr_claims[idx].append(pos)
        texts = [english[k] for k in CLAIM_ORDER]
        vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), stop_words="english")
        matrix = vectorizer.fit_transform(texts)
        row = {k: r for r, k in enumerate(CLAIM_ORDER)}
        self.sim = {}
        for lang in LANGUAGES:
            keys = [k for k in CLAIM_ORDER if k[0] == lang]
            sources = [row[(lang, q)] for q in self.ids]
            sims = (matrix[[row[k] for k in keys]] @ matrix[sources].T).toarray()
            self.sim.update(zip(keys, sims))
        self.own = {q: pos for pos, q in enumerate(self.ids)}
        self._neighbors, self._columns = {}, {}

    def excluded(self, key, outer):
        own = FOLD[key[1]] if SPLIT[key] == "train" else None
        return tuple(sorted({f for f in (own, outer) if f is not None}))

    def neighbors(self, key, excl):
        """{vị trí claim nguồn: độ tương đồng} của knn claim train gần nhất không thuộc fold bị loại."""
        if (key, excl) not in self._neighbors:
            allowed = ~np.isin(self.id_fold, excl)
            if key[1] in self.own:
                allowed[self.own[key[1]]] = False
            sims = np.where(allowed, self.sim[key], -1.0)
            top = np.argsort(-sims, kind="stable")[:self.knn]
            self._neighbors[key, excl] = {int(t): float(sims[t]) for t in top if sims[t] > 0}
        return self._neighbors[key, excl]

    def pool_docs(self, key, n_claims):
        """Abstract có annotation của n_claims claim láng giềng (fold khác), sắp theo độ tương đồng giảm dần."""
        excl = self.excluded(key, None)
        best = {}
        for pos, s in sorted(self.neighbors(key, excl).items(), key=lambda t: -t[1])[:n_claims]:
            for idx in labels_of_claim[self.ids[pos]]:
                best[idx] = max(best.get(idx, -1.0), s)
        return sorted(best, key=lambda i: (-best[i], doc_ids[i]))

    def columns(self, row_keys_, outer):
        if outer in self._columns:
            return self._columns[outer]
        n = len(row_keys_)
        out = {c: np.zeros(n, dtype="float32") for c in self.COLUMNS}
        mask_of = {}
        for j, (key, idx) in enumerate(row_keys_):
            if idx not in self.j_count:
                continue
            excl = self.excluded(key, outer)
            if excl not in mask_of:
                mask = np.ones(N_FOLDS, bool)
                mask[list(excl)] = False
                mask_of[excl] = (mask, self.fold_size[mask].sum())
            mask, n_src = mask_of[excl]
            sr = self.sr_count[idx][mask].sum() if idx in self.sr_count else 0.
            jd = self.j_count[idx][mask].sum()
            out["prior_sr"][j] = sr / n_src * 100
            out["prior_j"][j] = jd / n_src * 100
            out["prior_nei"][j] = (jd - sr) / n_src * 100
            neigh = self.neighbors(key, excl)
            srs = [neigh[p] for p in self.sr_claims.get(idx, ()) if p in neigh]
            js = [neigh[p] for p in self.j_claims[idx] if p in neigh]
            out["nn_sr_max"][j] = max(srs, default=0.)
            out["nn_sr_sum"][j] = sum(srs)
            out["nn_j_max"][j] = max(js, default=0.)
        self._columns[outer] = out
        return out


labels_of_claim = defaultdict(dict)
for k in train_keys:
    labels_of_claim[k[1]].update(judgments[k])
PRIOR = PriorIndex(PRIOR_KNN)

# ---------- Pool: pool gốc của v3 (cache dùng lại được) + phần mở rộng v4 ----------
# POOL_BASE giữ đúng định nghĩa v3 (fuse(k, POOL_K)), vì shard điểm và cascade zero-shot trong cache dựa trên nó.
POOL_BASE = {k: fuse(k) for k in tqdm(CLAIM_ORDER, desc="Pool")}


# ---------- v4.4: JINA_POOL ứng viên ngoài pool gốc, chọn bằng logistic regression ngoài fold ----------
def jina_branches():
    """Đọc top ứng viên jina đã tính local; dừng nếu claim hoặc bản dịch khác với lúc tính vector."""
    data = np.load(JINA_FILE, allow_pickle=False)
    keys = list(zip(data["lang"].tolist(), data["claim_id"].tolist()))
    if set(keys) != set(CLAIM_ORDER) or len(keys) != len(CLAIM_ORDER):
        raise ValueError(f"{JINA_FILE}: tập claim khác với dữ liệu đang gắn")
    out = {}
    for kind, texts in (("orig", VIEW_TEXT["original"]), ("en", english)):
        wrong = [k for k, h in zip(keys, data[f"{kind}_sha"].tolist()) if hashlib.sha256(texts[k].encode("utf-8")).hexdigest()[:16] != h]
        if wrong:
            raise ValueError(f"{JINA_FILE}: văn bản '{kind}' của {len(wrong)} claim khác lúc tính vector, ví dụ {wrong[:3]}")
        docs_, sims = data[f"{kind}_doc"][:, :JINA_DEPTH], data[f"{kind}_sim"][:, :JINA_DEPTH]
        if docs_.shape[1] < JINA_DEPTH:
            raise ValueError(f"{JINA_FILE}: chỉ có {docs_.shape[1]} ứng viên mỗi claim, cần JINA_DEPTH={JINA_DEPTH}")
        out[f"jina_{kind}"] = {k: ([id_to_row[d] for d in ds], ss) for k, ds, ss in zip(keys, docs_.tolist(), sims.tolist())}
    return out, json.loads(str(data["meta"]))


def jina_features(key, branches):
    """Ứng viên = hợp các nhánh; mỗi nhánh cho log hạng, có mặt, điểm, khoảng cách tới điểm đầu, nghịch đảo hạng."""
    ranked = [(b[key][0], b[key][1]) for b in branches]
    cand = np.asarray(sorted(set().union(*(idxs for idxs, _ in ranked))))
    cols = []
    for (idxs, scores), depth in zip(ranked, [BRANCH_K] * (len(branches) - 2) + [JINA_DEPTH] * 2):
        at = {i: r for r, i in enumerate(idxs)}
        s = np.asarray(scores if len(scores) else [0.], dtype="float64")
        r = np.asarray([at.get(i, -1) for i in cand])
        hit = r >= 0
        v = np.where(hit, s[np.clip(r, 0, len(s) - 1)], s[-1])
        cols += [np.log1p(np.where(hit, r, depth) + 1), hit, v, v - s[0], np.where(hit, 1 / (RRF_K + 1 + r), 0)]
    cols += [np.full(len(cand), float(not all(idxs for idxs, _ in ranked))), np.log1p([len(documents[i]) for i in cand]),
             np.full(len(cand), float(key[0] == "ar"))]
    return cand, np.stack(cols, 1).astype("float32")


def jina_extension():
    """{claim: JINA_POOL ứng viên ngoài POOL_BASE}. Claim train do model không học trên fold của nó chọn; claim test theo trung
    bình điểm của N_FOLDS model. Nhãn chỉ quyết định tập được chọn; thứ tự trong phần thêm là hạng jina, không dùng nhãn."""
    jina, meta = jina_branches()
    branches = [BRANCHES[b] for b in sorted(BRANCHES)] + [jina["jina_en"], jina["jina_orig"]]
    # Lưu kết quả theo danh sách ứng viên (không theo điểm thực), để phiên chạy lại có đúng pool cũ và dùng lại được shard.
    sig = fingerprint(["jina-ext-v1", file_hash(JINA_FILE), JINA_POOL, JINA_DEPTH, N_FOLDS, SEED, sorted(FOLD.items()), corpus_key,
                       [[k[0], k[1], POOL_BASE[k], sorted((i, l) for i, l in judgments.get(k, {}).items()) if SPLIT[k] == "train" else None]
                        for k in CLAIM_ORDER],
                       [[b[k][0] for k in CLAIM_ORDER] for b in branches]])
    path = CACHE_DIR / "jina_ext" / f"{sig[:40]}.json"
    if path.is_file():
        return {(lang, qid): [id_to_row[d] for d in ds] for lang, qid, ds in json.loads(path.read_text())}, meta
    feats = {k: jina_features(k, branches) for k in tqdm(CLAIM_ORDER, desc="Feature chọn pool jina")}
    total = {k: np.zeros(len(feats[k][0])) for k in CLAIM_ORDER}
    for f in range(N_FOLDS):
        fit = [k for k in train_keys if FOLD[k[1]] != f and gold(k)]
        X = np.concatenate([feats[k][1] for k in fit])
        y = np.concatenate([np.isin(feats[k][0], list(gold(k))) for k in fit])
        mu, sd = X.mean(0), X.std(0) + 1e-6
        model = LogisticRegression(max_iter=1000).fit((X - mu) / sd, y)
        for k in CLAIM_ORDER:
            if SPLIT[k] == "test" or FOLD[k[1]] == f:
                total[k] += model.decision_function((feats[k][1] - mu) / sd)
    out = {}
    for k in CLAIM_ORDER:
        base = set(POOL_BASE[k])
        order = [i for i in feats[k][0][np.argsort(-total[k], kind="stable")].tolist() if i not in base][:JINA_POOL]
        best = {}
        for b in (jina["jina_en"], jina["jina_orig"]):
            for r, i in enumerate(b[k][0]):
                best[i] = min(best.get(i, r), r)
        out[k] = sorted(order, key=lambda i: (best.get(i, JINA_DEPTH), doc_ids[i]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([[k[0], k[1], [doc_ids[i] for i in v]] for k, v in out.items()]))
    tmp.replace(path)
    return out, meta


def extended_pool(key, ext_k, nn_claims, jina=()):
    """{abstract: nguồn} theo thứ tự trong pool. Nguồn: 0 = pool gốc, 1 = fusion, 2 = láng giềng có annotation, 3 = jina."""
    source = {i: 0 for i in POOL_BASE[key]}
    for s, extra in ((1, fuse(key, ext_k) if ext_k else ()), (2, PRIOR.pool_docs(key, nn_claims) if nn_claims else ()), (3, jina)):
        for i in extra:
            source.setdefault(i, s)
    return source


JINA_EXT, JINA_META = jina_extension() if JINA_POOL else ({}, None)
POOL, POOL_SOURCE = {}, {}
for k in CLAIM_ORDER:
    source = extended_pool(k, POOL_EXT_K, NN_POOL_CLAIMS, JINA_EXT.get(k, ()))
    POOL[k] = list(source)
    POOL_SOURCE.update({(k, i): s for i, s in source.items()})
# Pool của các phiên trước, chỉ để tìm lại shard điểm cũ (07_scorers); không đưa thêm ứng viên nào vào POOL.
OLD_POOLS = [{k: list(extended_pool(k, *flags)) for k in CLAIM_ORDER} for flags in REUSE_POOLS] if JINA_POOL else []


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


def paired_bootstrap(per_a, per_b, lang, rng):
    keys = sorted(k for k in per_a if k in per_b and k[0] == lang)
    if not keys:
        return None
    diff = np.asarray([per_a[k]["mean"] - per_b[k]["mean"] for k in keys])
    samples = diff[rng.integers(0, len(diff), size=(BOOTSTRAP_SAMPLES, len(diff)))].mean(1)
    lo, hi = np.percentile(samples, [5, 95])
    return {"delta": float(diff.mean()), "ci90": [float(lo), float(hi)], "n": len(keys), "better": bool(lo > 0)}


def average_languages(per_claim):
    """Trung bình AR và DE của cùng claim_id, dưới ngôn ngữ giả "avg": gộp hai ngôn ngữ để bớt nhiễu khi so ghép cặp."""
    ids = sorted({k[1] for k in per_claim if all((lang, k[1]) in per_claim for lang in LANGUAGES)})
    return {("avg", q): {"mean": float(np.mean([per_claim[lang, q]["mean"] for lang in LANGUAGES]))} for q in ids}


def compare_t1(per_a, per_b, rng):
    """Δ T1 ghép cặp của a so với b, CI 90%: từng ngôn ngữ và trung bình hai ngôn ngữ."""
    return ({lang: paired_bootstrap(per_a, per_b, lang, rng) for lang in LANGUAGES}
            | {"avg": paired_bootstrap(average_languages(per_a), average_languages(per_b), "avg", rng)})


def show_t1(comparison):
    return " · ".join(f"{lang} {r['delta']:+.4f} [{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}]{'*' if r['better'] else ''}"
                      for lang, r in comparison.items() if r)


def by_lang(keys, lang):
    return [k for k in keys if k[0] == lang]


# Chẩn đoán truy hồi trên toàn bộ train (không chọn tham số nào ở đây).
VALIDATION = {"pool": {
    "quota": QUOTA,
    "branch_recall@600": {lang: {b: recall_at(by_lang(train_keys, lang), {k: BRANCHES[b][k][0] for k in train_keys}, BRANCH_K)
                                 for b in sorted(BRANCHES)} for lang in LANGUAGES},
    "candidate_recall_curve": {lang: {cut: recall_at(by_lang(train_keys, lang), {k: fuse(k, cut) for k in by_lang(train_keys, lang)}, cut)
                                      for cut in (50, 100, 200, 280, 400, 600) if cut <= BRANCH_K} for lang in LANGUAGES},
    "pool_recall_base": {lang: recall_at(by_lang(train_keys, lang), POOL_BASE, 10**6) for lang in LANGUAGES},
    "pool_recall_final": {lang: recall_at(by_lang(train_keys, lang), POOL, 10**6) for lang in LANGUAGES},
    "pool_recall_B": {lang: recall_at(by_lang(train_keys, lang), POOL, 10**6, "B") for lang in LANGUAGES},
    "mean_pool_size": float(np.mean([len(POOL[k]) for k in CLAIM_ORDER])),
    "mean_added": {name: float(np.mean([sum(POOL_SOURCE[k, i] == s for i in POOL[k]) for k in CLAIM_ORDER]))
                   for s, name in ((1, "ext"), (2, "nn"), (3, "jina"))},
}}
print("Recall pool theo K (train, scheme A):", json.dumps(VALIDATION["pool"]["candidate_recall_curve"]))
print("Recall pool gốc → pool v4:", json.dumps(VALIDATION["pool"]["pool_recall_base"]), "→",
      json.dumps(VALIDATION["pool"]["pool_recall_final"]), "· thêm trung bình:", VALIDATION["pool"]["mean_added"])
