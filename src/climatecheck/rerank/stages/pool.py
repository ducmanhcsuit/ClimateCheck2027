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
    của chính dòng (dùng cho pool). outer là tuple: loại mọi fold trong đó (lượt một lồng fold). Đếm theo claim_id (AR và DE cùng claim_id có cùng nhãn), chuẩn hóa theo số
    claim nguồn. Không dùng nhãn test (không có), không dùng điểm Codabench."""
    COLUMNS = ("nn_j_max", "nn_sr_max", "nn_sr_sum", "prior_j", "prior_nei", "prior_sr")  # thứ tự như phép đo offline

    def __init__(self, knn, english_texts):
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
        texts = [english_texts[k] for k in CLAIM_ORDER]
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

    def forget(self, outer):
        """Bỏ cột đã tính cho một outer, để giải phóng bộ nhớ."""
        self._columns.pop(outer, None)

    def excluded(self, key, outer):
        own = FOLD[key[1]] if SPLIT[key] == "train" else None
        outer = outer if isinstance(outer, tuple) else (outer,)
        return tuple(sorted({f for f in (own, *outer) if f is not None}))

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
PRIOR = PriorIndex(PRIOR_KNN, english)

# ---------- Pool gốc (giống V3/V4) ----------
# POOL_BASE giữ đúng định nghĩa v3 (fuse(k, POOL_K)), vì shard điểm và cascade zero-shot trong cache dựa trên nó.
POOL_BASE = {k: fuse(k) for k in tqdm(CLAIM_ORDER, desc="Pool")}


# ---------- Phần mở rộng: lấy từ pool của notebook 06/07 ----------
def external_pool():
    """{claim: {dòng corpus: nguồn}} của POOL_FILE. Nguồn: 0 = pool gốc, 3 = fusion (số của V4.4), 4 = agent."""
    out = {k: {} for k in CLAIM_ORDER}
    table = pq.read_table(POOL_FILE).to_pydict()
    for lang, qid, aid, source in zip(table["lang"], table["claim_id"], table["abstract_id"], table["source"]):
        out[lang, qid][id_to_row[aid]] = {0: 0, 1: 3, 2: 4}[source]
    return out


def v4_pool(key, ext_k=0, nn_claims=0, jina=()):
    """Pool của một phiên V4, chỉ để dựng lại kế hoạch shard điểm cũ."""
    extra = chain(fuse(key, ext_k) if ext_k else (), PRIOR.pool_docs(key, nn_claims) if nn_claims else (), jina)
    return list(dict.fromkeys(chain(POOL_BASE[key], extra)))


EXTERNAL = external_pool()
POOL, POOL_SOURCE, moved = {}, {}, 0
for k in CLAIM_ORDER:
    known = set(POOL_BASE[k])
    # Pool gốc được tính lại ở đây (fp16 trên GPU khác có thể lệch vài ứng viên so với notebook 06).
    added = {i: s or 3 for i, s in EXTERNAL[k].items() if i not in known}
    moved += sum(EXTERNAL[k][i] == 0 for i in added)
    POOL[k] = POOL_BASE[k] + list(added)
    POOL_SOURCE.update({(k, i): 0 for i in POOL_BASE[k]} | {(k, i): s for i, s in added.items()})
if moved:
    print(f"Pool gốc tính lại lệch {moved} / {POOL_K * len(CLAIM_ORDER):,} ứng viên so với notebook 06")
    if moved > 0.02 * POOL_K * len(CLAIM_ORDER):
        raise ValueError("Pool gốc khác notebook 06 quá 2%: nhánh BM25/e5 của hai notebook không cùng dữ liệu hoặc model.")
OLD_POOLS = [{k: v4_pool(k, *flags) for k in CLAIM_ORDER} for flags in REUSE_POOLS]
for path in sorted((CACHE_DIR / "jina_ext").glob("*.json")):  # pool của V4.4
    saved = {(lang, qid): [id_to_row[d] for d in ds] for lang, qid, ds in json.loads(path.read_text())}
    if set(saved) == set(CLAIM_ORDER):
        OLD_POOLS.append({k: v4_pool(k, jina=saved[k]) for k in CLAIM_ORDER})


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
                   for s, name in ((3, "fusion"), (4, "agent"))},
}}
print("Recall pool theo K (train, scheme A):", json.dumps(VALIDATION["pool"]["candidate_recall_curve"]))
print(f"Recall pool gốc → pool {POOL_EXPERIMENT}:", json.dumps(VALIDATION["pool"]["pool_recall_base"]), "→",
      json.dumps(VALIDATION["pool"]["pool_recall_final"]), "· thêm trung bình:", VALIDATION["pool"]["mean_added"])
