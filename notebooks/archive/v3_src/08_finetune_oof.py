%%cc_stage 08_finetune_oof
# Cross-fitting: model fold f học trên claim train ngoài fold f, chấm claim train trong fold f và toàn bộ test.
# Điểm train là out-of-fold; điểm test là trung bình N_FOLDS model. Chỉ chạy khi thí nghiệm cần bgeft / nliFT.
FT_DIR = CACHE_DIR / "finetune"
TEST_IDS = {k[1] for k in test_keys}


def trainable(model, layers):
    model.base_model.requires_grad_(False)
    for layer in model.base_model.encoder.layer[-layers:]:
        layer.requires_grad_(True)
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def fit_loop(model, params, steps, loss_fn, device, desc):
    optimizer = torch.optim.AdamW(params.values(), lr=FT_LR)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    model.train()
    for step, item in enumerate(tqdm(steps, desc=desc, mininterval=30)):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            loss = loss_fn(item, step)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    model.eval()
    return {n: p.detach().to("cpu", torch.float16).clone() for n, p in params.items()}


def bge_steps(fold, rng):
    positive = LABELS[:2] if FT_POSITIVE == "SR" else LABELS
    groups = []
    for k in train_keys:
        if FOLD[k[1]] == fold:
            continue
        labels = judgments[k]
        pos = [i for i, l in sorted(labels.items()) if l in positive]
        nei = [i for i, l in sorted(labels.items()) if l not in positive] if FT_NEI == "negative" else []
        unjudged = [i for i in CASCADE[k][FT_NEG_RANKS[0]:FT_NEG_RANKS[1]] if i not in labels]
        for p in pos[:FT_MAX_POS]:
            n_nei = min(len(nei), (FT_GROUP - 1) // 2)
            negs = rng.sample(nei, n_nei) + rng.sample(unjudged, min(len(unjudged), FT_GROUP - 1 - n_nei))
            if negs:
                groups.append((k, [p] + negs))
    steps = [g for _ in range(FT_EPOCHS) for g in rng.sample(groups, len(groups))]
    return steps


def train_bge(fold, device):
    tokenizer, model = load_model("rank", device, training=True)
    params = trainable(model, FT_LAYERS)
    steps = bge_steps(fold, random.Random(SEED * 100 + fold))
    target = torch.zeros(1, dtype=torch.long, device=device)

    def loss_fn(item, step):
        key, group = item
        texts = english if step % 2 else claims  # luân phiên view gốc / view tiếng Anh như v2
        logits = ce_logits([(key, i) for i in group], texts, tokenizer, model, device, RANK_LENGTH)
        return torch.nn.functional.cross_entropy(logits[None, :], target)  # listwise: positive ở vị trí 0

    return fit_loop(model, params, steps, loss_fn, device, f"bgeft fold {fold}")


def train_nli(fold, device):
    tokenizer, model = load_model("nli", device, training=True)
    params = trainable(model, NLI_FT_LAYERS)
    fit = [(k, i) for k in train_keys if FOLD[k[1]] != fold for i in sorted(judgments[k])]
    counts = np.bincount([LABELS.index(judgments[k][i]) for k, i in fit], minlength=3)
    weights = torch.tensor(np.clip(np.sqrt(counts.sum() / (3 * np.maximum(counts, 1))), .5, 2.), dtype=torch.float32, device=device)
    rng = random.Random(SEED * 100 + fold)
    steps = [chunk for _ in range(NLI_FT_EPOCHS) for chunk in batches(rng.sample(fit, len(fit)), 4)]

    def loss_fn(chunk, step):
        logits = nli_logits(chunk, tokenizer, model, device)
        labels = torch.tensor([LABELS.index(judgments[k][i]) for k, i in chunk], device=device)
        return torch.nn.functional.cross_entropy(logits, labels, weight=weights)

    return fit_loop(model, params, steps, loss_fn, device, f"nliFT fold {fold}")


FT_SPECS = {
    "bgeft": dict(role="rank", train=train_bge,
                  config=[model_ids["rank"], FT_POSITIVE, FT_NEI, FT_NEG_RANKS, FT_GROUP, FT_MAX_POS, FT_LAYERS,
                          FT_EPOCHS, FT_LR, POOL_K, "listwise-v1"]),
    "nliFT": dict(role="nli", train=train_nli,
                  config=[model_ids.get("nli"), NLI_FT_LAYERS, NLI_FT_EPOCHS, FT_LR, NLI_LENGTH, "ce-weighted-v1"]),
}


def state_sig(name):
    return fingerprint([name, FT_SPECS[name]["config"], N_FOLDS, SEED, sorted(FOLD.items()), text_sig(VIEWS[0])])


def fold_states(name, folds):
    """Nạp state fine-tune từ cache, hoặc huấn luyện các fold còn thiếu song song trên các GPU."""
    spec = FT_SPECS[name]
    sig = state_sig(name)
    paths = {f: FT_DIR / f"{name}-{sig[:32]}-fold{f}.pt" for f in folds}
    todo = [f for f in folds if not paths[f].is_file()]
    if todo:
        check_budget(f"fine-tune {name}")
        FT_DIR.mkdir(parents=True, exist_ok=True)
        queue = list(todo)

        def worker(device):
            if device.startswith("cuda"):
                torch.cuda.set_device(device)
            while True:
                try:
                    fold = queue.pop(0)
                except IndexError:
                    return
                check_budget(f"fine-tune {name} fold {fold}")
                state = spec["train"](fold, device)
                temp = paths[fold].with_suffix(f".{RUN_ID}.tmp")
                torch.save(state, temp)
                temp.replace(paths[fold])
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        with ThreadPoolExecutor(max_workers=min(len(DEVICES), len(todo))) as pool:
            list(pool.map(worker, DEVICES[:len(todo)]))
    return paths


def oof_scores(name, pairs_of, score_batch, columns, batch_size, suffix=""):
    """Chấm các cặp bằng model fold: train lấy model của fold chứa claim, test lấy trung bình các fold."""
    spec = FT_SPECS[name]
    plans = {f: {k: v for k, v in pairs_of.items() if v and (k[1] in TEST_IDS or FOLD.get(k[1]) == f)} for f in range(N_FOLDS)}
    sigs = {f: [state_sig(name), f] for f in range(N_FOLDS)}
    needs = [f for f in range(N_FOLDS)
             if any(not p.is_file() for p, _ in plan_scorer(f"{name}{suffix}_f{f}", sigs[f], plans[f]))]
    paths = fold_states(name, needs) if needs else {}
    per_fold = {}
    for f in range(N_FOLDS):
        tuned = torch.load(paths[f], map_location="cpu") if f in paths else None
        per_fold[f] = run_scorer(f"{name}{suffix}_f{f}", spec["role"], sigs[f], plans[f],
                                 score_batch, columns, batch_size, tuned)
    merged = {c: {} for c in columns}
    for c in columns:
        test_sum = defaultdict(list)
        for f in range(N_FOLDS):
            for (k, i), v in per_fold[f][c].items():
                if k[1] in TEST_IDS:
                    test_sum[k, i].append(v)
                elif FOLD[k[1]] == f:
                    merged[c][k, i] = v
        merged[c].update({pair: float(np.mean(vs)) for pair, vs in test_sum.items()})
    return merged


if "bgeft" in NEEDED_SCORERS:
    ft_pairs = {k: CASCADE[k][:FT_POOL] for k in CLAIM_ORDER}
    for suffix, view in VIEW_SUFFIX.items():
        found = oof_scores("bgeft", ft_pairs, ce_scorer(view), ["score"], RANK_BATCH, suffix=f"_{suffix}")
        SCORES[f"bgeft_{suffix}"] = found["score"]


def add_nliFT(pairs_of, suffix=""):
    found = oof_scores("nliFT", pairs_of, nli_batch, NLI_COLUMNS, NLI_BATCH, suffix=suffix)
    for c in NLI_COLUMNS:
        SCORES.setdefault(f"nliFT_{c}", {}).update(found[c])


if "nliFT" in NEEDED_SCORERS:
    add_nliFT(NLI_PAIRS)
print("Score store:", json.dumps(SCORER_INFO))
