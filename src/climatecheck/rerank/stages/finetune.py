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


def oof_plans(name, pairs_of):
    """(cặp, chữ ký) của từng model fold: claim train trong fold đó và mọi claim test."""
    plans = {f: {k: v for k, v in pairs_of.items() if v and (k[1] in TEST_IDS or FOLD.get(k[1]) == f)} for f in range(N_FOLDS)}
    return plans, {f: [state_sig(name), f] for f in range(N_FOLDS)}


def merge_folds(per_fold, columns, partial_ok=False):
    merged = {c: {} for c in columns}
    for c in columns:
        test_sum = defaultdict(list)
        for f in range(N_FOLDS):
            for (k, i), v in per_fold[f][c].items():
                if k[1] in TEST_IDS:
                    test_sum[k, i].append(v)
                elif FOLD[k[1]] == f:
                    merged[c][k, i] = v
        merged[c].update({pair: float(np.mean(vs)) for pair, vs in test_sum.items() if not partial_ok or len(vs) == N_FOLDS})
    return merged


def oof_scores(name, pairs_of, score_batch, columns, batch_size, suffix=""):
    """Chấm các cặp bằng model fold: train lấy model của fold chứa claim, test lấy trung bình các fold."""
    spec = FT_SPECS[name]
    plans, sigs = oof_plans(name, pairs_of)
    needs = [f for f in range(N_FOLDS)
             if any(not p.is_file() for p, _ in plan_scorer(f"{name}{suffix}_f{f}", sigs[f], plans[f]))]
    paths = fold_states(name, needs) if needs else {}
    per_fold = {}
    for f in range(N_FOLDS):
        tuned = torch.load(paths[f], map_location="cpu") if f in paths else None
        if tuned is not None and "apply" in spec:  # LoRA: gắn adapter vào model thay vì nạp đè trọng số
            tuned = partial(spec["apply"], tuned)
        per_fold[f] = run_scorer(f"{name}{suffix}_f{f}", spec["role"], sigs[f], plans[f],
                                 score_batch, columns, batch_size, tuned)
    return merge_folds(per_fold, columns)


def oof_layers(name, layers, score_batch, columns, batch_size, suffix="", old=()):
    """Như run_layers: lớp đầu giữ kế hoạch shard v3, lớp sau chỉ chấm cặp chưa có điểm (sau khi lấy lại điểm phiên trước)."""
    def lookup(todo):  # cặp test chỉ dùng lại khi có điểm của đủ N_FOLDS model
        plans, sigs = oof_plans(name, todo)
        return merge_folds({f: cached_scores(f"{name}{suffix}_f{f}", sigs[f], plans[f], columns) for f in range(N_FOLDS)}, columns, True)

    result = {c: {} for c in columns}
    for n, pairs_of in enumerate(layers):
        if n == 1:
            first = set(result[columns[0]])
            stored = reuse_scores(f"{name}{suffix}", state_sig(name), result, layers, old, columns, lookup)
        todo = delta_pairs(pairs_of, result[columns[0]])
        if todo:
            for c, values in oof_scores(name, todo, score_batch, columns, batch_size, suffix=suffix).items():
                result[c].update(values)
    if len(layers) > 1:
        save_pairs(f"{name}{suffix}", state_sig(name), result, set(result[columns[0]]) - first - stored, columns)
    return result


if "bgeft" in NEEDED_SCORERS:
    ELIGIBLE["bgeft"] = {k: eligible(k, FT_POOL) for k in CLAIM_ORDER}
    ft_layers = [{k: CASCADE[k][:FT_POOL] for k in CLAIM_ORDER}, ELIGIBLE["bgeft"]]
    for suffix, view in VIEW_SUFFIX.items():
        found = oof_layers("bgeft", ft_layers, ce_scorer(view), ["score"], RANK_BATCH, suffix=f"_{suffix}", old=old_eligible(FT_POOL))
        SCORES[f"bgeft_{suffix}"] = found["score"]


def add_nliFT(layers, suffix="", old=()):
    found = oof_layers("nliFT", layers, nli_batch, NLI_COLUMNS, NLI_BATCH, suffix=suffix, old=old)
    for c in NLI_COLUMNS:
        SCORES.setdefault(f"nliFT_{c}", {}).update(found[c])


if "nliFT" in NEEDED_SCORERS:
    add_nliFT(NLI_LAYERS, old=old_eligible(NLI_POOL))


# ---------- v4.2: Qwen3-Reranker + LoRA ("qwenft"), xếp lại top QFT_POOL ----------
class LoRALinear(torch.nn.Module):
    """Linear đóng băng (fp16 trên GPU) + nhánh hạng thấp fp32. B = 0 lúc đầu nên model xuất phát đúng bằng zero-shot."""

    def __init__(self, base, generator):
        super().__init__()
        self.base = base
        device = base.weight.device
        bound = 1 / base.in_features ** 0.5
        # Ghi rõ fp32: khi luồng kia đang nạp model fp16, dtype mặc định của cả process tạm thời là fp16.
        a = torch.empty(QFT_RANK, base.in_features, dtype=torch.float32).uniform_(-bound, bound, generator=generator)
        self.lora_A = torch.nn.Parameter(a.to(device, torch.float32))
        self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, QFT_RANK, device=device, dtype=torch.float32))

    def forward(self, x):
        out = self.base(x)
        low = torch.nn.functional.linear(torch.nn.functional.linear(x.float(), self.lora_A), self.lora_B)
        return out + (low * (QFT_ALPHA / QFT_RANK)).to(out.dtype)


QFT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


def add_lora(model, seed):
    """Đóng băng model, gắn LoRA vào attention của QFT_LAYERS layer cuối; trả về {tên: tham số LoRA}."""
    generator = torch.Generator().manual_seed(seed)  # generator riêng: hai GPU huấn luyện song song vẫn tất định
    model.requires_grad_(False)
    for layer in model.model.layers[-QFT_LAYERS:]:
        for target in QFT_TARGETS:
            setattr(layer.self_attn, target, LoRALinear(getattr(layer.self_attn, target), generator))
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def apply_lora(state, model):
    params = add_lora(model, 0)
    if set(params) != set(state) or any(params[n].shape != state[n].shape for n in params):
        raise ValueError("State LoRA không khớp model qwen_ft")
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(state[n])


def checkpoint_lora_layers(model):
    """Chỉ checkpoint các layer có LoRA. Hàm có sẵn của transformers bật cho mọi layer và tính lại cả các layer
    đóng băng phía dưới, vốn không cần backward."""
    def wrap(forward):
        return lambda *args, **kwargs: checkpoint(forward, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)
    for layer in model.model.layers[-QFT_LAYERS:]:
        layer.forward = wrap(layer.forward)


def qft_groups(fold, rng):
    groups = []
    for k in train_keys:
        if FOLD[k[1]] == fold:
            continue
        labels = judgments[k]
        pos = [i for i, l in sorted(labels.items()) if l in LABELS[:2]]
        nei = [i for i, l in sorted(labels.items()) if l == LABELS[2]]
        unjudged = [i for i in CASCADE[k][QFT_NEG_RANKS[0]:QFT_NEG_RANKS[1]] if i not in labels]
        for p in rng.sample(pos, min(len(pos), QFT_MAX_POS)):
            n_nei = min(len(nei), 1) if QFT_GROUP > 2 else 0
            negs = rng.sample(nei, n_nei) + rng.sample(unjudged, min(len(unjudged), QFT_GROUP - 1 - n_nei))
            if negs:
                groups.append((k, [p] + negs))
    return [g for _ in range(QFT_EPOCHS) for g in rng.sample(groups, len(groups))]


QFT_FOLD_SECONDS = []  # thời gian các fold đã xong trong phiên này, để không mở fold không kịp hoàn tất


def train_qwen(fold, device):
    deadline = RUN_START + TIME_BUDGET_HOURS * 3600
    if QFT_FOLD_SECONDS and time.time() + max(QFT_FOLD_SECONDS) > deadline:
        raise BudgetExceeded(f"Không đủ thời gian cho qwenft fold {fold} (mỗi fold ≈ {max(QFT_FOLD_SECONDS) / 60:.0f} phút).")
    started = time.time()
    tokenizer, model = load_model("qwen_ft", device)  # fp16 trên GPU; chỉ LoRA là fp32
    params = add_lora(model, SEED * 100 + fold)
    checkpoint_lora_layers(model)  # Qwen không có dropout nên để nguyên chế độ eval
    groups = qft_groups(fold, random.Random(SEED * 100 + fold))
    steps = list(batches(groups, QFT_ACCUM))
    warmup = max(1, round(len(steps) * QFT_WARMUP))
    optimizer = torch.optim.AdamW(params.values(), lr=QFT_LR, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (len(steps) - s) / max(1, len(steps) - warmup)))
    # Gradient qua các layer fp16 có thể tràn/hụt số: nhân loss rồi chia lại; bước có gradient không hữu hạn bị bỏ qua.
    scaler = torch.amp.GradScaler("cuda", init_scale=1024., enabled=device.startswith("cuda"))
    target = torch.zeros(1, dtype=torch.long, device=device)
    losses, skipped = [], 0
    print(f"qwenft fold {fold} ({device}): {len(groups):,} nhóm, {len(steps):,} bước, "
          f"{sum(p.numel() for p in params.values()):,} tham số LoRA", flush=True)
    for step, chunk in enumerate(steps):
        if time.time() > deadline:
            raise BudgetExceeded(f"Hết ngân sách khi fine-tune qwenft fold {fold} (bước {step}/{len(steps)}); fold này phải học lại.")
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for key, group in chunk:
            logits = qwen_logits([(key, i) for i in group], claims, tokenizer, model, device)
            loss = torch.nn.functional.cross_entropy(logits[None, :], target) / len(chunk)  # positive ở vị trí 0
            scaler.scale(loss).backward()
            total += float(loss.detach())
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        ok = bool(torch.isfinite(norm))
        if not ok and not device.startswith("cuda"):
            raise ValueError("Gradient qwenft không hữu hạn")
        scaler.step(optimizer)
        scaler.update()
        skipped += not ok
        if ok:
            schedule.step()
        losses.append(total)
        if step + 1 in (10, 50) or (step + 1) % 100 == 0 or step + 1 == len(steps):
            spent = time.time() - started
            print(f"  qwenft fold {fold} bước {step + 1}/{len(steps)} · loss TB {np.mean(losses[-50:]):.4f} · bỏ {skipped} bước · "
                  f"{spent / 60:.1f} phút, còn ≈ {spent / (step + 1) * (len(steps) - step - 1) / 60:.0f} phút", flush=True)
    state = {n: p.detach().to("cpu").clone() for n, p in params.items()}
    if skipped > len(steps) * 0.1 or not all(torch.isfinite(p).all() for p in state.values()):
        raise ValueError(f"qwenft fold {fold}: huấn luyện không ổn định (bỏ {skipped}/{len(steps)} bước).")
    QFT_FOLD_SECONDS.append(time.time() - started)
    VALIDATION.setdefault("qwenft_train", {})[str(fold)] = {
        "groups": len(groups), "steps": len(steps), "skipped": skipped, "seconds": round(QFT_FOLD_SECONDS[-1]),
        "loss_first50": float(np.mean(losses[:50])), "loss_last50": float(np.mean(losses[-50:]))}
    return state


def qft_report(keys):
    """T1 OOF khi chỉ xếp lại đúng QFT_POOL ứng viên của mỗi claim bằng một scorer (không qua ranker)."""
    per = {"cascade": t1_report(keys, {k: QFT_PAIRS[k] for k in keys})[1]}
    for column in ("qwen4_orig", "qwenft_orig"):
        per[column] = t1_report(keys, {k: order_by(k, column, QFT_PAIRS[k]) for k in keys})[1]
    rng = np.random.default_rng(SEED)
    return {"t1_mean": {c: {lang: float(np.mean([m["mean"] for k, m in p.items() if k[0] == lang])) for lang in LANGUAGES}
                        for c, p in per.items()},
            "vs_qwen4": compare_t1(per["qwenft_orig"], per["qwen4_orig"], rng)}


if "qwenft" in NEEDED_SCORERS:
    # Cùng một quy tắc cho train và test: top QFT_POOL của cascade học được (OOF trên train), hoặc cascade zero-shot.
    QFT_PAIRS = {k: list((STAGE1_RANK if STAGE1 else CASCADE)[k][:QFT_POOL]) for k in CLAIM_ORDER}
    ELIGIBLE["qwenft"] = QFT_PAIRS
    negatives_sig = fingerprint([[k[0], k[1], [doc_ids[i] for i in CASCADE[k][:QFT_NEG_RANKS[1]]]] for k in train_keys])
    FT_SPECS["qwenft"] = dict(role="qwen_ft", train=train_qwen, apply=apply_lora, config=[
        model_ids["qwen_ft"], QWEN_LENGTH, QWEN_INSTRUCTION, text_sig("original"), negatives_sig, QFT_GROUP, QFT_MAX_POS,
        QFT_NEG_RANKS, QFT_LAYERS, QFT_RANK, QFT_ALPHA, QFT_TARGETS, QFT_EPOCHS, QFT_LR, QFT_ACCUM, QFT_WARMUP, "lora-listwise-v1"])
    SCORES["qwenft_orig"] = {}

    def add_qwenft(pairs_of):
        old = [{k: rank[k][:QFT_POOL] for k in pairs_of} for rank in OLD_STAGE1]  # v4.2 chia lô theo đúng các nhóm claim này
        SCORES["qwenft_orig"].update(oof_layers("qwenft", [{}, pairs_of], qwen_scorer(claims), ["score"], QWEN_BATCH, suffix="_orig", old=old)["score"])

    gate_keys = [k for k in train_keys if FOLD[k[1]] in QFT_GATE_FOLDS]
    add_qwenft({k: QFT_PAIRS[k] for k in gate_keys})
    gate = qft_report(gate_keys)
    gate["passed"] = QFT_GATE_MIN is None or gate["vs_qwen4"]["avg"]["delta"] > QFT_GATE_MIN
    VALIDATION["qwenft_gate"] = gate | {"folds": list(QFT_GATE_FOLDS), "min_delta": QFT_GATE_MIN}
    print(f"Cổng qwenft (fold {QFT_GATE_FOLDS}), T1 khi xếp lại top {QFT_POOL}:", json.dumps(gate["t1_mean"]))
    print("  qwenft so với Qwen zero-shot:", show_t1(gate["vs_qwen4"]), "→", "ĐẠT" if gate["passed"] else "KHÔNG ĐẠT", flush=True)
    if gate["passed"]:
        add_qwenft({k: QFT_PAIRS[k] for k in train_keys if FOLD[k[1]] not in QFT_GATE_FOLDS})
        add_qwenft({k: QFT_PAIRS[k] for k in test_keys})
        VALIDATION["qwenft_rerank"] = qft_report(train_keys)
        print(f"qwenft đủ {N_FOLDS} fold, T1 khi xếp lại top {QFT_POOL}:", json.dumps(VALIDATION["qwenft_rerank"]["t1_mean"]))
        print("  so với Qwen zero-shot:", show_t1(VALIDATION["qwenft_rerank"]["vs_qwen4"]), flush=True)
    else:
        del SCORES["qwenft_orig"], ELIGIBLE["qwenft"]
        uses = {n for n in RUN_EXPERIMENTS if any(x.split("_")[0] == "qwenft" for x in EXPERIMENTS[n].get("features", []))}
        uses |= {n for n in RUN_EXPERIMENTS if uses & set(EXPERIMENTS[n].get("members", []))}
        RUN_EXPERIMENTS = [n for n in RUN_EXPERIMENTS if n not in uses]
        print("Bỏ các thí nghiệm:", sorted(uses), "· còn lại:", RUN_EXPERIMENTS, flush=True)


# ---------- v5.8: MiniLM tinh chỉnh trên bản dịch thứ hai ("mlft"), chấm toàn bộ pool ----------
def train_mlft(fold, device):
    (torch.cuda if device.startswith("cuda") else torch).manual_seed(SEED * 100 + fold)  # dropout; chỉ đặt seed của GPU đang dùng
    tokenizer, model = load_model("rank_en", device, training=True)
    params = dict(model.named_parameters())  # học mọi layer: model chỉ 33 triệu tham số
    for p in params.values():
        p.requires_grad_(True)
    texts, target = VIEW_TEXT["mt2both"], torch.zeros(1, dtype=torch.long, device=device)

    def loss_fn(item, step):
        key, group = item
        logits = ce_logits([(key, i) for i in group], texts, tokenizer, model, device, RANK_LENGTH)
        return torch.nn.functional.cross_entropy(logits[None, :], target)

    return fit_loop(model, params, bge_steps(fold, random.Random(SEED * 100 + fold)), loss_fn, device, f"mlft fold {fold}")


if "mlft" in NEEDED_SCORERS:
    if set(VIEW_TEXT["mt2both"]) != set(CLAIM_ORDER):
        raise ValueError("mlft cần bản dịch thứ hai của mọi claim.")
    # Chữ ký có văn bản bản dịch và danh sách negative, nên đổi một trong hai thì học lại và chấm lại.
    mlft_negatives = fingerprint([[k[0], k[1], [doc_ids[i] for i in CASCADE[k][:FT_NEG_RANKS[1]]]] for k in train_keys])
    FT_SPECS["mlft"] = dict(role="rank_en", train=train_mlft, config=[
        model_ids["rank_en"], RANK_LENGTH, text_sig("mt2both"), mlft_negatives, FT_POSITIVE, FT_NEI, FT_NEG_RANKS, FT_GROUP, FT_MAX_POS,
        FT_EPOCHS, FT_LR, "all-layers-listwise-v1"])
    SCORES["mlft_en"] = oof_layers("mlft", POOL_LAYERS, ce_scorer("mt2both"), ["score"], MINI_BATCH, suffix="_en")["score"]
    if set(SCORES["mlft_en"]) != {(k, i) for k in CLAIM_ORDER for i in POOL[k]}:
        raise ValueError("mlft_en: điểm không phủ đúng pool")
    # Chẩn đoán, không dùng để chọn: T1 OOF khi xếp cả pool chỉ bằng một scorer.
    VALIDATION["mlft_t1_alone"] = {c: {l: round(m["mean"], 4) for l, m in t1_report(train_keys, {k: order_by(k, c, POOL[k]) for k in train_keys})[0].items() if m}
                                   for c in ("minilm_en", "mlft_en")}
    print("T1 OOF khi scorer đứng riêng trên cả pool (minilm_en: gốc, bản NLLB):", json.dumps(VALIDATION["mlft_t1_alone"]), flush=True)
print("Score store:", json.dumps(SCORER_INFO))
