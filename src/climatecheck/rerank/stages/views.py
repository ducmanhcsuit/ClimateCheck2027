def model_class(role):
    if role.startswith("mt_"):
        return AutoModelForSeq2SeqLM
    if role in ("llm", "qwen", "qwen_ft", "llm_t2", "llm_t2s"):
        return AutoModelForCausalLM
    return AutoModel if role == "dense" else AutoModelForSequenceClassification


# from_pretrained tạm thay các hàm toàn cục (khởi tạo, gắn lm_head với embedding), nên hai luồng nạp cùng lúc làm lm_head
# kẹt ở thiết bị "meta". Khóa này bắt các luồng nạp lần lượt; huấn luyện và chấm vẫn chạy song song.
MODEL_LOAD_LOCK = threading.Lock()


def load_model(role, device, training=False):
    name, revision = MODELS[role]
    local = LOCAL_MODELS.get(role)
    options = {"local_files_only": True} if local else {"revision": revision}
    tokenizer = AutoTokenizer.from_pretrained(local or name, **options)
    dtype = torch.float32 if training or device == "cpu" or role == "nli" else torch.float16
    quantized = role == "llm_t2s" and bool(T2S_QUANT)
    if quantized:  # lượng tử hóa ngay khi nạp và đặt thẳng lên GPU: bản fp16 đầy đủ không vừa một T4
        from transformers import BitsAndBytesConfig
        options |= {"device_map": {"": device}, "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=T2S_QUANT, bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)}
    with MODEL_LOAD_LOCK:
        model = model_class(role).from_pretrained(local or name, dtype=dtype, **options)
    stuck = [n for n, p in model.named_parameters() if p.is_meta]
    if stuck:
        raise RuntimeError(f"{role}: trọng số chưa được nạp (còn ở thiết bị meta): {stuck[:3]}")
    if role in ("llm", "qwen", "qwen_ft", "llm_t2", "llm_t2s"):
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, (model if quantized else model.to(device)).eval()


def parallel_inference(role, jobs, process, tuned=None):
    """Chia jobs vòng tròn cho các GPU, mỗi GPU một bản model. tuned: state dict (một phần) nạp đè, hoặc hàm tuned(model)."""
    if not jobs:
        return []
    active = DEVICES[:len(jobs)]
    replicas = [load_model(role, device) for device in active]
    outputs = [None] * len(jobs)
    progress = tqdm(total=len(jobs), desc=role)

    @torch.inference_mode()
    def worker(slot):
        if active[slot].startswith("cuda"):
            torch.cuda.set_device(active[slot])
        tokenizer, model = replicas[slot]
        if callable(tuned):
            tuned(model)
        elif tuned:
            missing = set(tuned) - set(dict(model.named_parameters()))
            if missing:
                raise ValueError(f"State fine-tune không khớp model {role}: {sorted(missing)[:3]}")
            model.load_state_dict(tuned, strict=False)
        for i in range(slot, len(jobs), len(active)):
            outputs[i] = process(jobs[i], tokenizer, model, active[slot])
            progress.update()

    try:
        with ThreadPoolExecutor(max_workers=len(active)) as pool:
            list(pool.map(worker, range(len(active))))
    finally:
        progress.close()
        replicas.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return outputs


def model_signature(role):
    if role not in LOCAL_MODELS:
        return MODELS[role]
    root = Path(LOCAL_MODELS[role])
    names = ("*.safetensors", "*.bin", "*.json", "*.model", "*.txt")
    files_used = sorted({p for pattern in names for p in root.glob(pattern) if p.is_file()})
    if not files_used:
        raise FileNotFoundError(f"Thiếu checkpoint {role} trong {root}")
    return {"path": str(root), "sha256": fingerprint([(p.name, file_hash(p)) for p in files_used])}


model_ids = {role: model_signature(role) for role in MODELS}


def translate(keys, tokenizer, model, device):
    tokenizer.src_lang = MT_LANG[keys[0][0]]
    tokens = tokenizer([claims[k] for k in keys], padding=True, return_tensors="pt").to(device)
    output = model.generate(**tokens, forced_bos_token_id=tokenizer.convert_tokens_to_ids("eng_Latn"),
                            max_new_tokens=192, num_beams=3, do_sample=False)
    texts = [clean(t) for t in tokenizer.batch_decode(output, skip_special_tokens=True)]
    if not all(texts):
        raise ValueError(f"Bản dịch rỗng trong lô {keys}.")
    return dict(zip(keys, texts, strict=True))


LLM_SYSTEM = "You are a careful assistant for climate-science information retrieval. Follow the instruction exactly."
LLM_PROMPTS = {
    "llm_tr": ("Translate the following {lang} claim into English. Preserve negation, numbers, units, comparisons "
               "and named entities exactly. Do not add or remove information. Output only the translation.\n\n"
               "Claim: {claim}"),
    "llm_kw": ("Rewrite the following {lang} claim as one line of English scientific search keywords: the key "
               "scientific entities, variables, quantities with units, and the direction of effect stated in the "
               "claim. Use only information present in the claim; do not add facts. Output only the keywords.\n\n"
               "Claim: {claim}"),
}


def llm_generate(job, tokenizer, model, device):
    view, keys = job
    prompts = [tokenizer.apply_chat_template(
        [{"role": "system", "content": LLM_SYSTEM},
         {"role": "user", "content": LLM_PROMPTS[view].format(lang=LANG_NAME[k[0]], claim=claims[k])}],
        tokenize=False, add_generation_prompt=True) for k in keys]
    tokens = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(device)
    output = model.generate(**tokens, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    texts = tokenizer.batch_decode(output[:, tokens["input_ids"].shape[1]:], skip_special_tokens=True)
    first_line = [clean(next((line for line in t.splitlines() if line.strip()), "")) for t in texts]
    return {(view, k): t for k, t in zip(keys, first_line, strict=True)}


VIEW_TEXT = {"original": dict(claims)}
view_fallbacks = {}
for view in sorted(VIEWS, key=lambda v: VIEW_ROLE[v] == "llm"):  # NLLB trước để làm dự phòng cho LLM
    role = VIEW_ROLE[view]
    if role.startswith("mt_"):
        # Tên cache của nllb600 trùng v2.2 ablation, nên dùng lại được cache dịch cũ.
        path = CACHE_DIR / ("translations-" + fingerprint([model_ids[role], MT_LANG, list(claims.items()), "beam3-v1"]) + ".json")
        if not path.exists() and view == "nllb13":  # đúng bản dịch mà các nhánh truy hồi đã dùng
            shutil.copy2(SHARED_MANIFEST.parent / SHARED["translation_file"], path)
        if path.exists():
            texts = {(lang, qid): text for lang, qid, text in json.loads(path.read_text(encoding="utf-8"))}
        else:
            check_budget(f"dịch {view}")
            jobs = [b for lang in LANGUAGES for b in batches([k for k in claims if k[0] == lang], 8)]
            texts = dict(chain.from_iterable(part.items() for part in parallel_inference(role, jobs, translate)))
    else:
        path = CACHE_DIR / (f"{view}-" + fingerprint([model_ids[role], LLM_SYSTEM, LLM_PROMPTS[view], list(claims.items()), "greedy128-v1"]) + ".json")
        if path.exists():
            texts = {(lang, qid): text for lang, qid, text in json.loads(path.read_text())}
        else:
            check_budget(f"tạo view {view}")
            jobs = [(view, b) for b in batches(list(claims), LLM_BATCH)]
            generated = dict(chain.from_iterable(part.items() for part in parallel_inference(role, jobs, llm_generate)))
            texts = {k: generated[view, k] for k in claims}
    if set(texts) != set(claims):
        raise ValueError(f"Cache view {view} không khớp claims; xóa {path}")
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps([[*k, v] for k, v in texts.items()], ensure_ascii=False))
        tmp.replace(path)
    # LLM trả rỗng: dùng view NLLB đầu tiên (hoặc claim gốc) và ghi số lần dự phòng vào manifest.
    backup = next((VIEW_TEXT[v] for v in VIEWS if v in VIEW_TEXT and VIEW_ROLE[v].startswith("mt_")), claims)
    empty = [k for k, t in texts.items() if not t]
    view_fallbacks[view] = len(empty)
    VIEW_TEXT[view] = {k: (texts[k] or backup[k]) for k in claims}
english = VIEW_TEXT[VIEWS[0]]
if fingerprint(sorted([*k, claims[k], english[k]] for k in claims)) != SHARED["texts_key"]:
    raise ValueError("Claim hoặc bản dịch khác với output của notebook 00, nên pool và điểm cache không khớp nhau. "
                     "Gắn đúng bản notebook 00 đã dùng cho các nhánh truy hồi.")
def second_translation(data, lang):
    """Bản dịch thứ hai của mọi claim một ngôn ngữ, sau khi kiểm tra tệp nguyên vẹn và được dịch từ đúng câu gốc."""
    name, texts = lang.upper(), {(lang, qid): text for qid, text in data["texts"]}
    own = [k for k in claims if k[0] == lang]
    if (fingerprint(sorted([q, t] for q, t in data["texts"])) != data["texts_key"] or len(data["texts"]) != len(texts) or set(texts) != set(own)
            or not all(t and clean(t) == t for t in texts.values())):
        raise ValueError(f"Tệp bản dịch {name} thứ hai bị đổi, thiếu hoặc thừa claim.")
    if fingerprint(sorted([k[1], claims[k]] for k in own)) != data["source_key"]:
        raise ValueError(f"Bản dịch {name} thứ hai được làm từ câu gốc khác với claim của notebook 00.")
    return texts


if MT2_NEEDED:  # "mt2": chỉ claim AR đổi, claim DE giữ bản dịch chính; "mt2de" ngược lại
    VIEW_TEXT["mt2"] = english | second_translation(MT2, "ar")
if MT2_DE_NEEDED:
    VIEW_TEXT["mt2de"] = english | second_translation(MT2_DE, "de")
if "mlft" in NEEDED_SCORERS:  # cả hai ngôn ngữ dùng bản dịch thứ hai
    VIEW_TEXT["mt2both"] = second_translation(MT2, "ar") | second_translation(MT2_DE, "de")
if T2_Q9:  # dừng ngay ở đầu phiên nếu tệp không khớp claim hoặc thiếu cặp train; cặp test chỉ biết sau khi xếp hạng (stage task2)
    for lang in LANGUAGES:
        if fingerprint(sorted([k[1], claims[k]] for k in claims if k[0] == lang)) != T2_Q9["source_key"][lang]:
            raise ValueError(f"Điểm Task 2 chấm sẵn ({lang.upper()}) được tính từ câu gốc khác với claim của notebook 00.")
    T2_Q9_SCORES = {((lang, q), id_to_row[int(d)]): p for lang, by_claim in T2_Q9["scores"].items() for q, docs in by_claim.items()
                    for d, p in docs.items() if int(d) in id_to_row}
    absent = sum((k, i) not in T2_Q9_SCORES for k in train_keys for i in judgments[k])
    if absent or not all(len(p) == 3 and abs(sum(p) - 1) < 1e-3 and min(p) >= 0 for p in T2_Q9_SCORES.values()):
        raise ValueError(f"Điểm Task 2 chấm sẵn bị hỏng hoặc thiếu {absent} cặp train có annotation.")
print("View:", VIEWS, "· số claim:", len(claims), "· số lần dự phòng do LLM trả rỗng:", view_fallbacks)
