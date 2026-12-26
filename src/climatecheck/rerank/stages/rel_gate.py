# ---------- Cổng chấm mù của llm_rel, chạy trước mọi bước nặng ----------
# Cùng 400 cặp, prompt, cách cắt abstract và quy tắc như lượt Opus 5.6 (2026-12-24) và Qwen3.5-9B (2026-12-25), xem scripts/llm_gate.
REL_SYSTEM = "You are a careful assistant for climate-science literature search. Follow the instruction exactly."
REL_PROMPT = """Rate how much evidence the abstract gives about the claim, on a scale from 0 to 9.
0: off topic.
1-3: same topic, but no evidence for or against the claim.
4-6: indirect or partial evidence.
7-9: direct evidence that supports or refutes the claim.
Evidence that refutes the claim counts as much as evidence that supports it.

Claim: {claim}

Abstract: {abstract}

Answer with a single digit from 0 to 9."""
REL_HEAD, REL_TAIL = 600, 800  # abstract dài hơn thì giữ 600 ký tự đầu và 800 ký tự cuối
REL_COLUMNS = ["llmrel_exp", "llmrel_mass"]  # kỳ vọng của chữ số; tổng xác suất mô hình đặt vào 10 chữ số
REL_SIG = [model_ids["llm_t2s"], T2S_QUANT, REL_SYSTEM, REL_PROMPT, REL_HEAD, REL_TAIL,
           fingerprint(sorted([*k, claims[k], VIEW_TEXT["mt2"][k] if k[0] == "ar" else ""] for k in claims)), "digit-expectation-v1"]


def rel_prompt(key, idx):
    """Claim AR kèm bản dịch thứ hai của chính nó; claim DE chỉ có câu gốc."""
    claim = " ".join(claims[key].split()) + (f"\nEnglish translation: {VIEW_TEXT['mt2'][key]}" if key[0] == "ar" else "")
    text = " ".join(documents[idx].split())
    if len(text) > REL_HEAD + REL_TAIL:
        text = text[:REL_HEAD] + " […] " + text[-REL_TAIL:]
    return REL_PROMPT.format(claim=claim, abstract=text)


def rel_batch(pairs, tokenizer, model, device):
    digits = [tokenizer.convert_tokens_to_ids(str(d)) for d in range(10)]
    if any(t is None or t == tokenizer.unk_token_id for t in digits) or len(set(digits)) != 10:
        raise ValueError(f"Mười chữ số phải là mười token khác nhau: {digits}")
    texts = [tokenizer.apply_chat_template([{"role": "system", "content": REL_SYSTEM}, {"role": "user", "content": rel_prompt(k, i)}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False) for k, i in pairs]
    tokens = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
    hidden = model.model(**tokens, use_cache=False).last_hidden_state[:, -1, :]
    logits = model.get_output_embeddings()(hidden).float()
    if not torch.isfinite(logits).all():
        raise ValueError("Logit của LLM chấm bằng chứng không hữu hạn")
    p = logits.softmax(-1)[:, digits]
    mass = p.sum(1)
    expected = (logits[:, digits].softmax(-1) * torch.arange(10, device=logits.device)).sum(1)
    return torch.stack([expected, mass], 1).cpu().numpy()


def gate_result(rows, scores):
    """rows: [ngôn ngữ, claim_id, abstract_id, 1 nếu là cặp S/R]. Xác suất cặp S/R thắng abstract chưa nhãn cùng claim, hòa tính 0.5."""
    pairs = defaultdict(dict)
    for (lang, qid, _, gold), s in zip(rows, scores, strict=True):
        pairs[lang, qid][gold] = float(s)
    keys = sorted(pairs)
    if any(set(pairs[k]) != {0, 1} for k in keys) or len(rows) != 2 * len(keys):
        raise ValueError("Mỗi claim của cổng phải có đúng một cặp S/R và một abstract chưa nhãn.")
    win = np.asarray([(pairs[k][1] > pairs[k][0]) + .5 * (pairs[k][1] == pairs[k][0]) for k in keys])
    arabic = np.asarray([k[0] == "ar" for k in keys])
    W = np.random.default_rng(27).multinomial(len(win), np.full(len(win), 1 / len(win)), 10000) / len(win)
    low, high = np.percentile(W @ win, [5, 95]).tolist()
    return {"win": float(win.mean()), "ci90": [low, high], "ar": float(win[arabic].mean()), "de": float(win[~arabic].mean()),
            "passed": bool(win.mean() >= REL_GATE_MIN and low > REL_GATE_LOW)}


def rel_gate():
    path = CACHE_DIR / "rel_gate" / f"{fingerprint([REL_SIG, REL_GATE])[:40]}.json"  # một mô hình chỉ chấm cổng một lần, phiên sau đọc lại
    if path.is_file():
        scores = json.loads(path.read_text(encoding="utf-8"))
    else:
        items = [((lang, qid), id_to_row[aid]) for lang, qid, aid, _ in REL_GATE]
        started = time.perf_counter()
        found = parallel_inference("llm_t2s", list(batches(items, T2S_BATCH)), rel_batch)
        scores = np.concatenate(found).tolist()
        seconds = time.perf_counter() - started
        print(f"Cổng: {len(items)} cặp trong {seconds:.0f} giây, kể cả tải model", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(scores), encoding="utf-8")
    result = gate_result(REL_GATE, [s[0] for s in scores]) | {"low_mass_pairs": sum(s[1] < .9 for s in scores), "required": REL_REQUIRE_GATE}
    (OUTPUT_DIR / f"rel_gate-{RUN_ID}.json").write_text(json.dumps({"model": REL_SIG[:2], "result": result, "pairs": REL_GATE, "scores": scores}), encoding="utf-8")
    return result


REL_GATE_RESULT = rel_gate()
print(f"QUY TẮC CỔNG LLM_REL: {'ĐẠT' if REL_GATE_RESULT['passed'] else 'KHÔNG ĐẠT'} ({REL_MODEL[0]}: xác suất thắng {REL_GATE_RESULT['win']:.4f}, CI 90% "
      f"[{REL_GATE_RESULT['ci90'][0]:.3f}, {REL_GATE_RESULT['ci90'][1]:.3f}], AR {REL_GATE_RESULT['ar']:.3f}, DE {REL_GATE_RESULT['de']:.3f}; "
      f"cần ≥ {REL_GATE_MIN:.2f} và cận dưới > {REL_GATE_LOW:.2f})", flush=True)
if not REL_GATE_RESULT["passed"]:
    if REL_REQUIRE_GATE:
        print("Dừng theo đăng ký: không chấm bản đủ. Điểm 400 cặp nằm trong submissions/rel_gate-*.json.", flush=True)
        raise SystemExit(0)
    print("CẢNH BÁO: cổng không đạt nhưng REL_REQUIRE_GATE=False, kết quả lượt này không hợp lệ theo đăng ký.", flush=True)
