# LLM chấm bằng chứng dùng vai trò "llm_t2s": cùng cách nạp 4-bit, cùng bước thử bitsandbytes và đĩa trống ở stage imports.
if "llm_t2s" in NEEDED_SCORERS:
    raise ValueError("Notebook này không chạy cùng t2_strong: hai bên dùng chung vai trò llm_t2s.")
if not TOP_K <= REL_POOL <= NLI_POOL:
    raise ValueError("REL_POOL phải từ TOP_K đến NLI_POOL.")
if T2S_QUANT not in {"", "nf4"} or T2S_BATCH < 1:
    raise ValueError("Kiểm tra T2S_QUANT / T2S_BATCH.")
MODELS["llm_t2s"] = tuple(REL_MODEL)
REL_GATE = json.loads(Path(REL_GATE_FILE or DATA_DIR / "llm_gate_pairs.json").read_text(encoding="utf-8"))
print(f"llm_rel: {REL_MODEL[0]} · cổng {len(REL_GATE)} cặp · chấm top {REL_POOL}")
