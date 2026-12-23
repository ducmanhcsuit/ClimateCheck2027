"""LLM instruct dùng chung cho notebook 05 và 07: sinh văn bản và chấm câu hỏi yes/no. Kết quả lưu theo lô để chạy tiếp."""
import json

import torch

from .models import check_loaded, half, run_jobs, signature, source
from .settings import batches, find_inputs, fingerprint, write_json

SYSTEM = "You are a careful assistant for climate-science literature search. Follow the instruction exactly."


def load_llm(cfg, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path, options = source(cfg, "llm")
    tokenizer = AutoTokenizer.from_pretrained(path, **options)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=half(device), **options)
    return tokenizer, check_loaded(model, "llm").to(device).eval()


def encode_chat(tokenizer, prompts, device):
    texts = [tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts]
    return tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)


def cached_map(cfg, kind, prompts, settings, process, batch):
    """Chạy process(lô prompt, tokenizer, model, device), lưu JSON theo nội dung lô. Trả về kết quả theo thứ tự prompts."""
    folder = cfg.WORK_DIR / "llm_cache"
    plan = []
    for part in batches(sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i)), batch):
        digest = fingerprint([kind, signature(cfg, "llm"), SYSTEM, settings, [prompts[i] for i in part]])[:40]
        plan.append((f"{kind}-{digest}.json", part))

    def ready():
        return {p.name: p for p in find_inputs(cfg, f"{kind}-*.json")}

    def job(item, loaded, device):
        name, part = item
        write_json(folder / name, process([prompts[i] for i in part], *loaded, device))

    done = ready()
    run_jobs(cfg, lambda d: load_llm(cfg, d), [item for item in plan if item[0] not in done], job, f"LLM {kind}")
    done, out = ready(), [None] * len(prompts)
    for name, part in plan:
        for i, value in zip(part, json.loads(done[name].read_text(encoding="utf-8")), strict=True):
            out[i] = value
    return out


def generate(cfg, kind, prompts, max_new_tokens, batch):
    """Sinh văn bản, greedy."""
    def process(texts, tokenizer, model, device):
        tokens = encode_chat(tokenizer, texts, device)
        output = model.generate(**tokens, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        return [t.strip() for t in tokenizer.batch_decode(output[:, tokens["input_ids"].shape[1]:], skip_special_tokens=True)]
    return cached_map(cfg, kind, prompts, ["greedy", max_new_tokens], process, batch)


def yes_probability(cfg, kind, prompts, batch, answers=("Yes", "No")):
    """P(Yes) từ logit của token trả lời đầu tiên, không sinh văn bản."""
    def process(texts, tokenizer, model, device):
        ids = [tokenizer.convert_tokens_to_ids(a) for a in answers]
        if None in ids or len(set(ids)) != 2 or tokenizer.unk_token_id in ids:
            raise ValueError(f"Đáp án {answers} không phải hai token riêng: {ids}")
        hidden = model.model(**encode_chat(tokenizer, texts, device), use_cache=False).last_hidden_state[:, -1, :]
        logits = torch.nn.functional.linear(hidden, model.get_output_embeddings().weight[ids]).float()
        if not torch.isfinite(logits).all():
            raise ValueError("Logit LLM không hữu hạn")
        return logits.softmax(-1)[:, 0].tolist()
    return cached_map(cfg, kind, prompts, list(answers), process, batch)
