"""q4ft: tinh chỉnh Qwen3-4B bằng LoRA (nền NF4) để gán nhãn Task 2, OOF 5 fold. Đăng ký trước: PROGRESS.md, 2026-12-26.
    py -3.14 scripts/llm_gate/t2_ft.py smoke        64 cặp học, 16 cặp chấm, không ghi điểm
    py -3.14 scripts/llm_gate/t2_ft.py fold <0-4>   học ngoài fold, chấm fold đó
    py -3.14 scripts/llm_gate/t2_ft.py merge        gộp thành outputs/llm_gate/t2/q4ft.jsonl
Sau đó: t2_local.py score."""
import json
import math
import random
import sys
import time

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import t2_local as T

MODEL, SEED = "Qwen/Qwen3-4B-Instruct-2507", 27
LAYERS, RANK, ALPHA, LR, ACCUM, WARMUP = 12, 16, 32, 1e-4, 8, .05     # như qwenft
OUT = T.OUT / "q4ft"


class LoRA(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = torch.nn.Parameter(torch.randn(RANK, base.in_features, device="cuda", dtype=torch.float32) / math.sqrt(RANK))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, RANK, device="cuda", dtype=torch.float32))

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            extra = F.linear(F.linear(x.float(), self.A), self.B) * (ALPHA / RANK)
        return self.base(x) + extra.to(x.dtype)


def load():
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left", local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
    model.requires_grad_(False)
    torch.manual_seed(SEED)
    params = []
    for layer in model.model.layers[-LAYERS:]:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lora = LoRA(getattr(layer.self_attn, name))
            setattr(layer.self_attn, name, lora)
            params += [lora.A, lora.B]
    return tok, model, params


def encoder(tok):
    orig, en = T.texts("q9c")                                     # bản dịch Claude, cùng văn bản với q4c và q9c
    P, y = T.pairs()
    docs = dict(pl.scan_parquet(T.SHARED / "corpus.parquet").select("abstract_id", "document")
                .filter(pl.col("abstract_id").is_in(sorted({p[2] for p in P}))).collect().rows())

    def encode(p):
        user = T.PROMPT.format(lang=T.LANG[p[0]], claim=orig[p[:2]], english=en[p[:2]], abstract=T.SLOT)
        text = tok.apply_chat_template([{"role": "system", "content": T.SYSTEM}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        head, tail = (tok.encode(x, add_special_tokens=False) for x in text.split(T.SLOT))
        room = T.LENGTH - len(head) - len(tail)
        assert room >= 64
        return head + tok.encode(docs[p[2]], add_special_tokens=False)[:room] + tail
    return P, y, encode


def folds(P):
    folder = next((T.ROOT / "outputs").glob("submissions-cc27-v5.6.0-E4-*"))
    g = pl.read_parquet(next(folder.glob("oof_gold-*.parquet"))).filter(pl.col("experiment") == "mt2")
    of = dict(g.select("claim_id", "fold").rows())
    return np.asarray([of[p[1]] for p in P])


def logits(model, tok, batch, answers):
    t = tok.pad({"input_ids": batch, "attention_mask": [[1] * len(x) for x in batch]}, padding=True, return_tensors="pt").to("cuda")
    h = model.model(**t, use_cache=False).last_hidden_state[:, -1]
    return F.linear(h, model.lm_head.weight[answers]).float()


def predict(model, tok, X, answers, size=4):
    out, order = np.zeros((len(X), 3)), sorted(range(len(X)), key=lambda i: -len(X[i]))
    with torch.inference_mode():
        for s in range(0, len(order), size):
            b = order[s:s + size]
            out[b] = logits(model, tok, [X[i] for i in b], answers).softmax(-1).cpu().numpy()
    return out


def fold(f, smoke=False):
    f, t0 = int(f), time.time()
    tok, model, params = load()
    answers = torch.tensor([tok.convert_tokens_to_ids(a) for a in "ABC"], device="cuda")
    P, y, encode = encoder(tok)
    of = folds(P)
    fit, held = np.flatnonzero(of != f).tolist(), np.flatnonzero(of == f).tolist()
    assert not {P[i][1] for i in fit} & {P[i][1] for i in held}
    random.Random(SEED * 100 + f).shuffle(fit)
    if smoke:
        fit, held = fit[:64], held[:16]
        model.eval()
        before = predict(model, tok, [encode(P[i]) for i in held], answers)
        q = {tuple(r["pair"]): r["p"] for r in map(json.loads, (T.OUT / "q4c.jsonl").read_text(encoding="utf-8").splitlines())}
        print("NF4 chưa học so với q4c (Q8): cùng đáp án", np.mean([before[j].argmax() == np.argmax(q[P[i]]) for j, i in enumerate(held)]))
    steps = math.ceil(len(fit) / ACCUM)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    warm = max(1, int(WARMUP * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    model.train()
    losses = []
    for n, i in enumerate(fit, 1):
        loss = F.cross_entropy(logits(model, tok, [encode(P[i])], answers), torch.tensor([y[i]], device="cuda"))
        (loss / ACCUM).backward()
        losses.append(loss.item())
        if n % ACCUM == 0 or n == len(fit):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
        if n % 800 == 0:
            print(f"fold {f}: {n}/{len(fit)}, loss {np.mean(losses[-800:]):.3f}, {time.time() - t0:.0f} s", flush=True)
    assert np.isfinite(losses).all()
    t1 = time.time()
    model.eval()
    p = predict(model, tok, [encode(P[i]) for i in held], answers)
    assert np.isfinite(p).all()
    print(f"fold {f}: {len(fit)} cặp học {t1 - t0:.0f} s, chấm {len(held)} cặp {time.time() - t1:.0f} s, VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
          f"macro-F1 trên fold {T.macro(np.asarray(y)[held], p.argmax(1)):.4f}", flush=True)
    if not smoke:
        text = "".join(json.dumps({"pair": P[i], "p": p[j].tolist()}) + "\n" for j, i in enumerate(held))
        (OUT / f"fold{f}.tmp").write_text(text, encoding="utf-8")
        (OUT / f"fold{f}.tmp").replace(OUT / f"fold{f}.jsonl")


def merge():
    text = "".join((OUT / f"fold{f}.jsonl").read_text(encoding="utf-8") for f in range(5))
    got = [tuple(json.loads(x)["pair"]) for x in text.splitlines()]
    assert len(got) == len(set(got)) and set(got) == set(T.pairs()[0])
    (T.OUT / "q4ft.jsonl").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"smoke": lambda: fold(0, True), "fold": fold, "merge": merge}[sys.argv[1]](*sys.argv[2:])
