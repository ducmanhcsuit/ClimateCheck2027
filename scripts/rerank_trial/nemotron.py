"""Điểm zero-shot của nvidia/llama-nemotron-rerank-1b-v2 cho top 30 (theo Qwen3-Reranker-4B) của pool A, claim gốc AR/DE.
Dùng lớp Llama có sẵn (attention hai chiều, gộp trung bình, đầu tuyến tính), không chạy mã từ xa.
py -3.14 nemotron.py check | run"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast
from transformers.models.llama import LlamaConfig, LlamaModel

ROOT = Path(__file__).resolve().parents[2]
CACHE, RES = ROOT / "outputs/ceiling/retrans/cache", ROOT / "outputs/rerank_trial"
W = Path.home() / ".cache/cc27-nemotron"
TOP, POOL_K, MAXLEN = 30, 280, 512
sys.stdout.reconfigure(encoding="utf-8")


def load():
    c = json.load(open(W / "config.json"))
    c = {k: v for k, v in c.items() if k not in ("auto_map", "architectures", "model_type", "_name_or_path", "torch_dtype", "transformers_version")}
    cfg = LlamaConfig(**c); cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        m = LlamaModel(cfg)
    st = {}
    with safe_open(W / "model.safetensors", "pt", device="cuda") as f:
        for k in f.keys():
            st[k] = f.get_tensor(k).to(torch.bfloat16)
    head = st.pop("score.weight").float()
    m.load_state_dict({k.removeprefix("model."): v for k, v in st.items()}, strict=True, assign=True)
    m.rotary_emb = type(m.rotary_emb)(cfg).cuda()
    for l in m.layers:
        l.self_attn.is_causal = False
    return PreTrainedTokenizerFast(tokenizer_file=str(W / "tokenizer.json")), m.eval(), head


@torch.inference_mode()
def score(tok, m, head, q, d, budget=12288):
    ids = tok([f"question:{a} \n \n passage:{b}" for a, b in zip(q, d)], truncation=True, max_length=MAXLEN)["input_ids"]
    n = np.asarray([len(x) for x in ids]); od = np.argsort(-n, kind="stable"); out, s = np.zeros(len(ids), "float32"), 0
    while s < len(od):
        p = od[s:s + max(1, budget // n[od[s]])]; w = int(n[p[0]]); I = np.full((len(p), w), 128001); A = np.zeros((len(p), w), "int64")
        for j, i in enumerate(p):
            I[j, :n[i]], A[j, :n[i]] = ids[i], 1
        A = torch.from_numpy(A).cuda(); mask = A[:, None, None, :].bool().expand(-1, 1, w, -1)
        h = m.embed_tokens(torch.from_numpy(I).cuda()); pos = torch.arange(w, device="cuda")[None]; rot = m.rotary_emb(h, pos)
        for l in m.layers:
            h = l(h, attention_mask=mask, position_ids=pos, position_embeddings=rot)
            h = h[0] if isinstance(h, tuple) else h
        h = m.norm(h).float() * A[..., None]
        out[p] = (h.sum(1) / A.sum(1, keepdim=True) @ head.T)[:, 0].cpu().numpy(); s += len(p)
    assert np.isfinite(out).all()
    return out


def pairs():
    cols = json.load(open(CACHE / "cols.json")); X = np.load(CACHE / "X.npy", mmap_mode="r")
    q = np.asarray(X[:, cols.index("qwen4_orig")]).reshape(-1, POOL_K)
    top = np.argsort(-np.where(np.isnan(q), -np.inf, q), 1, kind="stable")[:, :TOP]
    return (np.arange(len(q))[:, None] * POOL_K + top)                     # (G, 30) chỉ số dòng


if __name__ == "__main__":
    tok, m, head = load()
    if sys.argv[1] == "check":
        q = ["how much protein should a female eat?"] * 3
        dd = ["As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams per day. But, as you can see from this chart, you'll need to increase that if you're expecting or training for a marathon. Check out the chart below to see how much protein you should be eating each day.",
              "Definition of summit for English Language Learners. : 1  the highest point of a mountain : the top of a mountain. : 2  the highest level. : 3  a meeting or series of meetings between the leaders of two or more governments.",
              "Calorie intake should not fall below 1,200 a day in women or 1,500 a day in men, except under the supervision of a health professional."]
        print("điểm", score(tok, m, head, q, dd), "thẻ model: 20.625 -23.125 -0.2617"); sys.exit()
    R = pairs(); keys = pl.read_parquet(CACHE / "keys.parquet"); docs = np.load(CACHE / "meta.npz")["abstract_id"]
    C = {}
    for l in ("ar", "de"):
        t = pl.read_parquet(ROOT / f"data/raw/claims/{l}/train.parquet")
        C |= {(l, c): x for c, x in zip(t["claim_id"], t["claim"])}
    need = np.unique(docs[R]).tolist()
    D = dict(pl.scan_parquet(ROOT / "outputs/v5_local/00/shared/corpus.parquet").select("abstract_id", "document").filter(pl.col("abstract_id").is_in(need)).collect().rows())
    part = RES / "nemo_part.npz"; S = np.full(R.shape, np.nan, "float32")
    if part.exists():
        S = np.load(part)["S"]
    order = np.random.default_rng(27).permutation(len(R)); todo = [g for g in order if np.isnan(S[g]).any()]; t0 = time.time()
    for i in range(0, len(todo), 40):                                       # thứ tự ngẫu nhiên, ghi dần để chạy tiếp được
        gs = np.asarray(todo[i:i + 40]); r = R[gs].ravel()
        S[gs] = score(tok, m, head, [C[keys["lang"][int(g)], keys["claim_id"][int(g)]] for g in np.repeat(gs, TOP)], [D[int(a)] for a in docs[r]]).reshape(-1, TOP)
        np.savez(part, S=S, R=R)
        if i // 40 % 4 == 0:
            print(f"{i + len(gs)}/{len(todo)} claim, {(i + len(gs)) * TOP / (time.time() - t0):.0f} cặp/s", flush=True)
    np.savez(RES / "nemo.npz", S=S, R=R); print("xong", round(time.time() - t0), "s")
