"""Model embedding: mã hóa corpus theo khối (chạy tiếp được), dùng lại vector đã có, và tìm kiếm đầy đủ (không xấp xỉ)."""
import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .models import check_loaded, devices, half, model_file, read_json, run_jobs, signature, source
from .settings import batches, find_inputs, write_json

BLOCK = 4096
TASK = "Given a claim about climate change, retrieve scientific abstracts that support or refute the claim"
ENCODERS = {
    "e5": dict(pool="mean", query="query: ", passage="passage: ", max_length=320),
    "jina": dict(pool="last", query="Query: ", passage="Document: ", max_length=512, lora="adapters/retrieval"),
    "qwen": dict(pool="last", query=f"Instruct: {TASK}\nQuery:", passage="", max_length=512),
}


def merge_lora(cfg, name, model, folder):
    """Gộp adapter truy hồi của jina vào trọng số (ở fp32), không cần chạy mã từ xa."""
    from safetensors.torch import load_file
    config = read_json(model_file(cfg, name, f"{folder}/adapter_config.json"))
    state = load_file(model_file(cfg, name, f"{folder}/adapter_model.safetensors"))
    scale, params, used = config["lora_alpha"] / config["r"], dict(model.named_parameters()), 0
    for key in [k for k in state if k.endswith("lora_A.weight")]:
        target = params[key[key.index("layers."):].replace(".lora_A.weight", ".weight")]
        a, b = state[key].float(), state[key.replace("lora_A", "lora_B")].float()
        with torch.no_grad():
            target.add_((b @ a * scale).to(target.dtype))
        used += 2
    if not used or used != len(state):
        raise ValueError(f"Chỉ gộp được {used}/{len(state)} ma trận LoRA của {name}")


class Encoder:
    def __init__(self, cfg, name, device):
        self.spec, self.device = ENCODERS[name] | getattr(cfg, "ENCODER_OVERRIDES", {}).get(name, {}), device
        path, options = source(cfg, name)
        if self.spec.get("lora"):
            from transformers import Qwen3Config, Qwen3Model
            raw = read_json(model_file(cfg, name, "config.json"))
            config = Qwen3Config(**{k: v for k, v in raw.items() if k not in ("auto_map", "architectures", "model_type", "task_names")})
            self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False, config=config, **options)
            model, info = Qwen3Model.from_pretrained(path, config=config, dtype=torch.float32, output_loading_info=True, **options)
            if info["missing_keys"] or info["unexpected_keys"]:
                raise ValueError(f"Trọng số {name} không khớp kiến trúc: {info}")
            merge_lora(cfg, name, model, self.spec["lora"])
            model = model.to(half(device))
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(path, **options)
            model = AutoModel.from_pretrained(path, dtype=half(device), **options)
        self.tokenizer.padding_side = "right"
        self.model = check_loaded(model, name).to(device).eval()

    @torch.inference_mode()
    def encode(self, texts, kind, token_budget=16384, max_batch=64):
        """Vector chuẩn hóa L2, float16. kind: "query" hoặc "passage"."""
        ids = self.tokenizer([self.spec[kind] + t for t in texts], truncation=True, max_length=self.spec["max_length"])["input_ids"]
        order, out, start = sorted(range(len(ids)), key=lambda i: -len(ids[i])), None, 0
        while start < len(order):
            part = order[start:start + max(1, min(max_batch, token_budget // len(ids[order[start]])))]
            batch = self.tokenizer.pad({"input_ids": [ids[i] for i in part], "attention_mask": [[1] * len(ids[i]) for i in part]},
                                       return_tensors="pt").to(self.device)
            hidden = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
            if self.spec["pool"] == "mean":
                mask = batch["attention_mask"].unsqueeze(-1)
                vectors = (hidden * mask).sum(1, dtype=torch.float32) / mask.sum(1).clamp(min=1)
            else:
                vectors = hidden[torch.arange(len(part), device=hidden.device), batch["attention_mask"].sum(1) - 1].float()
            vectors = torch.nn.functional.normalize(vectors, dim=-1)
            if not torch.isfinite(vectors).all():
                raise ValueError("Vector không hữu hạn (tràn số fp16?)")
            if out is None:
                out = np.zeros((len(ids), vectors.shape[1]), dtype="float16")
            out[part] = vectors.cpu().numpy()
            start += len(part)
        return out


def encode_queries(cfg, name, texts, kind="query"):
    """Mã hóa danh sách văn bản ngắn, giữ thứ tự."""
    jobs = [list(b) for b in batches(list(range(len(texts))), 256)]
    parts = run_jobs(cfg, lambda d: Encoder(cfg, name, d), jobs, lambda job, enc, d: enc.encode([texts[i] for i in job], kind), f"{name} {kind}")
    return np.concatenate(parts)


def vector_signature(cfg, shared, name):
    spec = ENCODERS[name] | getattr(cfg, "ENCODER_OVERRIDES", {}).get(name, {})
    return {"encoder": name, "model": signature(cfg, name), "corpus_key": shared.manifest["corpus_key"], "passage": spec["passage"],
            "max_length": spec["max_length"], "pool": spec["pool"], "lora": spec.get("lora"), "block": BLOCK, "n": len(shared.doc_ids)}


def find_vectors(cfg, shared, name):
    """Thư mục vectors/<name> có đủ khối và đúng chữ ký trong Input hoặc WORK_DIR; None nếu không có."""
    want = json.loads(json.dumps(vector_signature(cfg, shared, name)))
    for path in find_inputs(cfg, f"{name}/vectors.json"):
        if read_json(path) == want and all((path.parent / f"{s}.npy").is_file() for s in range(0, want["n"], BLOCK)):
            return path.parent
    return None


def corpus_vectors(cfg, shared, name):
    """Thư mục vector corpus: dùng lại nếu đã có trong Input, nếu không thì mã hóa các khối còn thiếu."""
    ready = find_vectors(cfg, shared, name)
    if ready:
        print(f"{name}: dùng lại vector corpus ở {ready}", flush=True)
        return ready
    folder = cfg.WORK_DIR / "vectors" / name
    want = json.loads(json.dumps(vector_signature(cfg, shared, name)))
    partial = {}  # khối đã xong của phiên bị dừng giữa chừng
    for path in find_inputs(cfg, f"{name}/vectors.json"):
        if read_json(path) == want:
            partial.update({p.name: p for p in path.parent.glob("*.npy")})
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "vectors.json", want)
    for block, path in partial.items():
        if not (folder / block).exists():
            (folder / block).write_bytes(path.read_bytes())
    missing = [s for s in range(0, want["n"], BLOCK) if not (folder / f"{s}.npy").is_file()]

    def encode_block(start, encoder, device):
        vectors = encoder.encode(shared.documents[start:start + BLOCK], "passage")
        temp = folder / f"{start}.tmp"
        with temp.open("wb") as f:
            np.save(f, vectors, allow_pickle=False)
        temp.replace(folder / f"{start}.npy")

    run_jobs(cfg, lambda d: Encoder(cfg, name, d), missing, encode_block, f"{name}: mã hóa corpus")
    return folder


def verify_vectors(cfg, shared, name, folder, sample=8):
    """Mã hóa lại vài abstract và so với vector trên đĩa, để bắt vector của model hoặc corpus khác."""
    n = len(shared.doc_ids)
    rows = np.linspace(0, n - 1, sample).astype(int).tolist()
    fresh = encode_queries(cfg, name, [shared.documents[i] for i in rows], "passage").astype("float32")
    stored = np.stack([np.load(folder / f"{i // BLOCK * BLOCK}.npy", mmap_mode="r")[i % BLOCK] for i in rows]).astype("float32")
    cosine = (fresh * stored).sum(1) / np.linalg.norm(fresh, axis=1) / np.linalg.norm(stored, axis=1)
    if cosine.min() < 0.99:
        raise ValueError(f"{name}: vector ở {folder} không khớp model/corpus (cosine thấp nhất {cosine.min():.4f})")
    print(f"{name}: kiểm tra vector đạt (cosine thấp nhất {cosine.min():.4f})", flush=True)


@torch.inference_mode()
def search(cfg, folder, queries, depth):
    """Top `depth` abstract theo cosine cho từng vector truy vấn. Trả về (dòng corpus, điểm), mỗi cái (n_query, depth)."""
    device = devices(cfg)[0]
    starts = sorted(int(p.stem) for p in folder.glob("*.npy"))
    Q = torch.nn.functional.normalize(torch.from_numpy(np.asarray(queries, dtype="float32")).to(device), dim=-1)
    best_score = torch.full((len(Q), 0), -1.0, device=device)
    best_row = torch.zeros((len(Q), 0), dtype=torch.long, device=device)
    for group in batches(starts, 8):
        block = np.concatenate([np.load(folder / f"{s}.npy", allow_pickle=False) for s in group])
        D = torch.nn.functional.normalize(torch.from_numpy(block).to(device).float(), dim=-1)
        sims = torch.cat([Q[i:i + 512] @ D.T for i in range(0, len(Q), 512)])
        score, row = sims.topk(min(depth, sims.shape[1]), dim=1)
        best_score, best_row = torch.cat([best_score, score], 1), torch.cat([best_row, row + group[0]], 1)
        best_score, keep = best_score.topk(min(depth, best_score.shape[1]), dim=1)
        best_row = best_row.gather(1, keep)
    return best_row.cpu().numpy(), best_score.cpu().numpy().astype("float64")


def rrf_merge(rankings, depth, k=60, weights=None):
    """Gộp nhiều danh sách hạng bằng Reciprocal Rank Fusion. Trả về (dòng corpus, điểm RRF)."""
    total = {}
    for w, ranking in zip(weights or [1.0] * len(rankings), rankings):
        for r, i in enumerate(ranking, start=1):
            total[int(i)] = total.get(int(i), 0.0) + w / (k + r)
    order = sorted(total, key=lambda i: (-total[i], i))[:depth]
    return order, [total[i] for i in order]
