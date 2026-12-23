"""Nạp model embedding bằng lớp có sẵn của transformers (không chạy mã từ xa) và mã hóa theo ngân sách token."""
import json, time
import numpy as np, torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer, Qwen3Config, Qwen3Model

TASK = "Given a claim about climate change, retrieve scientific abstracts that support or refute the claim"
MODELS = {
    "qwen3e06": dict(repo="Qwen/Qwen3-Embedding-0.6B", rev="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", pool="last",
                     q=f"Instruct: {TASK}\nQuery:", d=""),
    "jina5s": dict(repo="jinaai/jina-embeddings-v5-text-small", rev="dd76d535f5447ca3897a9c893fb1e612ead98192", pool="last",
                   q="Query: ", d="Document: ", lora="adapters/retrieval"),
    "arcticl": dict(repo="Snowflake/snowflake-arctic-embed-l-v2.0", rev="ac6544c8a46e00af67e330e85a9028c66b8cfd9a", pool="cls",
                    q="query: ", d=""),
    "harrier06": dict(repo="microsoft/harrier-oss-v1-0.6b", rev="f9b9dc8d367d443f2479d27aa5d8d2850c0774ee", pool="last",
                      q=f"Instruct: {TASK}\nQuery: ", d=""),
}


def merge_lora(model, folder):
    cfg = json.load(open(f"{folder}/adapter_config.json"))
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(f"{folder}/adapter_model.safetensors")
    params = dict(model.named_parameters())
    used = 0
    for key in [k for k in sd if k.endswith("lora_A.weight")]:
        name = key[key.index("layers."):].replace(".lora_A.weight", ".weight")
        a, b = sd[key].float(), sd[key.replace("lora_A", "lora_B")].float()
        with torch.no_grad():
            params[name].add_((b @ a * scale).to(params[name].dtype))
        used += 2
    assert used == len(sd) and used > 0, (used, len(sd))
    print(f"gộp LoRA: {used // 2} ma trận, scale {scale}", flush=True)


class Encoder:
    def __init__(self, name, device="cuda", dtype=torch.bfloat16):
        self.name, self.spec, self.device = name, MODELS[name], device
        path = snapshot_download(self.spec["repo"], revision=self.spec["rev"], local_files_only=True,
                                 allow_patterns=["config.json", "tokenizer*.json", "model.safetensors", "adapters/retrieval/*"])
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        self.tok.padding_side = "right"
        if "lora" in self.spec:
            raw = json.load(open(f"{path}/config.json"))
            cfg = Qwen3Config(**{k: v for k, v in raw.items() if k not in ("auto_map", "architectures", "model_type", "task_names")})
            # gộp ở fp32 rồi mới hạ kiểu, tránh mất chính xác
            model, info = Qwen3Model.from_pretrained(path, config=cfg, dtype=torch.float32, output_loading_info=True)
            assert not info["missing_keys"] and not info["unexpected_keys"], info
            merge_lora(model, f"{path}/{self.spec['lora']}")
            self.model = model.to(dtype)
        else:
            self.model, info = AutoModel.from_pretrained(path, dtype=dtype, output_loading_info=True)
            print("missing", info["missing_keys"], "unexpected", list(info["unexpected_keys"])[:3], flush=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def encode(self, texts, kind, max_length=512, budget=16384, max_bs=64, log=0):
        texts = [self.spec[kind] + t for t in texts]
        ids = self.tok(texts, truncation=True, max_length=max_length)["input_ids"]
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        out, t0, done, s = None, time.time(), 0, 0
        while s < len(order):
            L = len(ids[order[s]])
            part = order[s:s + max(1, min(max_bs, budget // L))]
            batch = self.tok.pad({"input_ids": [ids[i] for i in part]}, return_tensors="pt").to(self.device)
            h = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
            if self.spec["pool"] == "cls":
                v = h[:, 0]
            else:
                v = h[torch.arange(len(part), device=h.device), batch["attention_mask"].sum(1) - 1]
            v = torch.nn.functional.normalize(v.float(), dim=-1)
            if not torch.isfinite(v).all():
                raise ValueError("vector không hữu hạn")
            if out is None:
                out = np.zeros((len(ids), v.shape[1]), "float16")
            out[part] = v.cpu().numpy()
            s += len(part); done += sum(len(ids[i]) for i in part)
            if log and (s // log) != ((s - len(part)) // log):
                print(f"  {s}/{len(ids)} {done / (time.time() - t0):,.0f} tok/s", flush=True)
        return out
