"""Notebook 04 · Late Interaction: ColBERTv2, MaxSim đầy đủ trên toàn corpus.

Không lưu chỉ mục: 394k abstract × ~200 token × 128 chiều cần khoảng 20 GB. Thay vào đó, mỗi lô abstract được mã hóa rồi chấm
ngay với mọi claim trên GPU, chỉ giữ top DEPTH. Kết quả là MaxSim chính xác, không qua bước xấp xỉ như PLAID."""
import string

import numpy as np
import torch

from ..common.contract import write_branch
from ..common.models import check_loaded, devices, half, model_file, run_jobs, signature, source
from ..common.settings import batches, find_inputs, fingerprint, load_settings, run_main
from ..common.shared import load_shared

DEFAULTS = dict(
    QUERY_LENGTH=48,   # claim ngắn hơn được đệm bằng [MASK] như ColBERTv2 gốc
    DOC_LENGTH=300,
    DOC_BATCH=32,
    BLOCK=8192,        # đơn vị lưu để chạy tiếp
)


class ColBERT:
    def __init__(self, cfg, device):
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, BertConfig, BertModel
        path, options = source(cfg, "colbert")
        self.cfg, self.device = cfg, device
        self.tokenizer = AutoTokenizer.from_pretrained(path, **options)
        state = load_file(model_file(cfg, "colbert", "model.safetensors"))
        bert = BertModel(BertConfig.from_pretrained(path, **options), add_pooling_layer=False)
        loaded = bert.load_state_dict({k.removeprefix("bert."): v for k, v in state.items() if k.startswith("bert.")}, strict=False)
        missing = [k for k in loaded.missing_keys if "position_ids" not in k]
        if missing:
            raise ValueError(f"Thiếu trọng số ColBERT: {missing[:3]}")
        self.bert = check_loaded(bert, "colbert").to(device, half(device)).eval()
        self.linear = state["linear.weight"].to(device, half(device))
        ids, unknown = self.tokenizer.convert_tokens_to_ids, self.tokenizer.unk_token_id
        self.query_marker, self.doc_marker = ids("[unused0]"), ids("[unused1]")
        if unknown in (self.query_marker, self.doc_marker):
            raise ValueError("Tokenizer ColBERT thiếu token đánh dấu [unused0] / [unused1]")
        self.punctuation = torch.tensor([ids(c) for c in string.punctuation if ids(c) != unknown], device=device)

    def _tokens(self, texts, marker, length, pad, size=None):
        body = self.tokenizer(texts, add_special_tokens=False, truncation=True, max_length=length - 3)["input_ids"]
        ids = [[self.tokenizer.cls_token_id, marker, *b, self.tokenizer.sep_token_id] for b in body]
        size = size or max(map(len, ids))
        return (torch.tensor([x + [pad] * (size - len(x)) for x in ids], device=self.device),
                torch.tensor([[1] * len(x) + [0] * (size - len(x)) for x in ids], device=self.device))

    def _embed(self, tokens, attention):
        hidden = self.bert(input_ids=tokens, attention_mask=attention).last_hidden_state
        return torch.nn.functional.normalize(hidden @ self.linear.T, dim=-1)

    def queries(self, texts):
        """(n, QUERY_LENGTH, chiều). Token [MASK] đệm cuối cũng tham gia MaxSim (query augmentation của ColBERT)."""
        tokens, attention = self._tokens(texts, self.query_marker, self.cfg.QUERY_LENGTH, self.tokenizer.mask_token_id, self.cfg.QUERY_LENGTH)
        return torch.cat([self._embed(tokens[i:i + 64], attention[i:i + 64]) for i in range(0, len(texts), 64)])

    def documents(self, texts):
        """(vector token, mặt nạ token được tính). Dấu câu bị bỏ như ColBERTv2 gốc."""
        tokens, attention = self._tokens(texts, self.doc_marker, self.cfg.DOC_LENGTH, self.tokenizer.pad_token_id)
        return self._embed(tokens, attention), attention.bool() & ~torch.isin(tokens, self.punctuation)


def maxsim(Q, D, valid):
    """Q: (n claim, token, chiều) · D: (n abstract, token, chiều) -> (n claim, n abstract)."""
    n_q, len_q, dim = Q.shape
    sims = D @ Q.reshape(-1, dim).T  # (abstract, token abstract, mọi token của mọi claim)
    sims.masked_fill_(~valid.unsqueeze(-1), -1.0)
    return sims.amax(1).view(len(D), n_q, len_q).sum(-1, dtype=torch.float32).T


def main():
    cfg = load_settings(**DEFAULTS)
    shared = load_shared(cfg)
    print("Thiết bị:", devices(cfg))
    texts = [shared.english[k] for k in shared.keys]
    key = fingerprint([signature(cfg, "colbert"), shared.key, cfg.QUERY_LENGTH, cfg.DOC_LENGTH, cfg.BLOCK, cfg.DEPTH])[:24]
    folder = cfg.WORK_DIR / "colbert_blocks"
    folder.mkdir(exist_ok=True)
    names = {start: f"colbert-{key}-{start}.npz" for start in range(0, len(shared.documents), cfg.BLOCK)}

    def ready():
        return {p.name: p for p in find_inputs(cfg, f"colbert-{key}-*.npz")}

    def load(device):
        model = ColBERT(cfg, device)
        with torch.inference_mode():
            return model, model.queries(texts)

    def score_block(start, loaded, device):
        model, Q = loaded
        docs = shared.documents[start:start + cfg.BLOCK]
        best_s = torch.empty((len(Q), 0), device=device)
        best_i = torch.empty((len(Q), 0), dtype=torch.long, device=device)
        for part in batches(sorted(range(len(docs)), key=lambda i: -len(docs[i])), cfg.DOC_BATCH):
            scores = maxsim(Q, *model.documents([docs[i] for i in part]))
            if not torch.isfinite(scores).all():
                raise ValueError("ColBERT: điểm không hữu hạn")
            best_s = torch.cat([best_s, scores], 1)
            best_i = torch.cat([best_i, torch.tensor(part, device=device).expand(len(Q), -1)], 1)
            if best_s.shape[1] > 2 * cfg.DEPTH:
                best_s, keep = best_s.topk(cfg.DEPTH, dim=1)
                best_i = best_i.gather(1, keep)
        best_s, keep = best_s.topk(min(cfg.DEPTH, best_s.shape[1]), dim=1)
        temp = folder / f"tmp-{start}.npz"
        np.savez(temp, score=best_s.cpu().numpy(), row=(best_i.gather(1, keep) + start).cpu().numpy().astype("int32"))
        temp.replace(folder / names[start])

    done = ready()
    run_jobs(cfg, load, [s for s, n in names.items() if n not in done], score_block, "ColBERT: chấm corpus")
    done = ready()
    parts = [np.load(done[n]) for n in names.values()]
    score, row = np.concatenate([p["score"] for p in parts], 1), np.concatenate([p["row"] for p in parts], 1)
    out = {}
    for q, k in enumerate(shared.keys):
        top = np.lexsort((row[q], -score[q]))[:cfg.DEPTH]
        out[k] = (row[q][top], score[q][top])
    write_branch(cfg, shared, "colbertv2", "colbert", out, query="claim_en", model=signature(cfg, "colbert"),
                 query_length=cfg.QUERY_LENGTH, doc_length=cfg.DOC_LENGTH)


if __name__ == "__main__":
    run_main(main)
