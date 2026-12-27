"""Tạo dữ liệu tổng hợp và model tí hon để chạy thử cả 9 notebook trên CPU.

    python tests/mock/make_mock.py outputs/mock_v5 [thư mục models của mock V4]

3.000 abstract, 60 claim train và 12 claim test mỗi ngôn ngữ; claim AR và DE giống nhau và "bản dịch" trùng claim. Văn bản và nhãn
trùng mock của V4 (cùng seed), nên cache điểm của mock V4.4 dùng lại được để thử phần dùng lại điểm của notebook 08; khi đó truyền
thư mục models của mock V4 vì chữ ký cache có đường dẫn model."""
import json
import random
import sys
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import save_file
from transformers import (BertConfig, BertForMaskedLM, BertForSequenceClassification, BertModel, BertTokenizerFast, Qwen2Config,
                          Qwen2ForCausalLM, Qwen3Config, Qwen3Model)

LABELS = ["Supports", "Refutes", "Not Enough Information"]
TOPICS = [[f"t{t}w{j}" for j in range(15)] for t in range(40)]
COMMON = [f"c{j}" for j in range(200)] + ["carbon", "dioxide", "methane", "climate", "change", "sea", "level"]


def make_data(root):
    rng, extra = random.Random(0), random.Random(1)
    inp = root / "data"
    (inp / "corpus").mkdir(parents=True, exist_ok=True)
    docs = []
    for d in range(3000):
        topic = TOPICS[d % 40]
        words = rng.choices(topic, k=12) + rng.choices(COMMON, k=28)
        rng.shuffle(words)
        tagged = extra.random() < .5  # một nửa corpus thiếu metadata, như corpus thật
        docs.append({"abstract_id": str(100000 + d), "title": " ".join(rng.choices(topic, k=4)),
                     "abstract": ". ".join(" ".join(words[i:i + 8]) for i in range(0, 40, 8)) + ".", "year": 1990 + d % 30,
                     "openalex_keywords": [{"display_name": w} for w in extra.sample(topic, 3)] if tagged else None,
                     "openalex_concepts": [{"display_name": "Climate change"}] if tagged else None})
    pd.DataFrame(docs).to_parquet(inp / "corpus" / "climatecheck_publications_corpus.parquet", index=False)
    for split, n in (("train", 60), ("test", 12)):
        rows = {"ar": [], "de": []}
        for q in range(n):
            t = rng.randrange(40)
            text = " ".join(rng.choices(TOPICS[t], k=6) + rng.choices(COMMON, k=3))
            golds = rng.sample([d for d in range(3000) if d % 40 == t], 4)
            for lang in ("ar", "de"):
                claim = {"claim_id": f"{split}-{q:03d}", "claim": text}
                rows[lang] += [claim | {"abstract_id": str(100000 + g), "annotation": rng.choice(LABELS)} for g in golds] if split == "train" else [claim]
        for lang in ("ar", "de"):
            folder = inp / "claims" / lang / split
            folder.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows[lang]).to_parquet(folder / f"{split}.parquet", index=False)


def make_models(root, old):
    models = root / "models"
    prompts = ("system user assistant judge whether the document meets requirements based on instruct provided note that answer can only be or find "
               "scientific evidence verify claim relevant may support contradict exclude merely topical material without bearing im start end think "
               "translate following rewrite keywords").split()
    vocab = list(dict.fromkeys(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "yes", "no", "query", "passage", *":.<>|_,", "[unused0]", "[unused1]",
                                *(w for t in TOPICS for w in t), *COMMON, *map(str, range(10)), *prompts]))
    folder = models / "_tok"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tok = BertTokenizerFast(vocab=str(folder / "vocab.txt"), do_lower_case=False)
    chat = BertTokenizerFast(vocab=str(folder / "vocab.txt"), do_lower_case=False)
    chat.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    size = dict(vocab_size=len(tok), hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64)
    bert, qwen = size | {"max_position_embeddings": 1024}, size | {"num_hidden_layers": 2, "num_key_value_heads": 1, "max_position_embeddings": 2048}
    nli = {0: "entailment", 1: "neutral", 2: "contradiction"}
    torch.manual_seed(0)

    def save(name, model, tokenizer=tok):
        model.save_pretrained(models / name)
        tokenizer.save_pretrained(models / name)

    save("splade", BertForMaskedLM(BertConfig(**bert)))
    save("jina", Qwen3Model(Qwen3Config(**qwen, head_dim=16)))
    save("qwen_emb", Qwen3Model(Qwen3Config(**qwen, head_dim=16)))
    colbert = BertModel(BertConfig(**bert), add_pooling_layer=False)
    save("colbert", colbert)
    save_file({f"bert.{k}": v.contiguous() for k, v in colbert.state_dict().items()} | {"linear.weight": torch.randn(16, 32)},
              models / "colbert" / "model.safetensors")
    if old:
        return
    save("dense", BertModel(BertConfig(**bert)))
    save("rank", BertForSequenceClassification(BertConfig(**bert, num_labels=1)))
    save("rank_en", BertForSequenceClassification(BertConfig(**bert, num_labels=1)))
    save("nli", BertForSequenceClassification(BertConfig(**bert, num_labels=3, id2label=nli, label2id={v: k for k, v in nli.items()})))
    for name in ("qwen", "llm"):
        save(name, Qwen2ForCausalLM(Qwen2Config(**qwen, tie_word_embeddings=False)), chat)
    tok.add_tokens(["apc_Arab", "deu_Latn", "eng_Latn"], special_tokens=True)  # notebook 08 kiểm mã ngôn ngữ của NLLB; bản dịch lấy từ cache
    tok.save_pretrained(models / "mt")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    old = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
    make_data(root)
    make_models(root, old)
    own, shared = root / "models", old or root / "models"
    places = {r: shared / d for r, d in (("nllb13", "mt"), ("mt_nllb13", "mt"), ("llm", "llm"), ("llm_t2", "llm"), ("e5", "dense"), ("dense", "dense"),
                                         ("rank", "rank"), ("rank_en", "rank_en"), ("rerank_qwen", "qwen"), ("qwen_ft", "qwen"), ("nli", "nli"))}
    places |= {"splade": own / "splade", "colbert": own / "colbert", "jina": own / "jina", "qwen": own / "qwen_emb"}
    (root / "models.json").write_text(json.dumps({k: str(v) for k, v in places.items()}, indent=1), encoding="utf-8")
    print("Mock sẵn sàng:", root)
