"""Tạo dữ liệu tổng hợp + model tí hon cho mock test notebook v3. Cách dùng: python make_mock.py <root>"""
import json
import random
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import (BertConfig, BertModel, BertForSequenceClassification, BertTokenizerFast,
                          Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM)

root = Path(sys.argv[1])
rng = random.Random(0)
inp = root / "input"
(inp / "corpus").mkdir(parents=True, exist_ok=True)
for lang in ("ar", "de"):
    for split in ("train", "test"):
        (inp / "claims" / lang / split).mkdir(parents=True, exist_ok=True)

topics = [[f"t{t}w{j}" for j in range(15)] for t in range(40)]
common = [f"c{j}" for j in range(200)] + ["carbon", "dioxide", "methane", "climate", "change", "sea", "level"]
docs = []
for d in range(3000):
    t = d % 40
    words = rng.choices(topics[t], k=12) + rng.choices(common, k=28)
    rng.shuffle(words)
    docs.append({"abstract_id": str(100000 + d), "title": " ".join(rng.choices(topics[t], k=4)),
                 "abstract": ". ".join(" ".join(words[i:i + 8]) for i in range(0, 40, 8)) + ".",
                 "year": 1990 + d % 30})
pd.DataFrame(docs).to_parquet(inp / "corpus" / "climatecheck_publications_corpus.parquet", index=False)

labels = ["Supports", "Refutes", "Not Enough Information"]
for split, n in (("train", 60), ("test", 12)):
    claim_rows = {"ar": [], "de": []}
    for q in range(n):
        t = rng.randrange(40)
        text = " ".join(rng.choices(topics[t], k=6) + rng.choices(common, k=3))
        qid = f"{split}-{q:03d}"
        golds = rng.sample([d for d in range(3000) if d % 40 == t], 4)
        for lang in ("ar", "de"):
            if split == "train":
                for g in golds:
                    claim_rows[lang].append({"claim_id": qid, "claim": text, "abstract_id": str(100000 + g),
                                             "annotation": rng.choice(labels)})
            else:
                claim_rows[lang].append({"claim_id": qid, "claim": text})
    for lang in ("ar", "de"):
        pd.DataFrame(claim_rows[lang]).to_parquet(inp / "claims" / lang / split / f"{split}.parquet", index=False)

# Tokenizer chung (WordPiece kiểu BERT) có mã ngôn ngữ NLLB và token yes/no.
vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "yes", "no", "query", "passage", ":", ".", "<", ">", "|", "_",
         "apc_arab", "deu_latn", "eng_latn"] + [w for t in topics for w in t] + common + [str(i) for i in range(10)]
vocab += [w for w in "system user assistant judge whether the document meets requirements based on instruct provided note that answer can only be or find scientific evidence verify claim relevant may support contradict exclude merely topical material without bearing im start end think translate following rewrite keywords".split() if w not in vocab]
models = root / "models"
tok_dir = models / "_tok"
tok_dir.mkdir(parents=True, exist_ok=True)
(tok_dir / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
tok = BertTokenizerFast(vocab=str(tok_dir / "vocab.txt"), do_lower_case=False)
tok.add_special_tokens({"additional_special_tokens": ["apc_Arab", "deu_Latn", "eng_Latn"]})
V = len(tok)
torch.manual_seed(0)
bert = dict(vocab_size=V + 8, hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
            max_position_embeddings=1024)


def save(name, model, tokenizer=tok):
    path = models / name
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


save("dense", BertModel(BertConfig(**bert)))
save("rank", BertForSequenceClassification(BertConfig(**bert, num_labels=1)))
save("rank_en", BertForSequenceClassification(BertConfig(**bert, num_labels=1)))
save("nli", BertForSequenceClassification(BertConfig(**bert, num_labels=3, id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
                                                     label2id={"entailment": 0, "neutral": 1, "contradiction": 2})))
qcfg = Qwen2Config(vocab_size=V + 8, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=64, max_position_embeddings=2048, tie_word_embeddings=False)
qtok = BertTokenizerFast(vocab=str(tok_dir / "vocab.txt"), do_lower_case=False)
qtok.chat_template = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
save("qwen", Qwen2ForCausalLM(qcfg), qtok)
save("llm", Qwen2ForCausalLM(qcfg), qtok)
# Như Qwen3-Reranker-4B thật: lm_head dùng chung embedding và không có trong checkpoint (dùng qua MOCK_QWEN_FT=qwen_tied).
save("qwen_tied", Qwen3ForCausalLM(Qwen3Config(vocab_size=V + 8, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                               num_key_value_heads=1, head_dim=16, intermediate_size=64,
                                               max_position_embeddings=2048, tie_word_embeddings=True)), qtok)
(models / "mt").mkdir(exist_ok=True)
tok.save_pretrained(models / "mt")
print("mock ready", root, "vocab", V)
