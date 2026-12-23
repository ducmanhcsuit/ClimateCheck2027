"""Notebook 00: đọc dữ liệu chính thức một lần, chuẩn hóa và xuất thư mục shared/ cho mọi notebook sau.

shared/corpus.parquet        abstract_id, title, document, year, citation_count, entities
shared/claims.parquet        lang, claim_id, split, fold, claim, claim_en
shared/judgments.parquet     lang, claim_id, abstract_id, label (chỉ train)
shared/shared_manifest.json  mã băm, số lượng, model dịch; shared_key nhận diện phiên bản dữ liệu"""
import hashlib
import json
import random
import re
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq

from ..common.models import check_loaded, devices, half, run_jobs, signature, source
from ..common.settings import CONTRACT, batches, file_hash, find_inputs, fingerprint, load_settings, run_main, write_json
from ..common.shared import LABELS, LANGUAGES

DEFAULTS = dict(
    N_FOLDS=5,
    EXPECTED_CORPUS=394269,
    EXPECTED_TRAIN=780,   # số claim train mỗi ngôn ngữ
    EXPECTED_TEST=176,    # số claim test mỗi ngôn ngữ
    CORPUS_FILES=[],      # để trống: tự tìm trong INPUT_ROOT
    CLAIM_FILES={},       # ví dụ {"train/ar": "/kaggle/input/.../train.parquet", ...}
)
MT_LANG = {"ar": "apc_Arab", "de": "deu_Latn"}
LANGUAGE_TAGS = {"ar": {"ar", "arabic"}, "de": {"de", "german", "deutsch"}}
CORPUS_COLUMNS = ["abstract_id", "title", "abstract", "year", "citation_count", "openalex_keywords", "openalex_concepts", "openalex_topics"]


def clean(value):
    return "" if value is None else " ".join(unicodedata.normalize("NFKC", str(value)).split())


def open_arrow(path):
    return pa.ipc.open_stream(pa.memory_map(str(path)))


def read_table(path, columns=None):
    if path.suffix == ".arrow":
        table = open_arrow(path).read_all()
        return table.select([c for c in columns if c in table.schema.names]) if columns else table
    names = pq.read_schema(path).names
    return pq.read_table(path, columns=[c for c in columns if c in names] if columns else None)


def schema_names(path):
    return set((open_arrow(path).schema if path.suffix == ".arrow" else pq.read_schema(path)).names)


def path_tags(path, root):
    """(split, ngôn ngữ) đọc từ đường dẫn, ưu tiên phần gần tên tệp nhất."""
    split = lang = None
    for part in reversed(path.relative_to(root).parts):
        words = set(re.findall(r"[a-z]+", part.lower()))
        splits = [s for s in ("train", "test") if s in words]
        langs = [l for l, names in LANGUAGE_TAGS.items() if words & names]
        split = split or (splits[0] if len(splits) == 1 else None)
        lang = lang or (langs[0] if len(langs) == 1 else None)
    return split, lang


def discover(cfg):
    corpus, claims = [], {}
    skip = {p.parent for p in find_inputs(cfg, "shared_manifest.json")}
    for path in sorted(p for pattern in ("*.parquet", "*.arrow") for p in cfg.INPUT_ROOT.rglob(pattern)):
        if path.resolve().parent in skip:
            continue
        names = schema_names(path)
        if {"abstract_id", "abstract"} <= names and "claim" not in names:
            corpus.append(path)
        elif {"claim_id", "claim"} <= names:
            split, lang = path_tags(path, cfg.INPUT_ROOT)
            if split and lang:
                claims.setdefault(f"{split}/{lang}", []).append(path)
    if cfg.CORPUS_FILES:
        corpus = [cfg.INPUT_ROOT / p for p in cfg.CORPUS_FILES]
    claims |= {k: [cfg.INPUT_ROOT / p] for k, p in cfg.CLAIM_FILES.items()}
    wanted = {f"{s}/{l}" for s in ("train", "test") for l in LANGUAGES}
    if not corpus or set(claims) != wanted or any(len(v) != 1 for v in claims.values()):
        shown = {k: [str(p) for p in v] for k, v in claims.items()}
        raise FileNotFoundError("Không xác định được dữ liệu chính thức. Gắn Dataset corpus và claim, hoặc điền CORPUS_FILES / CLAIM_FILES."
                                f"\n  corpus: {[str(p) for p in corpus]}\n  claim: {shown}")
    return corpus, {k: v[0] for k, v in claims.items()}


def names_of(items):
    return [clean(x["display_name"]).lower() for x in items or [] if x and x.get("display_name")]


def build_corpus(paths, expected):
    out = {c: [] for c in ("abstract_id", "title", "document", "year", "citation_count", "entities")}
    for path in paths:
        for batch in read_table(path, CORPUS_COLUMNS).to_batches(max_chunksize=4096):
            for row in batch.to_pylist():
                title, abstract = clean(row["title"]), clean(row["abstract"])
                if not abstract:
                    raise ValueError(f"Abstract trống: {row['abstract_id']}")
                out["abstract_id"].append(int(row["abstract_id"]))
                out["title"].append(title)
                out["document"].append(f"{title}. {abstract}" if title else abstract)
                for name in ("year", "citation_count"):
                    out[name].append(None if row.get(name) is None else float(row[name]))
                out["entities"].append(list(dict.fromkeys(
                    n for c in ("openalex_keywords", "openalex_concepts", "openalex_topics") for n in names_of(row.get(c)))))
    ids = out["abstract_id"]
    if len(ids) != expected or len(set(ids)) != len(ids):
        raise ValueError(f"Corpus có {len(ids):,} dòng, {len(set(ids)):,} ID khác nhau; cần {expected:,}")
    digest = hashlib.sha256()
    for i, text in zip(ids, out["document"]):
        digest.update(f"{i}\t{text}\n".encode())
    schema = pa.schema([("abstract_id", pa.int64()), ("title", pa.string()), ("document", pa.string()), ("year", pa.float32()),
                        ("citation_count", pa.float32()), ("entities", pa.list_(pa.string()))])
    return pa.table(out, schema=schema), digest.hexdigest()


def build_claims(cfg, files, known_ids):
    claims, judgments = {"train": {}, "test": {}}, {}
    for split in ("train", "test"):
        for lang in LANGUAGES:  # cùng thứ tự với V4, để chữ ký cache bản dịch trùng nhau
            seen = set()
            for row in read_table(files[f"{split}/{lang}"]).to_pylist():
                key, text = (lang, row["claim_id"]), clean(row["claim"])
                if not text or claims[split].setdefault(key, text) != text or (split == "test" and key in seen):
                    raise ValueError(f"Claim trống, lặp hoặc không nhất quán: {key}")
                seen.add(key)
                if split == "train":
                    aid, label = int(row["abstract_id"]), clean(row["annotation"])
                    if aid not in known_ids or label not in LABELS or judgments.setdefault((*key, aid), label) != label:
                        raise ValueError(f"Cặp train không hợp lệ: {key} {aid} {label}")
                elif clean(row.get("annotation")):
                    raise ValueError("Tệp test có nhãn")
            expected = cfg.EXPECTED_TRAIN if split == "train" else cfg.EXPECTED_TEST
            if len(seen) != expected:
                raise ValueError(f"{split}/{lang}: {len(seen)} claim, cần {expected}")
        ids = [{k[1] for k in claims[split] if k[0] == lang} for lang in LANGUAGES]
        if ids[0] != ids[1]:
            raise ValueError(f"claim_id của hai ngôn ngữ ở {split} không trùng nhau")
    if {k[1] for k in claims["train"]} & {k[1] for k in claims["test"]}:
        raise ValueError("Train và test trùng claim_id")
    ids = sorted({k[1] for k in claims["train"]})
    random.Random(cfg.SEED).shuffle(ids)  # đúng phép chia fold của V3/V4
    return claims, judgments, {q: i % cfg.N_FOLDS for i, q in enumerate(ids)}


def translate(cfg, claims):
    """NLLB-200 1.3B, beam 3, mỗi ngôn ngữ dịch riêng. Dùng lại cache dịch của V4 nếu có trong Input."""
    name = "translations-" + fingerprint([signature(cfg, "nllb13"), MT_LANG, list(claims.items()), "beam3-v1"]) + ".json"
    for path in find_inputs(cfg, name):
        texts = {(lang, q): t for lang, q, t in json.loads(path.read_text(encoding="utf-8"))}
        if set(texts) == set(claims) and all(texts.values()):
            print("Dùng lại bản dịch:", path, flush=True)
            return texts, name
    if devices(cfg) == ["cpu"]:
        raise RuntimeError("Không thấy bản dịch cũ trong Input. Gắn output notebook V4.4, hoặc bật GPU T4 x2 và Internet để dịch lại.")
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    def load(device):
        path, options = source(cfg, "nllb13")
        model = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=half(device), **options)
        return AutoTokenizer.from_pretrained(path, **options), check_loaded(model, "nllb13").to(device).eval()

    def process(keys, loaded, device):
        tokenizer, model = loaded
        tokenizer.src_lang = MT_LANG[keys[0][0]]
        tokens = tokenizer([claims[k] for k in keys], padding=True, return_tensors="pt").to(device)
        output = model.generate(**tokens, forced_bos_token_id=tokenizer.convert_tokens_to_ids("eng_Latn"), max_new_tokens=192,
                                num_beams=3, do_sample=False)
        return dict(zip(keys, map(clean, tokenizer.batch_decode(output, skip_special_tokens=True)), strict=True))

    jobs = [b for lang in LANGUAGES for b in batches([k for k in claims if k[0] == lang], 8)]
    texts = {k: t for part in run_jobs(cfg, load, jobs, process, "dịch NLLB") for k, t in part.items()}
    if not all(texts.values()):
        raise ValueError("Có bản dịch rỗng")
    return texts, name


def main():
    cfg = load_settings(**DEFAULTS)
    out = cfg.WORK_DIR / "shared"
    corpus_files, claim_files = discover(cfg)
    corpus, corpus_key = build_corpus(corpus_files, cfg.EXPECTED_CORPUS)
    claims, judgments, fold = build_claims(cfg, claim_files, set(corpus["abstract_id"].to_pylist()))
    everything = {**claims["train"], **claims["test"]}
    english, translation_file = translate(cfg, everything)

    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(corpus, out / "corpus.parquet", compression="zstd")
    order = [(split, k) for split in ("train", "test") for k in claims[split]]
    pq.write_table(pa.table({
        "lang": [k[0] for _, k in order], "claim_id": [k[1] for _, k in order], "split": [s for s, _ in order],
        "fold": pa.array([fold.get(k[1], -1) for _, k in order], pa.int8()),
        "claim": [everything[k] for _, k in order], "claim_en": [english[k] for _, k in order]}), out / "claims.parquet")
    pq.write_table(pa.table({"lang": [k[0] for k in judgments], "claim_id": [k[1] for k in judgments],
                             "abstract_id": pa.array([k[2] for k in judgments], pa.int64()), "label": list(judgments.values())}),
                   out / "judgments.parquet")
    # Bản dịch theo đúng tên cache của V4, để notebook 08 dùng cùng văn bản.
    write_json(out / translation_file, [[*k, english[k]] for k in everything])
    texts_key = fingerprint(sorted([*k, everything[k], english[k]] for k in everything))
    shared_key = fingerprint([CONTRACT, corpus_key, texts_key, sorted(fold.items()), sorted([*k, v] for k, v in judgments.items())])
    counts = {"corpus": corpus.num_rows, "claims": len(everything), "judgments": len(judgments),
              "abstracts_with_entities": sum(bool(e) for e in corpus["entities"].to_pylist())}
    write_json(out / "shared_manifest.json", {
        "contract": CONTRACT, "shared_key": shared_key, "corpus_key": corpus_key, "texts_key": texts_key, "run_id": cfg.RUN_ID,
        "seed": cfg.SEED, "n_folds": cfg.N_FOLDS, "translation_model": signature(cfg, "nllb13"), "translation_file": translation_file,
        "counts": counts, "input_sha256": {str(p): file_hash(p) for p in [*corpus_files, *claim_files.values()]}})
    print(json.dumps(counts), "· shared_key", shared_key[:12], flush=True)


if __name__ == "__main__":
    run_main(main)
