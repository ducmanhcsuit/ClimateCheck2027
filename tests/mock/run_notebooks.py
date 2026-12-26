"""Chạy các ô của notebook thật (notebooks/0*.ipynb) trên dữ liệu mock, mỗi notebook một thư mục Input riêng như trên Kaggle.

    python tests/mock/run_notebooks.py <root mock> <tên lượt chạy> [00 01 ...] [--set 08.POOL_EXPERIMENT='"E5"'] [--input 08=<thư mục>] [--drop 06=04]

Input của mỗi notebook là đúng những gì phần mô tả của nó yêu cầu, nên lượt chạy cũng kiểm tra danh sách Input đó có đủ không.
--set ghi đè CONFIG (giá trị JSON), --input gắn thêm thư mục, --drop bỏ output của một notebook trước khỏi Input."""
import argparse
import base64
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INPUTS = {"00": ["data"], "01": ["00"], "02": ["00"], "03": ["00"], "04": ["00"], "05": ["00", "02"], "06": ["00", "01", "02", "03", "04", "05"],
          "07": ["00", "01", "02", "03", "04", "05", "06"], "08": ["00", "01", "02", "03", "04", "05", "06", "07"]}
MT_LANG = {"ar": "apc_Arab", "de": "deu_Latn"}
REMOTE = "/tmp/cc27_src"
NO_LORA = {"ENCODER_OVERRIDES": {"jina": {"lora": None}}}


def overrides(models):
    """Thu nhỏ mọi kích thước cho vừa corpus mock."""
    branch = {"DEPTH": 60, "LOCAL_MODELS": models}
    agent = {"LLM_BATCH": 16, **NO_LORA}
    ranker = {r: models[m] for r, m in (("mt_nllb13", "mt_nllb13"), ("llm_t2", "llm_t2"), ("llm_t2s", "llm_t2"), ("dense", "dense"), ("rank", "rank"), ("rank_en", "rank_en"),
                                        ("qwen", "rerank_qwen"), ("qwen_ft", "qwen_ft"), ("nli", "nli"))}
    return {
        "00": {"EXPECTED_CORPUS": 3000, "EXPECTED_TRAIN": 60, "EXPECTED_TEST": 12, "LOCAL_MODELS": models},
        "01": branch | {"BLOCK": 1000, "SPLADE_TERMS": 40}, "02": branch | NO_LORA, "03": branch | {"MAX_DF": 0.2},
        "04": branch | {"BLOCK": 1000}, "05": branch | agent, "06": {"DEPTH": 60, "POOL_K": 40, "EXTEND": 10}, "07": branch | agent | {"ANSWERS": ["yes", "no"], "ADD": 8},
        "08": {"EXPECTED_CORPUS": 3000, "EXPECTED_TEST_PER_LANGUAGE": 12, "BRANCH_K": 60, "POOL_K": 40, "QWEN_POOL": 15, "NLI_POOL": 10, "FT_POOL": 20, "MT2_BGE_POOL": 20, "MT2_NLI_POOL": 10, "MT2_QWEN_POOL": 10,
               "FT_NEG_RANKS": [5, 40], "SHARD_CLAIMS": 8, "BLOCK_SIZE": 1000, "PRIOR_KNN": 5, "LOCAL_MODELS": ranker, "LLM_T2_ANSWERS": ["yes", "no", "or"], "T2S_QUANT": "",
               "REUSE_POOLS": [[55, 3]], "QFT_POOL": 10, "QFT_NEG_RANKS": [5, 30], "QFT_LAYERS": 1, "QFT_GATE_MIN": None, "ALLOW_COLD_START": True},
    }


def link_tree(source, target):
    shutil.copytree(source, target, copy_function=lambda a, b: os.link(a, b), dirs_exist_ok=True)


def identity_translation(folder, data, model):
    """Model dịch thật không có bản tí hon: đặt sẵn bản dịch trùng claim, đúng tên cache mà notebook 00 tìm."""
    import pandas as pd
    claims = []
    for split in ("train", "test"):
        for lang in ("ar", "de"):
            frame = pd.read_parquet(data / "claims" / lang / split / f"{split}.parquet").drop_duplicates("claim_id")
            claims += [((lang, q), c) for q, c in zip(frame["claim_id"], frame["claim"])]
    digest = hashlib.sha256(json.dumps([model, MT_LANG, claims, "beam3-v1"], sort_keys=True, default=str).encode()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"translations-{digest}.json").write_text(json.dumps([[*k, c] for k, c in claims], ensure_ascii=False), encoding="utf-8")


def second_translation(path, data, lang):
    """Bản dịch thứ hai của mock: claim đảo thứ tự từ và bỏ từ cuối, đúng cấu trúc rerank/data/claims_<lang>_mt2.json."""
    import pandas as pd
    key = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
    source = sorted({(q, c) for split in ("train", "test") for q, c in
                     pd.read_parquet(data / "claims" / lang / split / f"{split}.parquet")[["claim_id", "claim"]].itertuples(index=False)})
    texts = [[q, " ".join(c.split()[-2::-1])] for q, c in source]
    path.write_text(json.dumps({"translator": "mock", "source_key": key([list(x) for x in source]), "texts_key": key(texts), "texts": texts}), encoding="utf-8")


def ready_scores(path, data, test_docs):
    """Điểm Task 2 chấm sẵn của mock: ngẫu nhiên, nghiêng về nhãn thật ở cặp train (để thấy cột được dùng); test có đủ test_docs abstract đầu corpus."""
    import numpy as np
    import pandas as pd
    key = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
    rng, scores, source = np.random.default_rng(0), {}, {}
    labels = ["Supports", "Refutes", "Not Enough Information"]
    corpus = next(p for p in sorted(data.rglob("*.parquet")) if "claims" not in p.parts)
    ids = sorted(int(x) for x in pd.read_parquet(corpus, columns=["abstract_id"])["abstract_id"])[:test_docs]
    for lang in ("ar", "de"):
        frames = {s: pd.read_parquet(data / "claims" / lang / s / f"{s}.parquet") for s in ("train", "test")}
        source[lang] = key([list(x) for x in sorted({(q, c) for f in frames.values() for q, c in zip(f["claim_id"], f["claim"])})])
        scores[lang] = {}
        for q, d, l in zip(frames["train"]["claim_id"], frames["train"]["abstract_id"], frames["train"]["annotation"]):
            scores[lang].setdefault(q, {})[str(int(d))] = rng.dirichlet(np.ones(3) + 3 * np.eye(3)[labels.index(" ".join(str(l).split()))]).round(7).tolist()
        for q in sorted(set(frames["test"]["claim_id"])):
            scores[lang][q] = {str(d): p for d, p in zip(ids, rng.dirichlet(np.ones(3), len(ids)).round(7).tolist())}
    path.write_text(json.dumps({"model": "mock", "source_key": source, "scores_gz": base64.b64encode(gzip.compress(json.dumps(scores).encode())).decode()}), encoding="utf-8")


def run_cells(path, config, source_root, phase=""):
    """Thực thi các ô như Kaggle; %%writefile được ghi vào source_root thay cho /tmp/cc27_src."""
    space = {"__name__": "__main__", "display": print}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        if code.startswith("%%writefile "):
            head, body = code.split("\n", 1)
            Path(head.split(" ", 1)[1].replace(REMOTE, source_root.as_posix())).write_text(body + "\n", encoding="utf-8")
            continue
        exec(compile(code.replace(REMOTE, source_root.as_posix()), path.name, "exec"), space)
        if code.startswith("# CHỈ ĐỔI CHỮ CÁI"):
            space["PHIEN"] = phase
        if "CONFIG = dict(" in code:
            space["CONFIG"].update(config)
        last = code.splitlines()[-1]
        if last.endswith("_table(work)"):  # Jupyter tự hiện giá trị của dòng cuối
            print(eval(last, space))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("name")
    parser.add_argument("notebooks", nargs="*")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--phase", default="", help="PHIEN của notebook 08; để trống: CONFIG mặc định")
    parser.add_argument("--drop", action="append", default=[])
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    root = Path(args.root).resolve()
    run_dir, models = root / args.name, json.loads((root / "models.json").read_text(encoding="utf-8"))
    config = overrides(models)
    for item in args.set:
        key, value = item.split("=", 1)
        config[key.split(".")[0]][key.split(".")[1]] = json.loads(value)
    for number in args.notebooks or sorted(INPUTS):
        path, = (REPO / "notebooks").glob(f"{number}_*.ipynb")
        inputs, work = run_dir / "input" / number, run_dir / "output" / number
        shutil.rmtree(inputs, ignore_errors=True)
        dropped = {d.split("=")[1] for d in args.drop if d.split("=")[0] == number}
        for source in INPUTS[number]:
            folder = root / "data" if source == "data" else run_dir / "output" / source
            if source not in dropped and folder.is_dir():
                link_tree(folder, inputs / f"nb-{source}")
        for item in args.input:
            if item.split("=", 1)[0] == number:
                link_tree(Path(item.split("=", 1)[1]), inputs / f"extra-{len(list(inputs.iterdir()))}")
        if number == "00":
            identity_translation(inputs / "old-cache", root / "data", models["nllb13"])
        for key, lang in (("MT2_FILE", "ar"), ("MT2_DE_FILE", "de")):
            if number == "08" and key not in config["08"]:
                second_translation(run_dir / f"claims_{lang}_mt2.json", root / "data", lang)
                config["08"][key] = str(run_dir / f"claims_{lang}_mt2.json")
        if number == "08" and (config["08"].get("RUN_T2_Q9") or config["08"].get("RUN_FINAL") or args.phase in ("A", "D", "E", "F")) and "T2_Q9_FILE" not in config["08"]:
            ready_scores(run_dir / "t2_q9.json", root / "data", config["08"].pop("T2_Q9_MOCK_DOCS", 10**9))
            config["08"]["T2_Q9_FILE"] = str(run_dir / "t2_q9.json")
        print(f"\n######## {path.name} ########")
        for name in [m for m in sys.modules if m.startswith("climatecheck")]:
            del sys.modules[name]
        with tempfile.TemporaryDirectory(prefix="cc27-src-") as source_root:
            before = list(sys.path)
            run_cells(path, config[number] | {"INPUT_ROOT": str(inputs), "WORK_DIR": str(work)}, Path(source_root), args.phase)
            sys.path[:] = before
    print("\nMOCK ĐẠT")


if __name__ == "__main__":
    main()
