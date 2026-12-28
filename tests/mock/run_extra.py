"""Chạy notebook 09 (llm_rel) và 10 (mt2_br) trên dữ liệu mock, dùng output 00-07 và cache 08 của các lượt mock có sẵn.

    py -3.14 tests/mock/run_extra.py <root mock> <tên lượt> <gate|rel|br|seed|ml|ablate|fullseed|source|fac|neg|open|t2> [--base v510D] [--cache v510D]
  gate: cổng không đạt thì phải dừng sạch · rel: ép qua cổng (REL_REQUIRE_GATE=False) để chạy hết · br: mt2_br · seed: mlft_seed · ml: ml_only · ablate: bỏ từng nhóm · fullseed: mlft_full với seed khác
  source: bỏ từng nguồn truy hồi, chỉ cần output 00 và bảng feature của 08 · fac: giai thừa bốn họ cross-encoder, cùng đầu vào · neg: mlft_neg · open: open_mt · t2: final_t2"""
import argparse
import base64
import gzip
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from run_notebooks import NO_LORA, REPO, link_tree, overrides, ready_scores, second_translation


def gate_pairs(path, data, per_lang=8):
    """Mỗi claim train: một abstract S/R và một abstract chưa có nhãn."""
    corpus = next(p for p in sorted(data.rglob("*.parquet")) if "claims" not in p.parts)
    ids, rows = sorted(int(x) for x in pd.read_parquet(corpus, columns=["abstract_id"])["abstract_id"]), []
    for lang in ("ar", "de"):
        frame = pd.read_parquet(data / "claims" / lang / "train" / "train.parquet")
        frame = frame[frame["annotation"].isin(["Supports", "Refutes"])]
        for q, group in list(frame.groupby("claim_id"))[:per_lang]:
            seen = set(map(int, group["abstract_id"]))
            rows += [[lang, q, int(group["abstract_id"].iloc[0]), 1], [lang, q, next(i for i in ids if i not in seen), 0]]
    path.write_text(json.dumps(rows), encoding="utf-8")


def new_scores(ready, folder):
    """q27c.jsonl và dlft.jsonl: xác suất q9c của mock trộn với nhiễu riêng của từng tệp."""
    scores = json.loads(gzip.decompress(base64.b64decode(json.loads(ready.read_text(encoding="utf-8"))["scores_gz"])))
    folder.mkdir(parents=True)
    for seed, (name, keep) in enumerate((("q27c", .9), ("dlft", .5))):
        rng = np.random.default_rng(seed + 1)
        rows = [([lang, q, int(d)], keep * np.asarray(p) + (1 - keep) * rng.dirichlet(np.ones(3)))
                for lang, by_claim in scores.items() for q, docs in by_claim.items() for d, p in docs.items()]
        (folder / f"{name}.jsonl").write_text("".join(json.dumps({"pair": k, "p": (p / p.sum()).tolist()}) + "\n" for k, p in rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("name")
    parser.add_argument("mode", choices=["gate", "rel", "br", "seed", "ml", "ablate", "fullseed", "source", "fac", "neg", "open", "t2"])
    parser.add_argument("--base", default="v510D")
    parser.add_argument("--cache", default="v510D")
    parser.add_argument("--set", action="append", default=[], help="ghi đè CONFIG: TÊN=<giá trị JSON>")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    root = Path(args.root).resolve()
    run_dir, models = root / args.name, json.loads((root / "models.json").read_text(encoding="utf-8"))
    inputs, work = run_dir / "input", run_dir / "output"
    inputs.mkdir(parents=True)  # báo lỗi nếu tên lượt đã dùng, không ghi đè
    source_only = args.mode in ("source", "fac")
    for n in ("00",) if source_only else ("00", "01", "02", "03", "04", "05", "06"):
        link_tree(root / args.base / "output" / n, inputs / f"nb-{n}")
    for part in ("v5_store", "submissions") if source_only else ("cc27-cache",):
        shutil.copytree(root / args.cache / "output/08" / part, inputs / "nb-08" / part)
    second_translation(run_dir / "mt2.json", root / "data", "ar")
    second_translation(run_dir / "mt2_de.json", root / "data", "de")
    common = {"INPUT_ROOT": str(inputs), "WORK_DIR": str(work), "MT2_FILE": str(run_dir / "mt2.json")}
    config = overrides(models)["08"] | common | {"MT2_DE_FILE": str(run_dir / "mt2_de.json")}
    if args.mode in ("gate", "rel"):
        gate_pairs(run_dir / "gate.json", root / "data")
        config |= {"REL_GATE_FILE": str(run_dir / "gate.json"), "REL_POOL": 10, "REL_REQUIRE_GATE": args.mode == "gate"} | ({"REL_GATE_MIN": 1.01} if args.mode == "gate" else {})
    if args.mode == "neg":  # pool mock chỉ có 40 ứng viên
        config |= {"NEG_WINDOWS": {"deep": [15, 40], "top": [0, 10]}}
    if args.mode == "open":  # bản dịch mở của mock: khác bản thứ hai (mt2) ở thứ tự từ
        files = {}
        for lang in ("ar", "de"):
            path = run_dir / f"open_{lang}.json"
            second_translation(path, root / "data", lang)
            found = json.loads(path.read_text(encoding="utf-8"))
            found["texts"] = [[q, " ".join(sorted(t.split()))] for q, t in found["texts"]]
            found["texts_key"] = hashlib.sha256(json.dumps(sorted(found["texts"]), sort_keys=True, default=str).encode()).hexdigest()
            path.write_text(json.dumps(found), encoding="utf-8")
            files[lang] = str(path)
        config |= {"OPEN_MT_FILES": files}
    if args.mode == "t2":  # điểm chấm sẵn của mock: q9c như phiên F; q27c và dlft nghiêng về nhãn thật ở mức khác nhau
        ready_scores(run_dir / "t2_q9.json", root / "data", 10**9)
        config |= {"T2_Q9_FILE": str(run_dir / "t2_q9.json"), "T2NEW_ANCHOR": {}}
        new_scores(run_dir / "t2_q9.json", inputs / "nb-17-18/labeling")
    if source_only:
        config = {k: v for k, v in config.items() if k in ("EXPECTED_CORPUS", "EXPECTED_TEST_PER_LANGUAGE", "PRIOR_KNN", "INPUT_ROOT", "WORK_DIR", "MT2_FILE", "MT2_DE_FILE")} | {"SOURCE_RUN_ID": ""}
    config |= {k: json.loads(v) for k, v in (item.split("=", 1) for item in args.set)}
    retrieval = common | NO_LORA | {"DEPTH": 60, "LOCAL_MODELS": models, "BLOCK": 1000, "SPLADE_TERMS": 40}
    path, = (REPO / "notebooks").glob({"br": "10_*.ipynb", "seed": "11_*.ipynb", "ml": "12_*.ipynb", "ablate": "13_*.ipynb", "fullseed": "14_*.ipynb", "source": "15_*.ipynb", "fac": "16_*.ipynb", "neg": "19_*.ipynb", "open": "20_*.ipynb", "t2": "21_*.ipynb"}.get(args.mode, "09_*.ipynb"))
    space = {"__name__": "__main__", "display": print}
    with tempfile.TemporaryDirectory(prefix="cc27-src-") as source:
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"]).replace("/tmp/cc27_src", Path(source).as_posix())
            if code.startswith("%%writefile "):
                head, body = code.split("\n", 1)
                Path(head.split(" ", 1)[1]).write_text("".join(cell["source"]).split("\n", 1)[1] + "\n", encoding="utf-8")
                continue
            exec(compile(code, path.name, "exec"), space)
            if "\nCONFIG = dict(" in code:
                space["CONFIG"].update(config)
            if "\nRETRIEVAL = dict(" in code:
                space["RETRIEVAL"].update(retrieval)
            if code.splitlines()[-1].endswith("_table(work)"):
                print(eval(code.splitlines()[-1], space))
    print("\nMOCK ĐẠT")


if __name__ == "__main__":
    main()
