"""Chạy notebook 09 (llm_rel) và 10 (mt2_br) trên dữ liệu mock, dùng output 00-07 và cache 08 của các lượt mock có sẵn.

    py -3.14 tests/mock/run_extra.py <root mock> <tên lượt> <gate|rel|br|seed|ml|ablate|fullseed|source|fac|neg|open|t2|rel27|final27|final28|dlrel> [--base v510D] [--cache v510D]
  gate: cổng không đạt thì phải dừng sạch · rel: ép qua cổng (REL_REQUIRE_GATE=False) để chạy hết · br: mt2_br · seed: mlft_seed · ml: ml_only · ablate: bỏ từng nhóm · fullseed: mlft_full với seed khác
  source: bỏ từng nguồn truy hồi, chỉ cần output 00 và bảng feature của 08 · fac: giai thừa bốn họ cross-encoder, cùng đầu vào · neg: mlft_neg · open: open_mt · t2: final_t2
  rel27: notebook 22, lượt một; thêm --scores <lượt một> [--quality 1|0] để chạy lượt hai với điểm giả của notebook 23
  final27: notebook 24, cần --scores <lượt hai đã ĐẠT> · final28: notebook 28 (CPU), như final27, nhưng --cache là một lượt final27 (gắn cả cache, bảng feature và submissions)"""
import argparse
import base64
import gzip
import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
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


def rel27_scores(pairs_path, inputs, data, quality):
    """Output giả của notebook 23: điểm 0-9 của mọi cặp trong danh sách, trộn nhãn thật với nhiễu theo `quality`."""
    blend = {}  # nạp thẳng tệp nguồn: import climatecheck ở đây sẽ che bản mà notebook tự ghi ra
    exec((REPO / "src/climatecheck/labeling/rel_blend.py").read_text(encoding="utf-8"), blend)
    meta, lists = blend["read_pairs"](pairs_path)
    (inputs / "nb-22").mkdir()
    shutil.copy(pairs_path, inputs / "nb-22")
    gold = set()
    for lang in ("ar", "de"):
        frame = pd.read_parquet(data / "claims" / lang / "train" / "train.parquet")
        gold |= {(lang, q, int(d)) for q, d, a in zip(frame["claim_id"], frame["abstract_id"], frame["annotation"]) if a in ("Supports", "Refutes")}
    rng, sha = np.random.default_rng(5), lambda b: hashlib.sha256(b).hexdigest()
    for part, keys in (("A", sorted(lists)[::2]), ("B", sorted(lists)[1::2])):
        folder = inputs / f"nb-23{part}/labeling"
        folder.mkdir(parents=True)
        body = "".join(json.dumps({"pair": [*k, d], "score": quality * 6 * ((*k, d) in gold) + 3 * rng.random(), "mass": 1.}) + "\n" for k in keys for d in lists[k])
        (folder / "rel27.jsonl").write_bytes(body.encode())
        (folder / "manifest_rel27.json").write_text(json.dumps({
            "part": part, "shared_key": meta["shared_key"], "pairs_file": {"sha256": sha(pairs_path.read_bytes())}, "sha256": {"rel27.jsonl": sha(body.encode())},
            "model": "mock", "llama_cpp": "mock", "length": 1024, "system": "", "prompt": "", "complete": True, "answers_ok": True, "machine_check": {"passed": True}}), encoding="utf-8")


def dlrel_scores(pairs_path, inputs, data, quality):
    """Output giả của notebook 25, trên cùng danh sách; nhiễu độc lập với điểm rel27 giả."""
    blend = {}
    exec((REPO / "src/climatecheck/labeling/rel_blend.py").read_text(encoding="utf-8"), blend)
    meta, lists = blend["read_pairs"](pairs_path)
    gold = set()
    for lang in ("ar", "de"):
        frame = pd.read_parquet(data / "claims" / lang / "train" / "train.parquet")
        gold |= {(lang, q, int(d)) for q, d, a in zip(frame["claim_id"], frame["abstract_id"], frame["annotation"]) if a in ("Supports", "Refutes")}
    rng, sha = np.random.default_rng(6), lambda b: hashlib.sha256(b).hexdigest()
    folder = inputs / "nb-25/labeling"
    folder.mkdir(parents=True)
    body = "".join(json.dumps({"pair": [*k, d], "score": quality * 4 * ((*k, d) in gold) + rng.normal()}) + "\n" for k in sorted(lists) for d in lists[k]).encode()
    (folder / "dlrel.jsonl").write_bytes(body)
    (folder / "manifest_dlrel.json").write_text(json.dumps({"shared_key": meta["shared_key"], "pairs_file": {"sha256": sha(pairs_path.read_bytes())}, "valid": True, "complete": True,
                                                            "sha256": {"dlrel.jsonl": sha(body)}}), encoding="utf-8")


def final27_inputs(ranking, inputs, submission):
    """rel27_ranking.json, và q27c_rel27.jsonl gồm các cặp test của danh sách nằm ngoài top 10 của final_full (`submission`): chúng bị rút khỏi q27c.jsonl."""
    blend = {}
    exec((REPO / "src/climatecheck/labeling/rel_blend.py").read_text(encoding="utf-8"), blend)
    (inputs / "nb-22").mkdir()
    shutil.copy(ranking, inputs / "nb-22")
    _, lists = blend["read_pairs"](ranking)
    with zipfile.ZipFile(submission) as z:
        top = {(lang, r.claim_id, int(r.abstract_id)) for lang in ("ar", "de") for r in pd.read_csv(z.open(f"predictions_{lang}.csv")).itertuples()}
    test = {q for _, q, _ in top}
    moved = {(*k, d) for k, docs in lists.items() if k[1] in test for d in docs} - top
    path = inputs / "nb-17-18/labeling/q27c.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    folder = inputs / "nb-23B/labeling"
    folder.mkdir(parents=True)
    write = lambda p, keep: p.write_text("".join(json.dumps(r) + "\n" for r in rows if (tuple(r["pair"]) in moved) == keep), encoding="utf-8")  # noqa: E731
    write(path, False)
    write(folder / "q27c_rel27.jsonl", True)
    print(f"q27c_rel27 của mock: {len(moved)} cặp")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("name")
    parser.add_argument("mode", choices=["gate", "rel", "br", "seed", "ml", "ablate", "fullseed", "source", "fac", "neg", "open", "t2", "rel27", "final27", "final28", "dlrel"])
    parser.add_argument("--base", default="v510D")
    parser.add_argument("--cache", default="v510D")
    parser.add_argument("--scores", help="rel27: tên lượt một, để tạo điểm giả của notebook 23")
    parser.add_argument("--same", default="x523_t2_cpu2", help="final27: lượt t2 cùng dữ liệu, để biết top 10 test của final_full")
    parser.add_argument("--quality", type=float, default=1, help="rel27: 1 là điểm bám nhãn thật, 0 là nhiễu")
    parser.add_argument("--quality2", type=float, default=1, help="dlrel: như --quality, cho điểm giả của notebook 25")
    parser.add_argument("--set", action="append", default=[], help="ghi đè CONFIG: TÊN=<giá trị JSON>")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    root = Path(args.root).resolve()
    run_dir, models = root / args.name, json.loads((root / "models.json").read_text(encoding="utf-8"))
    inputs, work = run_dir / "input", run_dir / "output"
    inputs.mkdir(parents=True)  # báo lỗi nếu tên lượt đã dùng, không ghi đè
    source_only = args.mode in ("source", "fac", "rel27", "dlrel")
    for n in ("00",) if source_only else ("00", "01", "02", "03", "04", "05", "06"):
        link_tree(root / args.base / "output" / n, inputs / f"nb-{n}")
    for part in ("v5_store", "submissions") if source_only else ("cc27-cache", "v5_store", "submissions") if args.mode == "final28" else ("cc27-cache",):
        shutil.copytree(root / args.cache / ("output" if args.mode == "final28" else "output/08") / part, inputs / "nb-08" / part)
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
    if args.mode in ("t2", "final27", "final28"):  # điểm chấm sẵn của mock: q9c như phiên F; q27c và dlft nghiêng về nhãn thật ở mức khác nhau
        ready_scores(run_dir / "t2_q9.json", root / "data", 10**9)
        config |= {"T2_Q9_FILE": str(run_dir / "t2_q9.json"), "T2NEW_ANCHOR": {}}
        new_scores(run_dir / "t2_q9.json", inputs / "nb-17-18/labeling")
    if source_only:
        config = {k: v for k, v in config.items() if k in ("EXPECTED_CORPUS", "EXPECTED_TEST_PER_LANGUAGE", "PRIOR_KNN", "INPUT_ROOT", "WORK_DIR", "MT2_FILE", "MT2_DE_FILE")} | {"SOURCE_RUN_ID": ""}
    if args.mode in ("final27", "final28"):  # thứ hạng đã chọn; một số cặp test chỉ có trong q27c_rel27.jsonl
        final27_inputs(root / args.scores / "output/submissions/rel27_ranking.json", inputs, root / args.same / "output/submissions/exp_E4_final_full.zip")
    elif args.scores:
        rel27_scores(root / args.scores / "output/submissions/rel27_pairs.json", inputs, root / "data", args.quality)
    if args.mode == "dlrel":
        dlrel_scores(root / args.scores / "output/submissions/rel27_pairs.json", inputs, root / "data", args.quality2)
    config |= {k: json.loads(v) for k, v in (item.split("=", 1) for item in args.set)}
    retrieval = common | NO_LORA | {"DEPTH": 60, "LOCAL_MODELS": models, "BLOCK": 1000, "SPLADE_TERMS": 40}
    path, = (REPO / "notebooks").glob({"br": "10_*.ipynb", "seed": "11_*.ipynb", "ml": "12_*.ipynb", "ablate": "13_*.ipynb", "fullseed": "14_*.ipynb", "source": "15_*.ipynb", "fac": "16_*.ipynb", "neg": "19_*.ipynb", "open": "20_*.ipynb", "t2": "21_*.ipynb", "rel27": "22_*.ipynb", "final27": "24_*.ipynb", "final28": "28_*.ipynb", "dlrel": "26_*.ipynb"}.get(args.mode, "09_*.ipynb"))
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
