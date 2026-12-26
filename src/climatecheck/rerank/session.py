"""Notebook 08: kiểm tra Input trước khi cài thư viện, và tóm tắt kết luận sau khi chạy. Chỉ dùng thư viện chuẩn."""
import json
from pathlib import Path

E4_BRANCHES = {"01": ["bm25_prf", "splade"], "02": ["jina_en", "jina_orig", "qwen_en", "qwen_orig"], "03": ["graph_ppr"], "04": ["colbertv2"],
               "05": ["decomposition", "hyde", "hyde_bm25", "multi_query"]}
MT2_OOF = {"T1 ar": .4179, "T1 de": .4334, "T2 ar": .5300, "T2 de": .5416}  # mốc mt2 trên E4, trùng nhau ở v5.3.1, v5.5.0 và v5.6.0


def preflight(config):
    """Notebook 08: xem đủ Input chưa trước khi cài thư viện, và liệt kê mọi thứ thiếu trong một lần báo."""
    root, pool = Path(config.get("INPUT_ROOT", "/kaggle/input")), config["POOL_EXPERIMENT"]
    combo = config.get("COMBO_BASE") or config.get("RUN_FINAL") == "mlft_combo"
    problems = []

    def need(source, patterns, single=True):
        found = {p: sorted(root.rglob(p)) for p in patterns}
        missing, double = [p for p, f in found.items() if not f], [p for p, f in found.items() if single and len(f) > 1]
        print(f"{'THIẾU' if missing else 'TRÙNG' if double else 'OK':<6}{source}")
        if missing:
            problems.append(f"Chưa gắn {source} (không thấy {', '.join(missing)})")
        elif double:
            problems.append(f"{source} bị gắn hai bản, bỏ bớt một: {[str(p) for p in found[double[0]]]}")

    need("output notebook 00", ["shared_manifest.json"])
    if pool == "E4":  # pool khác: stage checks đọc danh sách nhánh từ chính tệp pool
        for number, names in E4_BRANCHES.items():
            need(f"output notebook {number}", [f"branches/{n}.parquet" for n in names])
    need(f"output notebook {'07' if pool.startswith('E5') else '06'}", [f"pools/{pool}.parquet"])
    if not config.get("ALLOW_COLD_START"):
        caches = [p for p in root.rglob("cc27-cache") if p.is_dir()]
        print(f"{'OK' if caches else 'THIẾU':<6}output notebook 08 của lượt trước")
        if not caches:
            problems.append("Chưa gắn output notebook 08 của lượt trước (không thấy thư mục cc27-cache)")
        elif combo:
            folds = {p.stem.rsplit("fold", 1)[1] for c in caches for p in c.rglob("qwenft-*-fold*.pt")}
            print(f"{'OK' if len(folds) == 5 else 'THIẾU':<6}trọng số LoRA của qwenft: {len(folds)}/5 fold")
            if len(folds) < 5:
                problems.append("Cache thiếu trọng số LoRA, học lại có thể mất tới 11 giờ. Gắn thêm output 08 của lượt V44 v5.0.0")
    if combo:
        need("vector jina (output notebook 02 hoặc Dataset vector)", ["jina/vectors.json", "jina/0.npy"], single=False)
    if problems:
        raise RuntimeError("Input chưa đủ, sửa rồi chạy lại:\n- " + "\n- ".join(problems))


def verdict(work):
    """Notebook 08: mốc mt2 có khớp các lượt trước không, và các dòng quy tắc đã in trong log."""
    found = sorted((Path(work) / "submissions").glob("manifest-*.json"), key=lambda p: p.stat().st_mtime)
    if not found:
        return
    mt2 = json.loads(found[-1].read_text(encoding="utf-8"))["experiments"].get("mt2")
    if mt2 and "-E4-" in found[-1].name:
        got = {f"T1 {k}": v["mean"] for k, v in mt2["t1_oof_A"].items() if v} | {f"T2 {k}": v["macro_f1"] for k, v in mt2["t2_oof_e2e"].items() if v}
        same = all(abs(got.get(k, 0) - v) <= .002 for k, v in MT2_OOF.items())
        print("MỐC mt2:", "KHỚP các lượt trước" if same else "LỆCH các lượt trước, có thể gắn sai Input: KHÔNG dùng kết quả này",
              {k: round(v, 4) for k, v in got.items()})
    log = Path(work) / "logs" / "rerank-run.log"
    for line in log.read_text(encoding="utf-8").splitlines() if log.is_file() else ():
        if line.startswith("QUY TẮC "):
            print(line)
