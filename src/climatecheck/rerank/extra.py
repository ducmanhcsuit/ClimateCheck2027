"""Chạy pipeline của notebook 08 kèm các stage của một thí nghiệm riêng (notebook 09, 10). Không sửa stage nào của notebook 08."""
import json
import os
import sys
import time
from pathlib import Path

from .run import apply_overrides


def main(stages):
    """Như run.main, nhưng CONFIG của notebook được áp sau stage config cuối cùng, để ghi đè được cả hằng số của thí nghiệm."""
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    folder, config, seconds = Path(__file__).parent / "stages", os.environ.get("CC27_CONFIG"), {}
    space = {"__name__": "climatecheck_rerank", "RUN_START": time.time(), "STAGE_SECONDS": seconds, "DATA_DIR": Path(__file__).parent / "data"}
    last_config = [s for s in stages if s.endswith("config")][-1]
    for stage in stages:
        print(f"\n=== {stage} ===", flush=True)
        started = time.perf_counter()
        try:
            exec(compile((folder / f"{stage}.py").read_text(encoding="utf-8"), str(folder / f"{stage}.py"), "exec"), space)
        except Exception as exc:
            if type(exc).__name__ == "BudgetExceeded":
                print(f"[ngân sách] {exc}", flush=True)
                sys.exit(3)
            raise
        if stage == last_config and config:
            apply_overrides(space, json.loads(Path(config).read_text(encoding="utf-8")))
        seconds[stage] = round(time.perf_counter() - started, 1)
        print(f"[thời gian] {stage}: {seconds[stage]}s", flush=True)


MLFT_OOF = {"T1 ar": .4227, "T1 de": .4602, "T2 ar": .5328, "T2 de": .5497}  # mlft trên E4, trùng nhau ở phiên A (v5.9.0) và phiên D (v5.10.0)


def conclusion(work):
    """Ô kết quả của notebook 09 và 10: hai mốc mt2 và mlft có khớp các lượt trước không, rồi các dòng quy tắc của lượt này."""
    from .session import verdict
    verdict(work)
    found = sorted((Path(work) / "submissions").glob("manifest-*.json"), key=lambda p: p.stat().st_mtime)
    if found:
        mlft = json.loads(found[-1].read_text(encoding="utf-8"))["experiments"]["mlft"]
        got = {f"T1 {k}": v["mean"] for k, v in mlft["t1_oof_A"].items()} | {f"T2 {k}": v["macro_f1"] for k, v in mlft["t2_oof_e2e"].items()}
        print("MỐC mlft:", "KHỚP các lượt trước" if all(abs(got[k] - v) <= .002 for k, v in MLFT_OOF.items())
              else "LỆCH các lượt trước, có thể gắn sai Input: KHÔNG dùng kết quả này", {k: round(v, 4) for k, v in got.items()})
    for log in sorted((Path(work) / "logs").glob("rerank-run_*.log")):
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.startswith("QUY TẮC "):
                print(line)
