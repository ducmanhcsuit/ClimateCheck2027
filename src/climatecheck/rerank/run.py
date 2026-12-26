"""Notebook 08 · Rerank, Verify, Submit: chấm điểm, xếp hạng và gán nhãn trên một pool của notebook 06/07.

Các stage là phần xếp hạng và gán nhãn của V4.4.1, chạy lần lượt trong cùng một không gian tên (như V4) để giữ nguyên chữ ký
cache. Khác V4.4.1 ở ba điểm: pool đọc từ POOL_EXPERIMENT, điểm của phần mở rộng được lưu theo từng cặp, và các thí
nghiệm "_br" cho ranker thấy hạng và điểm của các nhánh truy hồi mới (stage branches); "no_*" là "_br" bỏ một họ nhánh; "mt2" là
"_br" thêm feature tính từ bản dịch thứ hai của claim Ả Rập, "mt2_full" thêm cả reranker và NLI trên bản dịch đó, "mt2_de" dùng thêm bản dịch thứ hai của claim Đức (stage mt2); "t2_strong" giữ thứ hạng của "mt2", đổi LLM gán nhãn Task 2 (stage task2)."""
import json
import os
import sys
import time
from pathlib import Path

STAGES = ("config", "checks", "imports", "data", "views", "retrieval", "pool", "branches", "scorers", "finetune", "mt2", "features", "twopass", "experiments", "task2", "export")
DATA_FILES = ("claims_ar_mt2.json", "claims_de_mt2.json", "t2_q9.json")  # tệp dữ liệu đi kèm mã, nằm trong rerank/data


def apply_overrides(space, given):
    """Ghi đè hằng số của stage config bằng CONFIG của notebook, giữ kiểu Path và tuple của giá trị mặc định."""
    known = {name for name in space if name.isupper()}
    unknown = sorted(set(given) - known)
    if unknown:
        raise KeyError(f"CONFIG có khóa không hợp lệ: {unknown}. Các khóa dùng được: {sorted(known)}")
    for name, value in given.items():
        default = space[name]
        space[name] = Path(value) if isinstance(default, Path) else tuple(value) if isinstance(default, tuple) else value


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    folder, config = Path(__file__).parent / "stages", os.environ.get("CC27_CONFIG")
    seconds = {}
    space = {"__name__": "climatecheck_rerank", "RUN_START": time.time(), "STAGE_SECONDS": seconds, "DATA_DIR": Path(__file__).parent / "data"}
    for stage in STAGES:
        print(f"\n=== {stage} ===", flush=True)
        started = time.perf_counter()
        try:
            exec(compile((folder / f"{stage}.py").read_text(encoding="utf-8"), str(folder / f"{stage}.py"), "exec"), space)
        except Exception as exc:
            if type(exc).__name__ == "BudgetExceeded":
                print(f"[ngân sách] {exc}", flush=True)
                sys.exit(3)
            raise
        if stage == "config" and config:
            apply_overrides(space, json.loads(Path(config).read_text(encoding="utf-8")))
        seconds[stage] = round(time.perf_counter() - started, 1)
        print(f"[thời gian] {stage}: {seconds[stage]}s", flush=True)


if __name__ == "__main__":
    main()
