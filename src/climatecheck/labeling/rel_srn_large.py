"""Notebook 27 · srn27: xác suất S/R/NEI của Qwen3.6-27B cho top 15 của mọi claim train, làm feature Task 1.

Đăng ký trước: PROGRESS.md, 2026-12-30 (V39). Mô hình và prompt đúng như q27c (notebook 17); chỉ chấm các cặp q27c chưa có. Hết giờ thì chạy tiếp ở phiên sau."""
import json
from pathlib import Path

from ..common.settings import BudgetExceeded, file_hash, load_settings, run_main, write_json
from .rel_llm_large import check_machine, load, one_input, resume
from .t2_llm_large import LENGTH, LLAMA, MODELS, Server, build_server, model_file, score

VERSION, NAME = "v5.29.0", "srn27.jsonl"


def main():
    cfg = load_settings(TEMP_DIR="/tmp/cc27_llm", PORT=8127, WORKERS=4, LIMIT=0, LLAMA_SERVER="", MAIN_MODEL="q27", REQUIRE_CHECK=True, TOP_DOCS=15)
    folder = cfg.WORK_DIR / "labeling"
    folder.mkdir(parents=True, exist_ok=True)
    Path(cfg.TEMP_DIR).mkdir(parents=True, exist_ok=True)
    data = load(cfg)
    stored = {tuple(r["pair"]): r for r in map(json.loads, one_input(cfg, "q27c.jsonl", "output notebook 17").read_text(encoding="utf-8").splitlines())}
    order = data.meta["order"]["train"][:cfg.LIMIT or None]  # LIMIT > 0 chỉ để thử mã: số claim
    wanted = [(lang, q, d) for q in order for lang in ("ar", "de") for d in data.lists[lang, q][:cfg.TOP_DOCS] if (lang, q, d) not in stored]
    rows = resume(cfg, folder, NAME, set(wanted))
    todo = [p for p in wanted if p not in rows]
    print(f"Top {cfg.TOP_DOCS} của {len(order)} claim train, hai ngôn ngữ: cần {len(wanted):,} cặp chưa có trong q27c, còn {len(todo):,}", flush=True)
    path, check, stopped = folder / NAME, None, ""
    if todo:
        with Server(cfg, build_server(cfg), model_file(cfg, cfg.MAIN_MODEL), folder / "server_q27.log") as server:
            check = check_machine(cfg, server, data, stored, folder)
            try:
                score(cfg, server, todo, data, path, "S/R/NEI top 15")
            except BudgetExceeded as exc:  # giữ phần đã chấm và vẫn ghi manifest
                stopped = str(exc)
    rows = {tuple(r["pair"]): r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    if set(rows) - set(wanted):
        raise RuntimeError("Có cặp ngoài danh sách")
    missing = sum(r["found"] < 3 for r in rows.values())
    ok = missing <= .01 * len(rows)
    done = [q for q in order if all(p in rows or p in stored for lang in ("ar", "de") for p in ((lang, q, d) for d in data.lists[lang, q][:cfg.TOP_DOCS]))]
    print(f"HỢP LỆ (đáp án): {'ĐẠT' if ok else 'KHÔNG ĐẠT'}: thiếu A/B/C ở {missing}/{len(rows)} cặp", flush=True)
    write_json(folder / "manifest_srn27.json", {
        "run_id": cfg.RUN_ID, "version": VERSION, "shared_key": data.shared.key, "model": MODELS.get(cfg.MAIN_MODEL), "llama_cpp": LLAMA, "length": LENGTH, "top_docs": cfg.TOP_DOCS,
        "limit": cfg.LIMIT, "pairs_file": {"sha256": data.pairs_sha256}, "machine_check": check, "answers_ok": ok, "missing_answers": missing, "scored": len(rows), "wanted": len(wanted),
        "complete": len(rows) == len(wanted), "claims_done": done, "stopped": stopped, "sha256": {NAME: file_hash(path)}})
    print(f"XONG: {len(rows):,}/{len(wanted):,} cặp, đủ {len(done)}/{len(order)} claim{'; hết giờ, gắn output làm Input để chạy tiếp' if stopped else ''}", flush=True)


if __name__ == "__main__":
    run_main(main)
