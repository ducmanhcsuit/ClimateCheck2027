"""Notebook 34 · gm31: Gemma 4 31B (GGUF Q4_K_M, llama.cpp) chấm mức bằng chứng 0-9 cho top 20 tiếng Đức, cùng prompt và cùng danh sách với rel27.

Đăng ký trước: PROGRESS.md, 2027-01-02 (V51). Chỉ đọc claim tiếng Đức. Hai nửa chạy song song; 40 cặp đầu chấm ở cả hai nửa để so máy."""
import json
import math
import subprocess
from pathlib import Path

from ..common.settings import file_hash, load_settings, run_main, write_json
from .rel_llm_large import LOW_MASS, LOW_MASS_SHARE, REL_PROMPT, REL_SYSTEM, Evidence, load, resume
from .t2_llm_large import CHECK_PAIRS, LENGTH, LLAMA, MODELS, SLOT_TOKENS, Server, build_server, model_file, score

VERSION, NAME, LANGUAGE = "v5.45.0", "gm31", "de"
MODELS["g31"] = ("unsloth/gemma-4-31B-it-GGUF", "c1ac76e99d5513b141e8adde7288b85c3f9c32ec", "gemma-4-31B-it-Q4_K_M.gguf",
                 "38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84")
BOS, NO_THOUGHT, CHECK_LOW = "<bos>", "<|channel>thought\n<channel|>", 2  # kênh suy nghĩ rỗng: khuôn gốc của bản 31B chèn khi tắt suy nghĩ


class FullWindow(Server):
    """Như Server, thêm --swa-full để phần đầu prompt dùng lại được giữa các abstract (Gemma dùng attention cửa sổ trượt)."""

    def __init__(self, cfg, binary, model, log):
        self.port, self.log, self.path = cfg.PORT, log.open("w", encoding="utf-8"), log
        self.process = subprocess.Popen([binary, "-m", str(model), "--host", "127.0.0.1", "--port", str(self.port), "-ngl", "99", "-c", str(SLOT_TOKENS * cfg.WORKERS),
                                         "-np", str(cfg.WORKERS), "--cache-ram", "0", "--ctx-checkpoints", "0", "--swa-full", "--jinja"], stdout=self.log, stderr=subprocess.STDOUT)


class GemmaEvidence(Evidence):
    """Prompt 0-9 của rel27, bảo đảm có đúng một <bos> ở đầu (llama-server bỏ nó khi dựng khuôn) và có hoặc không có kênh suy nghĩ rỗng ở cuối."""

    def __init__(self, server, no_thought=True):
        super().__init__(server)
        self.end = NO_THOUGHT if no_thought else ""
        if len(self.tokens(BOS)) != 1:
            raise RuntimeError(f"{BOS} phải là một token: {self.tokens(BOS)}")

    def prompt(self, key, pairs):
        head, tail = super().prompt(key, pairs)
        return BOS + head.removeprefix(BOS), tail.removesuffix(NO_THOUGHT) + self.end

    def rate(self, head, tail, doc, room):
        try:
            return super().rate(head, tail, doc, room)
        except RuntimeError as e:
            if "Không có chữ số" not in str(e):
                raise
            return {"score": 4.5, "mass": 0., "p": [.1] * 10}  # tính là cặp thiếu chữ số, để bước kiểm 40 cặp chung quyết định


def read(path):
    return {tuple(r["pair"]): r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def low_mass(rows):
    return sum(r["mass"] < LOW_MASS for r in rows.values())


def main():
    cfg = load_settings(TEMP_DIR="/tmp/cc27_llm", PORT=8127, WORKERS=4, LIMIT=0, LLAMA_SERVER="", MAIN_MODEL="g31", PART="")
    if cfg.PART not in ("", "A", "B"):
        raise ValueError('PART phải là "", "A" hoặc "B".')
    folder = cfg.WORK_DIR / "labeling"
    folder.mkdir(parents=True, exist_ok=True)
    Path(cfg.TEMP_DIR).mkdir(parents=True, exist_ok=True)
    data = load(cfg)
    claims = [q for s in ("train", "test") for q in data.meta["order"][s][:cfg.LIMIT or None]]  # LIMIT > 0 chỉ để thử mã: số claim mỗi tập
    half = math.ceil(len(claims) / 2)
    mine = {"": claims, "A": claims[:half], "B": claims[half:]}[cfg.PART]
    pairs_of = lambda ids: [(LANGUAGE, q, d) for q in ids for d in data.lists[LANGUAGE, q]]  # noqa: E731
    wanted, common = pairs_of(mine), pairs_of(claims)[:CHECK_PAIRS]
    path, check = folder / f"{NAME}.jsonl", folder / f"{NAME}_check.jsonl"
    rows = resume(cfg, folder, path.name, set(wanted))
    print(f"Phần {cfg.PART or 'đủ'}: {len(wanted):,} cặp DE của {len(mine)} claim, còn {len(wanted) - len(rows):,}", flush=True)
    with FullWindow(cfg, build_server(cfg), model_file(cfg, cfg.MAIN_MODEL), folder / f"server_{NAME}.log") as server:
        for no_thought in (True, False):  # khuôn gốc trước; token đầu không phải chữ số thì thử bỏ kênh suy nghĩ rỗng. Không nhìn nhãn.
            evidence = GemmaEvidence(server, no_thought)
            print("ĐẦU PROMPT:\n" + "<abstract>".join(evidence.prompt(common[0][:2], data)) + "|<hết>", flush=True)
            check.unlink(missing_ok=True)
            score(cfg, evidence, common, data, check, "40 cặp chung")
            first = read(check)
            print(f"40 cặp chung, kênh rỗng {no_thought}: điểm {[round(r['score'], 1) for r in first.values()]}, tổng xác suất chữ số thấp nhất {min(r['mass'] for r in first.values()):.3f}", flush=True)
            if low_mass(first) <= CHECK_LOW:
                break
        else:  # sai khuôn prompt thì dừng ngay, khỏi tốn giờ GPU
            raise RuntimeError(f"Token đầu tiên không phải chữ số ở {low_mass(first)}/{len(first)} cặp chung.")
        todo = [p for p in wanted if p not in rows]
        if todo:
            score(cfg, evidence, todo, data, path, f"{NAME} {cfg.PART}".strip())
            rows = read(path)
    low = low_mass(rows)
    ok, done = low <= LOW_MASS_SHARE * len(rows), set(rows) == set(wanted)
    print(f"HỢP LỆ (đáp án): {'ĐẠT' if ok else 'KHÔNG ĐẠT'}: tổng xác suất chữ số dưới {LOW_MASS} ở {low}/{len(rows)} cặp", flush=True)
    write_json(folder / f"manifest_{NAME}.json", {
        "run_id": cfg.RUN_ID, "version": VERSION, "part": cfg.PART, "language": LANGUAGE, "shared_key": data.shared.key, "model": MODELS[cfg.MAIN_MODEL], "llama_cpp": LLAMA, "length": LENGTH,
        "limit": cfg.LIMIT, "system": REL_SYSTEM, "prompt": REL_PROMPT, "no_thought": no_thought, "pairs_file": {k: v for k, v in data.meta.items() if k != "order"} | {"sha256": data.pairs_sha256},
        "answers_ok": ok, "low_mass": low, "complete": done, "scored": len(rows), "sha256": {p.name: file_hash(p) for p in (path, check)}})
    print(f"XONG: {len(rows):,}/{len(wanted):,} cặp, phần {cfg.PART or 'đủ'}", flush=True)


if __name__ == "__main__":
    run_main(main)
