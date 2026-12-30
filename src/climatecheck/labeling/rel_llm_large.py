"""Notebook 23 · rel27: Qwen3.6-27B (GGUF Q4_K_M, llama.cpp) chấm mức bằng chứng 0-9 cho top 20 của thứ hạng mlft_full.

Đăng ký trước: PROGRESS.md, 2026-12-28 (V36). Kiểm máy bằng 40 cặp q27c, chấm 40% claim train, dừng nếu Δ T1 giữa kỳ ≤ 0, rồi mới chấm phần còn lại."""
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..common.settings import file_hash, find_inputs, load_settings, run_main, write_json
from ..common.shared import LABELS, LANGUAGES, load_shared
from .inputs import RERANK, limited, read_rows
from .rel_blend import delta, nested, read_pairs, show
from .t2_llm_large import CHECK_MEAN, CHECK_PAIRS, CHECK_SAME, LANG, LENGTH, LLAMA, MODELS, SLOT, TOP, Server, build_server, model_file, score

VERSION = "v5.25.1"
LOW_MASS, LOW_MASS_SHARE = .9, .01  # hợp lệ khi không quá 1% số cặp có tổng xác suất mười chữ số dưới 0,9
DIGITS = "0123456789"


def constants(path, *names):
    """Đọc hằng chuỗi của một stage mà không chạy stage đó."""
    found = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(path.read_text(encoding="utf-8")).body
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in names}
    return [found[n] for n in names]


REL_SYSTEM, REL_PROMPT = constants(RERANK / "stages/rel_gate.py", "REL_SYSTEM", "REL_PROMPT")  # nguyên văn prompt của cổng llm_rel


class Evidence:
    """Dùng một Server đang chạy với prompt 0-9 thay cho prompt S/R/N. Cùng giao diện với Server trong hàm score."""

    def __init__(self, server):
        self.post, self.tokens = server.post, server.tokens

    def prompt(self, key, pairs):
        claim = " ".join(pairs.claims[key].split()) + f"\nEnglish translation: {pairs.english[key]}"
        text = self.post("/apply-template", {"messages": [{"role": "system", "content": REL_SYSTEM}, {"role": "user", "content": REL_PROMPT.format(claim=claim, abstract=SLOT)}],
                                             "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        head, tail = text.split(SLOT)
        return head, tail

    def rate(self, head, tail, doc, room):
        if room < 64:
            raise ValueError("Claim quá dài, không còn chỗ cho abstract")
        r = self.post("/completion", {"prompt": head + self.tokens(doc)[:room] + tail, "n_predict": 1, "temperature": 0, "n_probs": TOP, "cache_prompt": True})
        found = {t["token"]: math.exp(t["logprob"]) for t in r["completion_probabilities"][0]["top_logprobs"] if t["token"] in tuple(DIGITS)}
        mass = sum(found.values())
        if not mass:
            raise RuntimeError(f"Không có chữ số nào trong top {TOP}: {r['completion_probabilities'][0]['top_logprobs'][:3]}")
        p = [found.get(d, 0.) / mass for d in DIGITS]  # chữ số ngoài top 60 có xác suất không đáng kể
        return {"score": sum(i * x for i, x in enumerate(p)), "mass": mass, "p": [round(x, 6) for x in p]}


def one_input(cfg, name, source):
    found = find_inputs(cfg, name)
    if len({file_hash(p) for p in found}) != 1:
        raise FileNotFoundError(f"Cần đúng một bản {name} ({source}) trong Input; tìm thấy: {[str(p) for p in found]}")
    return found[0]


def load(cfg):
    """Danh sách top 20, văn bản và nhãn. Dòng nhãn chỉ dùng ở điểm dừng giữa kỳ, không vào prompt."""
    shared, path = load_shared(cfg), one_input(cfg, "rel27_pairs.json", "output notebook 22")
    meta, lists = read_pairs(path)
    if meta["shared_key"] != shared.key or set(lists) != set(shared.keys):
        raise ValueError("rel27_pairs.json không được tạo từ output notebook 00 đang gắn.")
    if any(len(v) != meta["pool"] or len(set(v)) != len(v) for v in lists.values()):
        raise ValueError(f"Mỗi claim phải có đúng {meta['pool']} abstract khác nhau.")
    for split in ("train", "test"):
        if sorted(meta["order"][split]) != sorted({q for (_, q) in getattr(shared, split)}):
            raise ValueError(f"Thứ tự claim {split} không khớp dữ liệu.")
    english = {(lang, q): text for lang in LANGUAGES for q, text in json.loads((RERANK / f"data/claims_{lang}_mt2.json").read_text(encoding="utf-8"))["texts"]}
    if any(not english.get(k) for k in shared.keys):
        raise ValueError("Thiếu bản dịch Claude của một số claim.")
    ids = lambda key, wanted: {int(shared.doc_ids[i]) for i, label in shared.judgments[key].items() if (label in LABELS[:2]) == wanted}  # noqa: E731
    docs = {d: shared.documents[shared.row_of[d]] for d in {d for v in lists.values() for d in v}}
    return SimpleNamespace(meta=meta, lists=lists, claims=shared.claims, english=english, docs=docs, fold=shared.fold, shared=shared, pairs_sha256=file_hash(path),
                           relevant={k: ids(k, True) for k in shared.train}, nonrelevant={k: ids(k, False) for k in shared.train})


def check_machine(cfg, server, data, stored, folder):
    """Điều kiện hợp lệ đã đăng ký: 40 cặp của q27c chấm lại bằng prompt Task 2 phải cho lại điểm đã lưu."""
    path = folder / "q27c_check.jsonl"
    path.unlink(missing_ok=True)
    chosen = limited(sorted(stored), CHECK_PAIRS)
    data.docs |= {p[2]: data.shared.documents[data.shared.row_of[p[2]]] for p in chosen}
    score(cfg, server, chosen, data, path, "kiểm máy bằng q27c")
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    new, old = np.asarray([r["p"] for r in rows]), np.asarray([stored[tuple(r["pair"])]["p"] for r in rows])
    same, mean, worst = int((new.argmax(1) == old.argmax(1)).sum()), float(np.abs(new - old).mean()), float(np.abs(new - old).max())
    ok = len(rows) == len(chosen) and same >= CHECK_SAME and mean <= CHECK_MEAN
    print(f"HỢP LỆ (máy): {'ĐẠT' if ok else 'KHÔNG ĐẠT'}: cùng đáp án {same}/{len(rows)}, lệch trung bình {mean:.4f}, lệch lớn nhất {worst:.4f}", flush=True)
    if not ok and cfg.REQUIRE_CHECK:
        raise RuntimeError("Máy chấm khác lượt q27c: dừng theo đăng ký.")
    return {"passed": ok, "same_answer": same, "pairs": len(rows), "mean_abs": mean, "max_abs": worst}


def table(rows):
    """{(lang, claim_id): {abstract_id: điểm}}."""
    out = {}
    for (lang, q, doc), r in rows.items():
        out.setdefault((lang, q), {})[doc] = r["score"]
    return out


def interim(data, rows, claim_ids):
    """Δ T1 của rel27_mix (alpha lồng fold) trên các claim train đã chấm. Chỉ dùng để dừng, không dùng để nhận."""
    lists = {(l, q): data.lists[l, q] for q in claim_ids for l in LANGUAGES}
    found = nested(lists, table(rows), data.relevant, data.nonrelevant, data.fold)
    result = delta(found["mix"], found["base"])
    alone = delta(found["llm"], found["base"])
    go = result["delta"]["avg"] > 0
    print(f"MÔ TẢ giữa kỳ, chỉ xếp theo LLM so với mlft_full, CI 95%: {show(alone)}", flush=True)
    print(f"MÔ TẢ giữa kỳ, T1 TB theo alpha: {found['curve']}", flush=True)
    print(f"HỢP LỆ (điểm dừng giữa kỳ): {'CHẠY TIẾP' if go else 'DỪNG theo đăng ký'}: rel27_mix so với mlft_full trên {found['claims']} claim, alpha {found['alphas']}, CI 95%: {show(result)}", flush=True)
    return {"continue": go, "claims": found["claims"], "alphas": found["alphas"], "curve": found["curve"], "mix_vs_base": result, "llm_vs_base": alone}


def resume(cfg, folder, name, wanted):
    """Các dòng của phiên trước, ghi lại vào output của phiên này."""
    rows = {p: r for p, r in read_rows(cfg, name).items() if p in wanted}
    (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows.values()), encoding="utf-8")
    if rows:
        print(f"{name}: dùng lại {len(rows):,} cặp của phiên trước", flush=True)
    return rows


def main():
    cfg = load_settings(TEMP_DIR="/tmp/cc27_llm", PORT=8127, WORKERS=4, LIMIT=0, LLAMA_SERVER="", MAIN_MODEL="q27", INTERIM_SHARE=.4, REQUIRE_CHECK=True, PART="", SPLIT_SHARE=.65)
    if cfg.PART not in ("", "A", "B") or not cfg.INTERIM_SHARE <= cfg.SPLIT_SHARE < 1:
        raise ValueError("PART phải là \"\", \"A\" hoặc \"B\"; cần INTERIM_SHARE <= SPLIT_SHARE < 1.")
    folder = cfg.WORK_DIR / "labeling"
    folder.mkdir(parents=True, exist_ok=True)
    Path(cfg.TEMP_DIR).mkdir(parents=True, exist_ok=True)
    data = load(cfg)
    stored = {tuple(r["pair"]): r for r in map(json.loads, one_input(cfg, "q27c.jsonl", "output notebook 17").read_text(encoding="utf-8").splitlines())}
    train, test = (data.meta["order"][s][:cfg.LIMIT or None] for s in ("train", "test"))  # LIMIT > 0 chỉ để thử mã: số claim mỗi tập
    pairs_of = lambda ids: [(l, q, d) for q in ids for l in LANGUAGES for d in data.lists[l, q]]  # noqa: E731
    first = train[:math.ceil(cfg.INTERIM_SHARE * len(train))]
    cut = {"": len(train), "A": math.ceil(cfg.SPLIT_SHARE * len(train)), "B": math.ceil(cfg.SPLIT_SHARE * len(train))}[cfg.PART]
    # Hai phần không chồng nhau, chạy song song được. A: 65% claim train đầu, có điểm dừng giữa kỳ. B: train còn lại, test và nhãn S/R/N. "": tất cả.
    stages = [] if cfg.PART == "B" else [("40% train đầu", first), ("train tiếp theo", train[len(first):cut])]
    stages += [] if cfg.PART == "A" else [("train còn lại", train[cut:]), ("test", test)]
    wanted = {p for _, ids in stages for p in pairs_of(ids)}
    extra = [] if cfg.PART == "A" else [p for p in pairs_of(test) if p not in stored]  # nhãn S/R/N cho cặp test mới, để gán nhãn Task 2 sau khi xếp lại
    rows, labels = resume(cfg, folder, "rel27.jsonl", wanted), resume(cfg, folder, "q27c_rel27.jsonl", set(extra))
    print(f"Phần {cfg.PART or 'đủ'}, cần chấm: {len(wanted):,} cặp mức bằng chứng ({', '.join(f'{what}: {len(ids)} claim' for what, ids in stages)}; hai ngôn ngữ) và {len(extra):,} cặp test S/R/N; "
          f"còn {len(wanted) - len(rows):,} và {len(extra) - len(labels):,}", flush=True)
    path, halfway = folder / "rel27.jsonl", None
    binary = build_server(cfg)
    with Server(cfg, binary, model_file(cfg, cfg.MAIN_MODEL), folder / "server_q27.log") as server:
        check, evidence = check_machine(cfg, server, data, stored, folder), Evidence(server)
        print("ĐẦU PROMPT:\n" + "<abstract>".join(evidence.prompt((LANGUAGES[0], stages[0][1][0]), data)) + "|<hết>", flush=True)
        for what, ids in stages:
            todo = [p for p in pairs_of(ids) if p not in rows]
            if todo:
                score(cfg, evidence, todo, data, path, what)
                rows = {tuple(r["pair"]): r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
            if halfway is None and cfg.PART != "B":
                halfway = interim(data, rows, first)
                write_json(folder / "interim_rel27.json", halfway)
                if not halfway["continue"]:
                    break
        else:
            todo = [p for p in extra if p not in labels]
            if todo:
                score(cfg, server, todo, data, folder / "q27c_rel27.jsonl", "S/R/N cho cặp test mới")
    low = sum(r["mass"] < LOW_MASS for r in rows.values())
    ok = low <= LOW_MASS_SHARE * len(rows)
    print(f"HỢP LỆ (đáp án): {'ĐẠT' if ok else 'KHÔNG ĐẠT'}: tổng xác suất chữ số dưới {LOW_MASS} ở {low}/{len(rows)} cặp, thấp nhất {min(r['mass'] for r in rows.values()):.3f}", flush=True)
    stopped = halfway is not None and not halfway["continue"]
    done = not stopped and set(rows) == wanted
    write_json(folder / "manifest_rel27.json", {
        "run_id": cfg.RUN_ID, "version": VERSION, "part": cfg.PART, "shared_key": data.shared.key, "model": MODELS[cfg.MAIN_MODEL], "llama_cpp": LLAMA, "length": LENGTH, "limit": cfg.LIMIT,
        "system": REL_SYSTEM, "prompt": REL_PROMPT, "pairs_file": {k: v for k, v in data.meta.items() if k != "order"} | {"sha256": data.pairs_sha256},
        "machine_check": check, "interim": halfway, "answers_ok": ok, "low_mass": low, "complete": done, "scored": len(rows), "labelled": len(extra) if done else len(labels),
        "sha256": {p.name: file_hash(p) for p in sorted(folder.glob("*.jsonl"))}})
    print(f"XONG: {len(rows):,}/{len(wanted):,} cặp, " + ("dừng ở điểm giữa kỳ, giữ final_t2" if stopped else f"xong phần {cfg.PART or 'đủ'}"), flush=True)


if __name__ == "__main__":
    run_main(main)
