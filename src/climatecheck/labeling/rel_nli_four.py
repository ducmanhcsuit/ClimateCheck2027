"""Notebook 33 · dl4: DeBERTa-v3-large học bốn lớp (Supports, Refutes, NEI, chưa chấm) cho cả Task 1 và Task 2.

Đăng ký trước: PROGRESS.md, 2026-12-31 (V47). Công thức và cặp học của notebook 25; chỉ khác là negative chưa nhãn có lớp riêng thay vì gộp vào NEI.
Chấm hợp hai danh sách top 20 của AR và DE cho cả hai ngôn ngữ, cộng mọi cặp train có nhãn."""
import json
import queue
import time

import numpy as np
import torch

from ..common.settings import batches, check_budget, file_hash, find_inputs, load_settings, run_main, write_json
from ..common.shared import LABELS, LANGUAGES, load_shared
from . import rel_nli_large as rel
from .inputs import limited
from .rel_blend import read_pairs

base = rel.base
VERSION, NAME, UNJUDGED = "v5.42.0", "dl4", 3
RECIPE = rel.RECIPE | {"classes": [*LABELS, "unjudged"]}


def build(source, options, device):
    """Đầu phân loại ba lớp của MNLI, thêm một hàng cho lớp "chưa chấm" chép từ hàng neutral."""
    tokenizer, model, order = base.build(source, options, device)
    old = model.classifier
    new = torch.nn.Linear(old.in_features, 4, device=old.weight.device, dtype=old.weight.dtype)
    with torch.no_grad():
        for mine, theirs in ((new.weight, old.weight), (new.bias, old.bias)):
            mine[:3], mine[UNJUDGED] = theirs, theirs[order[rel.NEI]]
    model.classifier, model.config.num_labels = new, 4
    return tokenizer, model, [*order, UNJUDGED]


@torch.inference_mode()
def predict(model, tokenizer, order, texts, device):
    out = np.zeros((len(texts), len(order)))
    for ids in batches(sorted(range(len(texts)), key=lambda i: -len(texts[i][0])), 32):
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            logits = model(**base.encode(tokenizer, [texts[i] for i in ids], device)).logits
        out[ids] = logits.float()[:, order].double().softmax(-1).cpu().numpy()
    if not np.isfinite(out).all():
        raise RuntimeError("Xác suất không hữu hạn")
    return out


def training_rows(label, fold_of, candidates, fold, seed):
    """Đúng các cặp của notebook 25; cặp chưa nhãn đổi từ lớp NEI sang lớp riêng."""
    return [(p, y if p in label else UNJUDGED) for p, y in rel.training_rows(label, fold_of, candidates, fold, seed)]


def worker(device, jobs, results, source, options, seed, folder, deadline):
    """Một process cho một GPU: lấy lần lượt từng fold trong hàng đợi."""
    try:
        while True:
            try:
                fold, fit, held, test = jobs.get(timeout=5)
            except queue.Empty:
                break
            torch.manual_seed(seed * 100 + fold)
            tokenizer, model, order = build(source, options, device)
            info = base.train(model, tokenizer, order, fit, seed * 100 + fold, device, f"fold {fold}", deadline)
            rows = {name: [{"pair": p, "p": v.tolist()} for (p, _), v in zip(part, predict(model, tokenizer, order, [t for _, t in part], device), strict=True)]
                    for name, part in (("oof", held), ("test", test))}
            write_json(folder / f"{NAME}_fold{fold}.json", {"fold": fold, "recipe": RECIPE, "model": source, "seed": seed, "train_pairs": len(fit), "info": info, **rows})
            print(f"[{device}] fold {fold} xong: {info}", flush=True)
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        results.put((device, ""))
    except TimeoutError as exc:
        results.put((device, f"HẾT GIỜ {exc}"))
    except Exception:
        import traceback
        results.put((device, traceback.format_exc()))


def wanted_pairs(lists, label):
    """Hợp hai danh sách của claim_id cho cả hai ngôn ngữ, cộng cặp có nhãn; sắp xếp, không lặp."""
    both = {}
    for (_, q), docs in lists.items():
        both.setdefault(q, set()).update(map(int, docs))
    return sorted({(lang, q, d) for lang, q in lists for d in both[q]} | set(label))


def run_folds(cfg, todo, make_job, source, options, folder):
    check_budget(cfg, "tinh chỉnh")
    if "dl" not in cfg.LOCAL_MODELS:
        from huggingface_hub import snapshot_download
        snapshot_download(source, revision=base.MODEL[1], allow_patterns=["*.json", "spm.model", "model.safetensors"])  # tải một lần trước khi mở nhiều process
    context = torch.multiprocessing.get_context("spawn")
    jobs, results = context.Queue(), context.Queue()
    for fold in todo:
        jobs.put(make_job(fold))
    devices = [f"cuda:{i}" for i in range(min(cfg.MAX_DEVICES, torch.cuda.device_count()))] or ["cpu"]
    deadline = time.time() + cfg.TIME_BUDGET_HOURS * 3600
    team = [context.Process(target=worker, args=(d, jobs, results, source, options, cfg.SEED, folder, deadline)) for d in devices[:len(todo)]]
    for w in team:
        w.start()
    while any(w.is_alive() for w in team):  # không treo nếu một process chết mà không kịp báo
        time.sleep(1)
    messages = []
    while True:
        try:
            messages.append(results.get(timeout=2))
        except queue.Empty:
            break
    errors = [f"{d}: {m}" for d, m in messages if m] + [f"{w.name}: mã thoát {w.exitcode}" for w in team if w.exitcode]
    if errors:
        raise RuntimeError("Có fold chưa xong; các fold đã xong nằm trong labeling/, gắn output làm Input để chạy tiếp.\n" + "\n".join(errors))


def main():
    cfg = load_settings(LIMIT=0, FOLDS=[0, 1, 2, 3, 4])
    folder = cfg.WORK_DIR / "labeling"
    folder.mkdir(parents=True, exist_ok=True)
    shared = load_shared(cfg)
    pairs_path = rel.one(cfg, "rel27_pairs.json", "notebook 22 lượt một")
    meta, lists = read_pairs(pairs_path)
    if meta["shared_key"] != shared.key:
        raise ValueError("rel27_pairs.json thuộc dữ liệu dùng chung khác.")
    english = {(lang, q): text for lang in LANGUAGES for q, text in json.loads((rel.RERANK / f"data/claims_{lang}_mt2.json").read_text(encoding="utf-8"))["texts"]}
    label = {(*k, int(shared.doc_ids[i])): LABELS.index(v) for k, rows in shared.judgments.items() for i, v in rows.items()}
    candidates = rel.pool_candidates(rel.one(cfg, "features.parquet", "notebook 08 phiên D"))
    listed = wanted_pairs(lists, label)
    train_rows = limited([p for p in listed if shared.split[p[:2]] == "train"], cfg.LIMIT)
    test_rows = limited([p for p in listed if shared.split[p[:2]] == "test"], cfg.LIMIT)
    text = lambda p: (shared.documents[shared.row_of[p[2]]], english[p[:2]])  # noqa: E731
    fits = {f: limited(training_rows(label, shared.fold, candidates, f, cfg.SEED), cfg.LIMIT) for f in cfg.FOLDS}
    print(f"Seed {cfg.SEED}: cần chấm {len(train_rows):,} cặp train và {len(test_rows):,} cặp test; cặp học mỗi fold { {f: len(v) for f, v in fits.items()} }, "
          f"theo lớp { {f: np.bincount([y for _, y in v], minlength=4).tolist() for f, v in fits.items()} }", flush=True)

    source, options = (cfg.LOCAL_MODELS["dl"], {"local_files_only": True}) if "dl" in cfg.LOCAL_MODELS else (base.MODEL[0], {"revision": base.MODEL[1]})
    done = set()
    for path in find_inputs(cfg, f"{NAME}_fold*.json"):  # fold đã học xong ở phiên trước
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["recipe"] == RECIPE and saved["model"] == source and saved["seed"] == cfg.SEED and [tuple(r["pair"]) for r in saved["test"]] == test_rows:
            done.add(saved["fold"])
            write_json(folder / path.name, saved)
    todo = [f for f in cfg.FOLDS if f not in done]
    if todo:
        run_folds(cfg, todo, lambda f: (f, [(text(p), y) for p, y in fits[f]], [(p, text(p)) for p in train_rows if shared.fold[p[1]] == f], [(p, text(p)) for p in test_rows]),
                  source, options, folder)

    folds = {f: json.loads((folder / f"{NAME}_fold{f}.json").read_text(encoding="utf-8")) for f in cfg.FOLDS}
    scores = {tuple(r["pair"]): np.asarray(r["p"]) for s in folds.values() for r in s["oof"]}
    if len(scores) != sum(len(s["oof"]) for s in folds.values()):
        raise RuntimeError("Có cặp train được chấm ở hai fold")
    for f, s in folds.items():
        for r in s["test"]:
            scores[tuple(r["pair"])] = scores.get(tuple(r["pair"]), 0.) + np.asarray(r["p"]) / len(folds)
    wanted = {p for p in train_rows if shared.fold[p[1]] in folds} | set(test_rows)
    learned = all(s["info"]["last_loss"] < s["info"]["first_loss"] for s in folds.values())
    ok = learned and set(scores) == wanted and all(v.shape == (4,) and np.isfinite(v).all() and abs(v.sum() - 1) < 1e-4 for v in scores.values())
    print(f"HỢP LỆ: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}: {len(scores):,}/{len(wanted):,} cặp, loss đầu → cuối "
          + ", ".join(f"fold {f} {s['info']['first_loss']:.3f} → {s['info']['last_loss']:.3f}" for f, s in folds.items()), flush=True)
    path = folder / f"{NAME}.jsonl"
    path.write_text("".join(json.dumps({"pair": p, "p": scores[p].tolist()}) + "\n" for p in sorted(scores)), encoding="utf-8")
    write_json(folder / f"manifest_{NAME}.json", {
        "run_id": cfg.RUN_ID, "version": VERSION, "shared_key": shared.key, "model": [source, options.get("revision")], "recipe": RECIPE, "seed": cfg.SEED, "limit": cfg.LIMIT,
        "pairs_file": meta | {"order": None, "sha256": file_hash(pairs_path)}, "valid": bool(ok), "complete": set(scores) == set(listed),
        "folds": {f: s["info"] | {"train_pairs": s["train_pairs"]} for f, s in folds.items()}, "sha256": {f"{NAME}.jsonl": file_hash(path)}})
    if not ok:
        raise RuntimeError("Điểm không đủ hoặc không hợp lệ")
    print(f"XONG: {len(scores):,} cặp, labeling/{NAME}.jsonl", flush=True)


if __name__ == "__main__":
    run_main(main)
