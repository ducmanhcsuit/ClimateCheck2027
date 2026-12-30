"""Notebook 25 · dlrel: DeBERTa-v3-large tinh chỉnh để chấm "abstract có bằng chứng về claim" cho top 20 của mlft_full (Task 1).

Đăng ký trước: PROGRESS.md, 2026-12-29 (V37). Công thức của dlft (notebook 18), thêm negative chưa nhãn ở hạng 21-200 của pool, 2 epoch."""
import json
import queue
import random
import time

import numpy as np
import torch

from ..common.settings import check_budget, file_hash, find_inputs, load_settings, run_main, write_json
from ..common.shared import LABELS, LANGUAGES, load_shared
from . import t2_nli_large as base
from .inputs import RERANK, limited
from .rel_blend import read_pairs

base.RECIPE.update(epochs=2)  # mỗi process con import lại module này nên cũng nhận giá trị mới
NEG_RANKS, NEG_PER_POSITIVE = (21, 200), 2
RECIPE = base.RECIPE | {"neg_ranks": list(NEG_RANKS), "neg_per_positive": NEG_PER_POSITIVE}
NEI = 2


def pool_candidates(path):
    """{(lang, claim_id): [abstract_id]} ở hạng NEG_RANKS của pool. pool_rank không dùng nhãn; bảng lưu log1p(hạng)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["lang", "claim_id", "abstract_id", "is_test", "pool_rank"])
    rank = np.rint(np.expm1(t["pool_rank"].to_numpy().astype("float64")))
    keep = (rank >= NEG_RANKS[0]) & (rank <= NEG_RANKS[1]) & ~t["is_test"].to_numpy().astype(bool)
    t, out = t.filter(keep), {}
    for lang, q, d in zip(pc.cast(t["lang"], "string").to_pylist(), pc.cast(t["claim_id"], "string").to_pylist(), t["abstract_id"].to_pylist(), strict=True):
        out.setdefault((lang, q), []).append(int(d))
    return {k: sorted(v) for k, v in out.items()}


def training_rows(label, fold_of, candidates, fold, seed):
    """Cặp có nhãn ngoài `fold`, cộng NEG_PER_POSITIVE abstract chưa nhãn cho mỗi cặp S/R, không lặp trong một claim."""
    rng, rows, by_claim = random.Random(seed * 100 + fold), [], {}
    for p in sorted(label):
        if fold_of[p[1]] != fold:
            rows.append((p, label[p]))
            by_claim.setdefault(p[:2], []).append(label[p])
    for k in sorted(by_claim):
        free = [d for d in candidates.get(k, []) if (*k, d) not in label]
        want = NEG_PER_POSITIVE * sum(y != NEI for y in by_claim[k])
        rows += [((*k, d), NEI) for d in rng.sample(free, min(want, len(free)))]
    return rows


def evidence(p):
    p = np.clip(np.asarray(p, dtype="float64"), 1e-6, 1)
    return float(np.log((p[0] + p[1]) / p[2]))


def worker(device, jobs, results, source, options, seed, folder, deadline):
    """Một process cho một GPU: lấy lần lượt từng fold trong hàng đợi."""
    try:
        while True:
            try:
                fold, fit, held, test = jobs.get(timeout=5)
            except queue.Empty:
                break
            torch.manual_seed(seed * 100 + fold)
            tokenizer, model, order = base.build(source, options, device)
            info = base.train(model, tokenizer, order, fit, seed * 100 + fold, device, f"fold {fold}", deadline)
            rows = {name: [{"pair": p, "p": v.tolist()} for (p, _), v in zip(part, base.predict(model, tokenizer, order, [t for _, t in part], device), strict=True)]
                    for name, part in (("oof", held), ("test", test))}
            write_json(folder / f"dlrel_fold{fold}.json", {"fold": fold, "recipe": RECIPE, "model": source, "seed": seed, "train_pairs": len(fit), "info": info, **rows})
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


def one(cfg, pattern, what):
    found = {file_hash(p): p for p in find_inputs(cfg, pattern)}
    if len(found) != 1:
        raise ValueError(f"Cần đúng một {pattern} ({what}), thấy {len(found)}")
    return next(iter(found.values()))


def main():
    cfg = load_settings(LIMIT=0, FOLDS=[0, 1, 2, 3, 4])
    folder = cfg.WORK_DIR / "labeling"
    folder.mkdir(parents=True, exist_ok=True)
    shared = load_shared(cfg)
    pairs_path = one(cfg, "rel27_pairs.json", "notebook 22 lượt một")
    meta, lists = read_pairs(pairs_path)
    if meta["shared_key"] != shared.key:
        raise ValueError("rel27_pairs.json thuộc dữ liệu dùng chung khác.")
    english = {(lang, q): text for lang in LANGUAGES for q, text in json.loads((RERANK / f"data/claims_{lang}_mt2.json").read_text(encoding="utf-8"))["texts"]}
    label = {(*k, int(shared.doc_ids[i])): LABELS.index(v) for k, rows in shared.judgments.items() for i, v in rows.items()}
    candidates = pool_candidates(one(cfg, "features.parquet", "notebook 08 phiên D"))
    listed = [(*k, int(d)) for k, docs in sorted(lists.items()) for d in docs]
    train_rows = limited([p for p in listed if shared.split[p[:2]] == "train"], cfg.LIMIT)
    test_rows = limited([p for p in listed if shared.split[p[:2]] == "test"], cfg.LIMIT)
    text = lambda p: (shared.documents[shared.row_of[p[2]]], english[p[:2]])  # noqa: E731
    fits = {f: limited(training_rows(label, shared.fold, candidates, f, cfg.SEED), cfg.LIMIT) for f in cfg.FOLDS}
    print(f"Cần chấm {len(train_rows):,} cặp train và {len(test_rows):,} cặp test; cặp học mỗi fold { {f: len(v) for f, v in fits.items()} }, "
          f"trong đó negative chưa nhãn { {f: sum(p not in label for p, _ in v) for f, v in fits.items()} }", flush=True)

    source, options = (cfg.LOCAL_MODELS["dl"], {"local_files_only": True}) if "dl" in cfg.LOCAL_MODELS else (base.MODEL[0], {"revision": base.MODEL[1]})
    done = set()
    for path in find_inputs(cfg, "dlrel_fold*.json"):  # fold đã học xong ở phiên trước
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["recipe"] == RECIPE and saved["model"] == source and saved["seed"] == cfg.SEED and [tuple(r["pair"]) for r in saved["test"]] == test_rows:
            done.add(saved["fold"])
            write_json(folder / path.name, saved)
    context = torch.multiprocessing.get_context("spawn")
    jobs, results, todo = context.Queue(), context.Queue(), [f for f in cfg.FOLDS if f not in done]
    for fold in todo:
        jobs.put((fold, [(text(p), y) for p, y in fits[fold]], [(p, text(p)) for p in train_rows if shared.fold[p[1]] == fold], [(p, text(p)) for p in test_rows]))
    if todo:
        check_budget(cfg, "tinh chỉnh")
        from huggingface_hub import snapshot_download
        if "dl" not in cfg.LOCAL_MODELS:
            snapshot_download(source, revision=base.MODEL[1], allow_patterns=["*.json", "spm.model", "model.safetensors"])  # tải một lần trước khi mở nhiều process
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

    folds = {f: json.loads((folder / f"dlrel_fold{f}.json").read_text(encoding="utf-8")) for f in cfg.FOLDS}
    scores = {tuple(r["pair"]): np.asarray(r["p"]) for s in folds.values() for r in s["oof"]}
    if len(scores) != sum(len(s["oof"]) for s in folds.values()):
        raise RuntimeError("Có cặp train được chấm ở hai fold")
    for p in test_rows:
        scores[p] = np.zeros(3)
    for s in folds.values():
        for r in s["test"]:
            scores[tuple(r["pair"])] += np.asarray(r["p"]) / len(folds)
    wanted = {p for p in train_rows if shared.fold[p[1]] in folds} | set(test_rows)
    learned = all(s["info"]["last_loss"] < s["info"]["first_loss"] for s in folds.values())
    ok = learned and set(scores) == wanted and all(np.isfinite(v).all() and abs(v.sum() - 1) < 1e-4 for v in scores.values())
    print(f"HỢP LỆ: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}: {len(scores):,}/{len(wanted):,} cặp, loss đầu → cuối "
          + ", ".join(f"fold {f} {s['info']['first_loss']:.3f} → {s['info']['last_loss']:.3f}" for f, s in folds.items()), flush=True)
    path = folder / "dlrel.jsonl"
    path.write_text("".join(json.dumps({"pair": p, "score": evidence(scores[p]), "p": scores[p].tolist()}) + "\n" for p in sorted(scores)), encoding="utf-8")
    write_json(folder / "manifest_dlrel.json", {
        "run_id": cfg.RUN_ID, "version": "v5.27.0", "shared_key": shared.key, "model": [source, options.get("revision")], "recipe": RECIPE, "seed": cfg.SEED, "limit": cfg.LIMIT,
        "pairs_file": meta | {"order": None, "sha256": file_hash(pairs_path)}, "valid": bool(ok), "complete": set(scores) == set(listed),
        "folds": {f: s["info"] | {"train_pairs": s["train_pairs"]} for f, s in folds.items()}, "sha256": {"dlrel.jsonl": file_hash(path)}})
    if not ok:
        raise RuntimeError("Điểm không đủ hoặc không hợp lệ")
    print(f"XONG: {len(scores):,} cặp, labeling/dlrel.jsonl", flush=True)


if __name__ == "__main__":
    run_main(main)
