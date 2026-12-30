"""Notebook 18 · dlft: DeBERTa-v3-large tinh chỉnh trên abstract × bản dịch Claude, 5 fold, xuất xác suất S/R/NEI.

Đăng ký trước: PROGRESS.md, 2026-12-27 (V31). Cặp train chỉ được chấm bởi mô hình không học claim đó; cặp test lấy trung bình 5 mô hình."""
import json
import queue
import random
import time

import numpy as np
import torch

from ..common.settings import batches, check_budget, file_hash, find_inputs, load_settings, run_main, write_json
from ..common.shared import LABELS
from .inputs import limited, load_pairs, report

MODEL = ("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7")
RECIPE = dict(length=512, epochs=3, batch=8, lr=1e-5, weight_decay=.01, warmup=.1, clip=1.0, loss="ce-weighted-v1")  # chốt trước, không dò
NAMES = {"entailment": LABELS[0], "contradiction": LABELS[1], "neutral": LABELS[2]}


def encode(tokenizer, texts, device):
    """texts: [(abstract, claim dịch)]. Chỉ cắt abstract."""
    return tokenizer([a for a, _ in texts], [b for _, b in texts], padding=True, truncation="only_first", max_length=RECIPE["length"], return_tensors="pt").to(device)


def build(source, options, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForSequenceClassification.from_pretrained(source, dtype=torch.float32, **options).to(device)
    official = {NAMES[name.lower()]: int(i) for i, name in model.config.id2label.items()}
    return tokenizer, model, [official[label] for label in LABELS]


def step_loss(model, tokenizer, order, rows, weights, device, micro):
    """Cross-entropy có trọng số trên cả batch; `micro` chỉ chia nhỏ để vừa bộ nhớ, không đổi mẫu số."""
    labels = torch.tensor([y for _, y in rows], device=device)
    scale = weights[labels].sum()
    for start in range(0, len(rows), micro):
        part = slice(start, start + micro)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            logits = model(**encode(tokenizer, [t for t, _ in rows[part]], device)).logits
        loss = torch.nn.functional.cross_entropy(logits.float()[:, order], labels[part], weight=weights, reduction="sum") / scale
        yield loss


def fits(model, tokenizer, order, longest, weights, device):
    """Số mẫu lớn nhất mỗi lần lan truyền mà GPU chứa được, tính cả hai trạng thái của AdamW."""
    if not device.startswith("cuda"):
        return RECIPE["batch"]
    index = torch.device(device).index
    state, total = 2 * 4 * sum(p.numel() for p in model.parameters()), torch.cuda.get_device_properties(index).total_memory
    for micro in (8, 4, 2, 1):
        try:
            torch.cuda.reset_peak_memory_stats(index)
            next(step_loss(model, tokenizer, order, longest, weights, device, micro)).backward()
            peak = torch.cuda.max_memory_allocated(index)
            if peak + state < .93 * total:
                print(f"[{device}] mỗi lần lan truyền {micro} mẫu, đỉnh {(peak + state) / 2**30:.1f}/{total / 2**30:.1f} GB", flush=True)
                return micro
        except torch.OutOfMemoryError:
            pass
        finally:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    raise RuntimeError("GPU không đủ bộ nhớ, kể cả khi mỗi lần chỉ một mẫu")


def train(model, tokenizer, order, rows, seed, device, name, deadline):
    counts = np.bincount([y for _, y in rows], minlength=3)
    weights = torch.tensor(np.clip(np.sqrt(counts.sum() / (3 * np.maximum(counts, 1))), .5, 2.), dtype=torch.float32, device=device)  # như nliFT
    rng = random.Random(seed)
    steps = [chunk for _ in range(RECIPE["epochs"]) for chunk in batches(rng.sample(rows, len(rows)), RECIPE["batch"])]
    model.train()
    micro = fits(model, tokenizer, order, sorted(rows, key=lambda r: -len(r[0][0]))[:RECIPE["batch"]], weights, device)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    rest = [p for n, p in model.named_parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": RECIPE["weight_decay"]}, {"params": rest, "weight_decay": 0.}], lr=RECIPE["lr"])
    warm = max(1, int(RECIPE["warmup"] * len(steps)))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / warm, max(0., (len(steps) - s) / max(1, len(steps) - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    started, shown, losses, skipped = time.time(), time.time(), [], 0
    for i, chunk in enumerate(steps):
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for loss in step_loss(model, tokenizer, order, chunk, weights, device, micro):
            scaler.scale(loss).backward()
            total += float(loss.detach())
        if not np.isfinite(total):
            raise RuntimeError(f"{name}: loss không hữu hạn ở bước {i}")
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE["clip"])
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += scaler.get_scale() < before
        schedule.step()
        losses.append(total)
        if time.time() - shown > 120 or i + 1 == len(steps):
            shown = time.time()
            print(f"[{device}] {name}: bước {i + 1}/{len(steps)}, loss {np.mean(losses[-100:]):.4f}, còn khoảng {(time.time() - started) / (i + 1) * (len(steps) - i - 1) / 60:.0f} phút", flush=True)
        if time.time() > deadline:
            raise TimeoutError(name)
    model.eval()
    return {"steps": len(steps), "first_loss": float(np.mean(losses[:50])), "last_loss": float(np.mean(losses[-50:])), "skipped_steps": int(skipped),
            "micro": micro, "class_weights": weights.tolist(), "minutes": round((time.time() - started) / 60, 1)}


@torch.inference_mode()
def predict(model, tokenizer, order, texts, device):
    out = np.zeros((len(texts), 3))
    for ids in batches(sorted(range(len(texts)), key=lambda i: -len(texts[i][0])), 32):
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            logits = model(**encode(tokenizer, [texts[i] for i in ids], device)).logits
        out[ids] = logits.float()[:, order].softmax(-1).cpu().numpy()
    if not np.isfinite(out).all():
        raise RuntimeError("Xác suất không hữu hạn")
    return out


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
            info = train(model, tokenizer, order, [(t, y) for _, t, y in fit], seed * 100 + fold, device, f"fold {fold}", deadline)
            rows = {name: [{"pair": p, "p": v.tolist()} for (p, _), v in zip(part, predict(model, tokenizer, order, [t for _, t in part], device), strict=True)]
                    for name, part in (("oof", held), ("test", test))}
            write_json(folder / f"dlft_fold{fold}.json", {"fold": fold, "recipe": RECIPE, "model": source, "seed": seed, "train_pairs": len(fit), "info": info, **rows})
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


def main():
    cfg = load_settings(LIMIT=0, FOLDS=[0, 1, 2, 3, 4])
    folder = cfg.WORK_DIR / "labeling"
    folder.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(cfg)
    source, options = (cfg.LOCAL_MODELS["dl"], {"local_files_only": True}) if "dl" in cfg.LOCAL_MODELS else (MODEL[0], {"revision": MODEL[1]})
    text = lambda p: (pairs.docs[p[2]], pairs.english[p[:2]])  # noqa: E731
    train_rows, test_rows = limited(pairs.train, cfg.LIMIT), limited(pairs.test, cfg.LIMIT)
    done = {}
    for path in find_inputs(cfg, "dlft_fold*.json"):  # fold đã học xong ở phiên trước
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["recipe"] == RECIPE and saved["model"] == source and saved["seed"] == cfg.SEED and len(saved["test"]) == len(test_rows):
            done[saved["fold"]] = saved
            write_json(folder / path.name, saved)
    context = torch.multiprocessing.get_context("spawn")
    jobs, results, waiting = context.Queue(), context.Queue(), 0
    for fold in cfg.FOLDS:
        if fold not in done:
            waiting += 1
            jobs.put((fold, [(p, text(p), pairs.label[p]) for p in train_rows if pairs.fold[p[1]] != fold],
                      [(p, text(p)) for p in train_rows if pairs.fold[p[1]] == fold], [(p, text(p)) for p in test_rows]))
    if waiting:
        check_budget(cfg, "tinh chỉnh")
        from huggingface_hub import snapshot_download
        if "dl" not in cfg.LOCAL_MODELS:
            snapshot_download(source, revision=MODEL[1], allow_patterns=["*.json", "spm.model", "model.safetensors"])  # tải một lần trước khi mở nhiều process
        devices = [f"cuda:{i}" for i in range(min(cfg.MAX_DEVICES, torch.cuda.device_count()))] or ["cpu"]
        deadline = time.time() + cfg.TIME_BUDGET_HOURS * 3600
        team = [context.Process(target=worker, args=(d, jobs, results, source, options, cfg.SEED, folder, deadline)) for d in devices[:waiting]]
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
    folds = {f: json.loads((folder / f"dlft_fold{f}.json").read_text(encoding="utf-8")) for f in cfg.FOLDS}
    scores = {tuple(r["pair"]): np.asarray(r["p"]) for s in folds.values() for r in s["oof"]}
    if len(scores) != sum(len(s["oof"]) for s in folds.values()):
        raise RuntimeError("Có cặp train được chấm ở hai fold")
    for p in test_rows:
        scores[p] = np.zeros(3)
    for s in folds.values():
        for r in s["test"]:
            scores[tuple(r["pair"])] += np.asarray(r["p"]) / len(folds)
    wanted = {p for p in train_rows if pairs.fold[p[1]] in folds} | set(test_rows)
    ok = set(scores) == wanted and all(np.isfinite(v).all() and abs(v.sum() - 1) < 1e-4 for v in scores.values())
    print(f"HỢP LỆ: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}: {len(scores):,}/{len(wanted):,} cặp, loss cuối " + ", ".join(f"fold {f} {s['info']['last_loss']:.3f}" for f, s in folds.items()), flush=True)
    path = folder / "dlft.jsonl"
    path.write_text("".join(json.dumps({"pair": p, "p": scores[p].tolist()}) + "\n" for p in sorted(scores)), encoding="utf-8")
    alone = report("dlft", pairs, scores)
    write_json(folder / "manifest_dlft.json", {
        "run_id": cfg.RUN_ID, "version": "v5.20.0", "shared_key": pairs.shared_key, "model": [source, options.get("revision")], "recipe": RECIPE, "seed": cfg.SEED, "limit": cfg.LIMIT,
        "valid": ok, "folds": {f: s["info"] | {"train_pairs": s["train_pairs"]} for f, s in folds.items()}, "pairs": {"train": len(train_rows), "test": len(test_rows)},
        "oof_macro_f1": alone, "sha256": file_hash(path)})
    if not ok:
        raise RuntimeError("Điểm không đủ hoặc không hợp lệ")
    print(f"XONG: {len(scores):,} cặp, labeling/dlft.jsonl", flush=True)


if __name__ == "__main__":
    run_main(main)
