"""Điểm dừng giữa kỳ của V39 `srn27`. Đăng ký trước: PROGRESS.md, 2026-12-30. Chỉ dùng để dừng, không dùng để nhận.
    py -3.14 scripts/rerank_trial/srn27_interim.py <thư mục labeling của notebook 27> <rel27_ranking.json của nền>
    py -3.14 scripts/rerank_trial/srn27_interim.py --gia <0..1> <rel27_ranking.json>   điểm giả trên mọi claim, để thử mã

Điểm = log((P(S) + P(R)) / P(NEI)), chỉ ở 15 bài đầu của danh sách rel27 (kể cả bài đã có điểm q27c). Bài ở hạng 16-20 của danh sách giữ nguyên
vị trí trong thứ hạng nền; 15 bài còn lại được xếp lại trong các vị trí của chúng theo hạng trộn. Alpha chọn trên các fold khác."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from climatecheck.labeling import rel_blend as rb  # noqa: E402

TOP = 15
rows = lambda path: {tuple(r["pair"]): r["p"] for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())}  # noqa: E731


def main():
    *source, ranking = sys.argv[1:]
    listing = ROOT / "outputs/stage2/input/nb22/rel27_pairs.json"
    _, lists = rb.read_pairs(listing)
    meta, base = rb.read_pairs(ranking)
    gold = {tuple(k.split(":", 1)): (set(a), set(b)) for k, (a, b) in json.loads((ROOT / "outputs/stage2/gold.json").read_text(encoding="utf-8")).items()}
    if source[0] == "--gia":
        rng, q = np.random.default_rng(3), float(source[1])
        score = {(*k, d): q * 3 * (d in gold[k][0]) + rng.normal() for k in gold for d in lists[k][:TOP]}
        done = sorted({q for _, q in gold})
    else:
        folder = Path(source[0])
        info = json.loads((folder / "manifest_srn27.json").read_text(encoding="utf-8"))
        sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
        if info["pairs_file"]["sha256"] != sha(listing) or info["sha256"]["srn27.jsonl"] != sha(folder / "srn27.jsonl"):
            raise SystemExit("Output không khớp manifest hoặc thuộc danh sách khác")
        print(f"Hợp lệ: đáp án {info['answers_ok']}, kiểm máy {info['machine_check']}; {info['scored']:,}/{info['wanted']:,} cặp, {len(info['claims_done'])} claim đủ")
        if not info["answers_ok"] or not (info["machine_check"] or {}).get("passed"):
            raise SystemExit("KHÔNG HỢP LỆ theo đăng ký")
        p, done = rows(ROOT / "outputs/llm_gate/t2/q27c.jsonl") | rows(folder / "srn27.jsonl"), info["claims_done"]
        score = {k: float(np.log((v[0] + v[1] + 1e-6) / (v[2] + 1e-6))) for k, v in p.items()}
    keys = [(l, q) for q in done for l in rb.LANGUAGES if all(gold[x, q][0] for x in rb.LANGUAGES)]
    fold = dict(zip(*(np.load(ROOT / "outputs/stage2/table.npz")[n].tolist() for n in ("claim", "fold"))))

    def order(k, alpha):
        inside = set(lists[k][:TOP])
        moved = iter(rb.mixed([d for d in base[k] if d in inside], {d: score[(*k, d)] for d in inside}, alpha))
        return [next(moved) if d in inside else d for d in base[k]]
    table = np.asarray([[rb.t1(order(k, a), *gold[k]) for a in rb.ALPHAS] for k in keys])
    folds = np.asarray([fold[q] for _, q in keys])
    chosen = {f: rb.best_alpha(table[folds != f]) for f in range(5)}
    as_dict = lambda v: dict(zip(keys, map(float, v)))  # noqa: E731
    old, mix = as_dict(table[:, 0]), as_dict(table[np.arange(len(keys)), [chosen[f] for f in folds.tolist()]])
    r = rb.delta(mix, old)
    print(f"Nền {meta['name']}: {len(keys) // 2} claim có nhãn S/R trong {len(done)} claim đủ; alpha theo fold { {f: rb.ALPHAS[a] for f, a in chosen.items()} }")
    print("Đường cong T1 theo alpha:", dict(zip(rb.ALPHAS, table.mean(0).round(4).tolist())))
    print(f"GIỮA KỲ SRN27: {'TIẾP TỤC' if r['delta']['avg'] > 0 else 'DỪNG'} (Δ T1 so với nền, CI 95% mô tả: {rb.show(r)})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
