"""Điểm dừng của V43 `lw27` sau phần A. Đăng ký trước: PROGRESS.md, 2026-12-31. Chỉ dùng để dừng, không dùng để nhận.
    py -3.14 scripts/rerank_trial/lw27_interim.py <thư mục labeling phần A>
    py -3.14 scripts/rerank_trial/lw27_interim.py --gia <0..1>      điểm giả trên 312 claim đầu, để thử mã
Mã thoát: 0 chạy tiếp, 10 dừng, 1 lỗi hoặc không hợp lệ."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from climatecheck.labeling import rel_blend as rb  # noqa: E402

INPUT, BASE = ROOT / "outputs/dlhard/input", ROOT / "outputs/dlrel3/work/submissions/rel27_ranking.json"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def z(values):
    v = np.asarray(values, dtype=float)
    return (v - v.mean()) / (v.std() or 1)


def pair_scores(*paths):
    found = {}
    for p in paths:
        found |= {tuple(r["pair"]): r["score"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}
    return found


def main():
    listing = INPUT / "nb22/rel27_pairs.json"
    meta, lists = rb.read_pairs(listing)
    info, base = rb.read_pairs(BASE)
    if info["name"] != "dlrel3":
        raise SystemExit("Nền phải là dlrel3")
    gold = {tuple(k.split(":", 1)): (set(a), set(b)) for k, (a, b) in json.loads((ROOT / "outputs/stage2/gold.json").read_text(encoding="utf-8")).items()}
    fold = dict(zip(*(np.load(ROOT / "outputs/stage2/table.npz")[n].tolist() for n in ("claim", "fold"))))
    first = meta["order"]["train"][:312]
    if sys.argv[1] == "--gia":
        rng, q = np.random.default_rng(3), float(sys.argv[2])
        place, prob = ({(l, c, d): q * 3 * (d in gold.get((l, c), (set(),))[0]) + rng.normal() for c in first for l in rb.LANGUAGES for d in lists[l, c]} for _ in range(2))
    else:
        folder = Path(sys.argv[1])
        man = json.loads((folder / "manifest_lw27.json").read_text(encoding="utf-8"))
        if man["pairs_file"]["sha256"] != sha(listing) or man["sha256"]["lw27.jsonl"] != sha(folder / "lw27.jsonl") or man["part"] != "A":
            raise SystemExit("Output không khớp manifest, thuộc danh sách khác hoặc không phải phần A")
        print(f"Phần A: đủ {man['complete']} ({man['scored']}/{man['wanted']}), đáp án {man['answers_ok']} ({man['bad_lists']} phải sửa), kiểm máy {man['machine_check']}")
        if not (man["complete"] and man["answers_ok"] and (man["machine_check"] or {}).get("passed")):
            raise SystemExit("CHƯA ĐỦ hoặc KHÔNG HỢP LỆ theo đăng ký")
        place, prob = {}, {}
        for r in map(json.loads, (folder / "lw27.jsonl").read_text(encoding="utf-8").splitlines()):
            for d, s, f in zip(r["docs"], r["score"], r["first"], strict=True):
                place[(*r["list"], d)], prob[(*r["list"], d)] = s, f
    rel = pair_scores(*(INPUT / f"nb23{x}/labeling/rel27.jsonl" for x in "ab"))
    dl = [pair_scores(INPUT / f"{x}/labeling/dlrel.jsonl") for x in ("nb25", "s127", "s227")]
    keys = [(l, c) for c in first for l in rb.LANGUAGES if all(gold.get((x, c), (0,))[0] for x in rb.LANGUAGES)]
    X, y, group = [], [], []
    for n, k in enumerate(keys):
        docs = base[k]
        if set(docs) != set(lists[k]):
            raise SystemExit(f"{k}: nền khác thành phần với danh sách")
        ids = [(*k, d) for d in docs]
        X.append(np.column_stack([rb.percentile(-np.arange(len(docs))), z([rel[p] for p in ids]), z([np.mean([s[p] for s in dl]) for p in ids]), [place[p] for p in ids], z([prob[p] for p in ids])]))
        y += [d in gold[k][0] for d in docs]
        group += [n] * len(docs)
    X, y, group = np.vstack(X), np.asarray(y, int), np.asarray(group)
    folds = np.asarray([fold[c] for _, c in keys])

    def t1(cols):
        out = {}
        for f in range(5):
            use = folds[group] == f
            model = LogisticRegression(C=1., class_weight="balanced", max_iter=2000).fit(X[~use][:, cols], y[~use])
            for n in np.flatnonzero(folds == f):
                s = model.decision_function(X[group == n][:, cols])
                out[keys[n]] = rb.t1([base[keys[n]][i] for i in np.argsort(-s, kind="stable")], *gold[keys[n]])
        return out
    old, new = t1([0, 1, 2]), t1([0, 1, 2, 3, 4])
    show = lambda v: " / ".join(f"{np.mean([x for k, x in v.items() if k[0] == l]):.4f}" for l in rb.LANGUAGES)  # noqa: E731
    alone = {k: rb.t1(rb.mixed(base[k], {d: place[(*k, d)] for d in base[k]}, 1.), *gold[k]) for k in keys}
    nen = {k: rb.t1(base[k], *gold[k]) for k in keys}
    r = rb.delta(new, old)
    print(f"{len(keys) // 2} claim có nhãn S/R. MÔ TẢ T1 AR / DE: dlrel3 {show(nen)}; chỉ xếp theo lw27 {show(alone)}; ba cột {show(old)}; thêm lw27 {show(new)}")
    go = r["delta"]["avg"] > 0
    print(f"GIỮA KỲ LW27: {'TIẾP TỤC' if go else 'DỪNG'} (Δ T1 thêm lw27 trừ ba cột, CI 95% mô tả: {rb.show(r)})")
    sys.exit(0 if go else 10)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
