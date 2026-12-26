"""Cổng chấm mù llm_rel, bước 1: rút 200 bộ đôi (1 cặp S/R + 1 abstract chưa nhãn cùng claim, cùng hạng) ở hạng 11–30.
    py -3.14 scripts/llm_gate/sample.py        chỉ in số lượng và sha256, không in nhãn hay khóa

Hạng: OOF của cấu hình "thêm rẻ" (tương ứng mt2) trên pool A, 10 seed LightGBM + logreg.
Mỗi claim_id chỉ dùng một lần, ở một ngôn ngữ. Hai cặp của một bộ đôi nằm ở hai nửa khác nhau (lô 1–5 và 6–10)."""
import hashlib
import random
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "outputs/ceiling/retrans"))
from common import *  # noqa: E402,F403

sys.stdout.reconfigure(encoding="utf-8")
OUT_DIR = ROOT / "outputs/llm_gate"
PER_LANG, LO, HI, WINDOW, BATCH = 100, 11, 30, 5, 40
HEAD, TAIL = 600, 800                                             # abstract dài hơn HEAD + TAIL thì cắt giữa

if __name__ == "__main__":
    assert not (OUT_DIR / "key.parquet").exists(), "mẫu đã rút, không rút lại"
    rng, d = random.Random(2712), Data()
    get = lambda n, k: sum(np.load(CACHE / f"t1_{n}_f{f}.npz")[k] for f in range(N_FOLDS))  # noqa: E731
    order = order_of(d, pct(d, get("claude_addcheap", "ltr") + get("s2_addcheap", "ltr")) + pct(d, get("claude_addcheap", "lr")))
    docs = d.docs[order]                                          # (claim, hạng − 1) → abstract_id
    old = pl.read_csv(ROOT / "docs/paper/data/blind_ratings.csv").select("lang", "claim_id", "abstract_id")
    old = {tuple(r) for r in old.rows()}
    triples = {}
    for g, (lang, cid) in enumerate(d.keys):
        judged = {**d.jud["ar", cid], **d.jud["de", cid]}         # nhãn ở ngôn ngữ nào cũng tính là đã có nhãn
        free = [r for r in range(1, POOL_K + 1) if int(docs[g, r - 1]) not in judged and (lang, cid, int(docs[g, r - 1])) not in old]
        for r in range(LO, HI + 1):
            a = int(docs[g, r - 1])
            if d.jud[lang, cid].get(a) in LABELS[:2] and (lang, cid, a) not in old:
                near = [x for x in free if abs(x - r) <= WINDOW]
                if near:
                    triples.setdefault((lang, cid), []).append((r, a, near))
    used, rows = set(), []
    keys = sorted(triples)
    rng.shuffle(keys)
    count = {"ar": 0, "de": 0}
    for lang, cid in keys:
        if cid in used or count[lang] == PER_LANG:
            continue
        r, a, near = rng.choice(triples[lang, cid])
        best = min(abs(x - r) for x in near)
        u = rng.choice([x for x in near if abs(x - r) == best])   # gần hạng nhất, hòa thì ngẫu nhiên
        half = rng.randint(0, 1)
        g = d.keys.index((lang, cid))
        rows += [(half, lang, cid, a, "gold_SR", r), (1 - half, lang, cid, int(docs[g, u - 1]), "unjudged", u)]
        used.add(cid)
        count[lang] += 1
    assert count == {"ar": PER_LANG, "de": PER_LANG}, count
    rng.shuffle(rows)
    rows.sort(key=lambda x: x[0])                                 # sort ổn định: giữ thứ tự ngẫu nhiên trong mỗi nửa
    key = pl.DataFrame([(i, *r[1:]) for i, r in enumerate(rows, 1)], schema=["item", "lang", "claim_id", "abstract_id", "group", "rank"], orient="row")
    text = dict(pl.scan_parquet(ROOT / "outputs/v5_local/00/shared/corpus.parquet").select("abstract_id", "document")
                .filter(pl.col("abstract_id").is_in(key["abstract_id"].to_list())).collect().rows())
    claim = {(a, b): c for a, b, c in pl.read_parquet(S / "bundle/claims.parquet").select("lang", "claim_id", "claim").rows()}
    english = dict(json.loads((ROOT / "src/climatecheck/rerank/data/claims_ar_mt2.json").read_text(encoding="utf-8"))["texts"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blocks = []
    for i, lang, cid, a, _, _ in key.rows():
        t = " ".join(text[a].split())
        t = t if len(t) <= HEAD + TAIL else t[:HEAD] + " […] " + t[-TAIL:]
        c = " ".join(claim[lang, cid].split()) + (f"\nEN: {english[cid]}" if lang == "ar" else "")
        blocks.append(f"#{i} C: {c}\nA: {t}\n")
    for b in range(0, len(blocks), BATCH):
        (OUT_DIR / f"batch_{b // BATCH + 1:02d}.md").write_text("\n".join(blocks[b:b + BATCH]), encoding="utf-8")
    key.write_parquet(OUT_DIR / "key.parquet")
    lines = "\n".join(",".join(map(str, r)) for r in key.rows())
    print("số cặp", len(key), "| claim đủ điều kiện", {l: sum(k[0] == l for k in triples) for l in ("ar", "de")})
    print("lệch hạng TB trong bộ đôi", round(float(np.mean([abs(x - y) for x, y in zip(*(key.filter(pl.col("group") == g).sort("claim_id")["rank"].to_list() for g in ("gold_SR", "unjudged")))])), 2))
    print("sha256 khóa", hashlib.sha256(lines.encode()).hexdigest())
    print("sha256 đề", hashlib.sha256("\n".join(blocks).encode()).hexdigest(), "| ký tự", sum(map(len, blocks)))
