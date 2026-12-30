"""judged_bias, bước 1: rút 300 claim, mỗi claim một cặp M và một cặp Q, cộng 40 gold S/R và 40 gold NEI. Đăng ký trước: PROGRESS.md, 2026-12-25.
    py -3.14 scripts/judged_bias/sample.py        chỉ in số lượng và sha256, không in nhóm của cặp nào

Hạng tính trong 60 ứng viên Qwen đã chấm ở pool A. M: MiniLM ≤ 10 và Qwen > 20; Q: Qwen ≤ 10 và MiniLM > 20. Seed 2512.
Đề chỉ có claim gốc và abstract. Cặp M và cặp Q của một claim nằm ở hai nửa khác nhau của đề."""
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pool_a"))
from common import Data  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT, SEED, PER_LANG, GOLD, BATCH, HEAD, TAIL = ROOT / "outputs/judged_bias", 2512, 150, 20, 40, 600, 800

if __name__ == "__main__":
    assert not (OUT / "key.parquet").exists(), "mẫu đã rút, không rút lại"
    rng, d = random.Random(SEED), Data()
    mini, qwen = (np.asarray(d.X[:, d.at[c]], dtype="float64") for c in ("minilm_en", "qwen4_orig"))
    old = {(l, c, int(a)) for f in ("blind_ratings.csv", "llm_gate_ratings.csv")
           for l, c, a in pl.read_csv(ROOT / "docs/paper/data" / f).select("lang", "claim_id", "abstract_id").rows()}
    old_any = {(c, a) for _, c, a in old}
    groups, gold = {}, {"gold_SR": {}, "gold_NEI": {}}
    for g, (lang, cid) in enumerate(d.keys):
        rows = np.flatnonzero((np.asarray(d.g) == g) & ~np.isnan(qwen))
        docs = [int(a) for a in np.asarray(d.docs)[rows]]
        rank = {n: dict(zip((docs[i] for i in np.lexsort((docs, -v[rows]))), range(1, len(rows) + 1))) for n, v in (("m", mini), ("q", qwen))}
        judged = {**d.jud["ar", cid], **d.jud["de", cid]}
        free = [a for a in docs if a not in judged and (cid, a) not in old_any]
        M = [a for a in free if rank["m"][a] <= 10 and rank["q"][a] > 20]
        Q = [a for a in free if rank["q"][a] <= 10 and rank["m"][a] > 20]
        if M and Q:
            groups[lang, cid] = (M, Q, rank)
        for a in docs:
            lab = d.jud[lang, cid].get(a)
            if lab and (cid, a) not in old_any:
                gold["gold_NEI" if lab.startswith("Not") else "gold_SR"].setdefault((lang, cid), []).append((a, rank))
    used, rows, n = set(), [], {"ar": 0, "de": 0}
    keys = sorted(groups)
    rng.shuffle(keys)
    for lang, cid in keys:
        if cid in used or n[lang] == PER_LANG:
            continue
        M, Q, rank = groups[lang, cid]
        half = rng.randint(0, 1)
        rows += [(h, lang, cid, a, name, rank["m"][a], rank["q"][a]) for h, a, name in ((half, rng.choice(sorted(M)), "M"), (1 - half, rng.choice(sorted(Q)), "Q"))]
        used.add(cid)
        n[lang] += 1
    assert n == {"ar": PER_LANG, "de": PER_LANG}, n
    for name, table in gold.items():                                  # mỗi claim gold cũng chỉ dùng một lần, không trùng 300 claim trên
        for want in ("ar", "de"):
            ks = sorted(k for k in table if k[0] == want and k[1] not in used)
            for i, k in enumerate(rng.sample(ks, GOLD)):
                a, rank = rng.choice(sorted(table[k], key=lambda t: t[0]))
                rows.append((i % 2, *k, a, name, rank["m"][a], rank["q"][a]))
                used.add(k[1])
    rng.shuffle(rows)
    rows.sort(key=lambda r: r[0])
    key = pl.DataFrame([(i, *r[1:]) for i, r in enumerate(rows, 1)], schema=["item", "lang", "claim_id", "abstract_id", "group", "rank_minilm", "rank_qwen"], orient="row")
    assert len(key) == 680 and key.select("claim_id", "abstract_id").is_unique().all()
    text = dict(pl.scan_parquet(ROOT / "outputs/v5_local/00/shared/corpus.parquet").select("abstract_id", "document")
                .filter(pl.col("abstract_id").is_in(key["abstract_id"].to_list())).collect().rows())
    claim = {(a, b): c for a, b, c in pl.read_parquet(ROOT / "outputs/ceiling/bundle/claims.parquet").select("lang", "claim_id", "claim").rows()}
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = []
    for i, lang, cid, a, *_ in key.rows():
        t = " ".join(text[a].split())
        t = t if len(t) <= HEAD + TAIL else t[:HEAD] + " […] " + t[-TAIL:]
        blocks.append(f"#{i} C: {' '.join(claim[lang, cid].split())}\nA: {t}\n")
    size = len(blocks) // 2                                           # chia lô riêng trong từng nửa, không lô nào chứa cả hai nửa
    batches = [range(b, min(b + BATCH, s + size)) for s in (0, size) for b in range(s, s + size, BATCH)]
    half = {}
    for n, items in enumerate(batches, 1):
        (OUT / f"batch_{n:02d}.md").write_text("\n".join(blocks[i] for i in items), encoding="utf-8")
        for i in items:
            half.setdefault(key["claim_id"][i], set()).add(n)
    assert all(len(v) == 2 for c, v in half.items() if key.filter(pl.col("claim_id") == c).height == 2)
    key.write_parquet(OUT / "key.parquet")
    print("số cặp", len(key), "| claim đủ điều kiện", len({c for _, c in groups}), {l: sum(k[0] == l for k in groups) for l in ("ar", "de")})
    print("sha256 khóa", hashlib.sha256("\n".join(",".join(map(str, r)) for r in key.rows()).encode()).hexdigest())
    print("sha256 đề", hashlib.sha256("\n".join(blocks).encode()).hexdigest(), "| ký tự", sum(map(len, blocks)))
