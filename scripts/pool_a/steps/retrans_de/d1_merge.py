"""Ghép bản dịch DE, kiểm định dạng (số dòng, số, hashtag). Không đọc nhãn, bản AR hay NLLB."""
import json, re, sys, hashlib
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); H = Path(__file__).parent
num = lambda s: sorted(x.replace(",", ".") for x in re.findall(r"\d+(?:[.,]\d+)*", s))
for s, fs in (("train", [f"tr_{i}.txt" for i in range(1, 5)]), ("test", ["tr_test.txt"])):
    ids = json.load(open(H / f"{s}_ids.json")); src = (H / f"{s}_src.txt").read_text(encoding="utf-8").split("\n")
    rows = [l for f in fs for l in (H / f).read_text(encoding="utf-8").splitlines() if l.strip()]; assert len(ids) == len(src) == len(rows), (len(ids), len(src), len(rows)); tr = []
    for n, l in enumerate(rows, 1):
        k, t = l.split("|", 1); assert int(k) == n and t.strip(), n; tr.append(" ".join(t.split()))
    for i, (a, b) in enumerate(zip(src, tr), 1):
        if num(a) != num(b): print(s, i, "số", num(a), num(b))
        if a.count("#") != b.count("#"): print(s, i, "hashtag", a.count("#"), b.count("#"))
    p = H / f"de_{s}_claude.json"; json.dump([["de", c, t] for c, t in zip(ids, tr)], open(p, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=0)
    print(p.name, len(tr), "sha256", hashlib.sha256(p.read_bytes()).hexdigest())
