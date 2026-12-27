import sys, json; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, "../agentC")
import gpu_lib as L
ids = json.load(open("ar_ids.json")); src = dict(zip(ids, open("ar_src.txt", encoding="utf-8").read().splitlines()))
d = {(l, c): t for l, c, t in json.load(open("cache/qwen06_tr.json", encoding="utf-8"))}; m = [c for c in ids if not d.get(("ar", c))]
for c, t in zip(m, L.translate([src[c] for c in m])): d["ar", c] = t
json.dump([["ar", c, d["ar", c]] for c in ids], open("cache/qwen06_ar.json", "w", encoding="utf-8"), ensure_ascii=False); print(len(m), "rỗng:", sum(not d["ar", c] for c in ids))
