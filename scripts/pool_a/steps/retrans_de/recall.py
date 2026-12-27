"""Recall DE (train, claim có S/R) từng nhánh: NLLB so với bản dịch DE thứ hai. Tham khảo, không dùng để nhận."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
from rlib import *
cfg, sh = setup(); de = [k for k in sh.train if k[0] == "de" and sh.gold(k)]; new = {}
for w in ("bm25", "dense"): new |= pickle.load(open(Path(__file__).parent / f"cache/br_{w}.pkl", "rb"))
rng = np.random.default_rng(27); W = rng.multinomial(len(de), np.full(len(de), 1 / len(de)), 10000) / len(de)
ci = lambda x: "%+.4f [%+.4f, %+.4f]" % (x.mean(), *np.percentile(W @ x, [5, 95]))
rec = lambda br, c: np.array([len(set(br[k][0][:c]) & sh.gold(k)) / len(sh.gold(k)) for k in de])
for n in ("bm25", "bm25_rare", "e5_en", "jina_en"):
    g = pl.read_parquet(ROOT / f"outputs/v5_local/{'01' if 'bm25' in n else '02'}/branches/{n}.parquet", columns=["lang", "claim_id", "abstract_id", "rank"]).with_columns(pl.col("lang").cast(pl.String)).filter((pl.col("lang") == "de") & pl.col("claim_id").is_in([k[1] for k in de])).sort("claim_id", "rank").group_by("lang", "claim_id", maintain_order=True).agg("abstract_id")
    old = {k: ([], []) for k in de} | {(l, c): ([sh.row_of[x] for x in a], []) for l, c, a in g.rows()}; cl = new["claude", n]
    for c in (100, 600): o, m = rec(old, c), rec(cl, c); print(f"{n:9} @{c} NLLB {o.mean():.4f} mới {m.mean():.4f} Δ {ci(m - o)}")
print(len(de), "claim")
