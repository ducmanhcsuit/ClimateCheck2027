"""Số nhánh truy hồi cùng tìm thấy một abstract: liên hệ với việc có nhãn, với nhãn S/R và với top 10 cuối (cấu hình mt2, E4, OOF).
    py -3.14 scripts/paper/branch_consensus.py

Chỉ có 8 nhánh chạy đủ corpus trên máy (outputs/v5_local), không phải 16 nhánh của E4. CI 95%, bootstrap theo claim_id."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import glob,numpy as np,polars as pl
NEI="Not Enough Information"; K=["lang","claim_id","abstract_id"]
norm=lambda d:d.with_columns(pl.col("lang").cast(pl.String),pl.col("claim_id").cast(pl.String),pl.col("abstract_id").cast(pl.String))
g=norm(pl.read_parquet(glob.glob("outputs/submissions-cc27-v5.3.1-E4*/oof_gold*.parquet")[0]))
g=g.filter(pl.col("experiment")=="mt2").select(K+["gold","rank"])
rng=np.random.default_rng(27)
def ci(x,n=10000):
    x=np.asarray(x,float); b=np.concatenate([x[rng.integers(0,len(x),(1000,len(x)))].mean(1) for _ in range(n//1000)])
    return f"{x.mean():+.4f} [{np.percentile(b,2.5):+.4f}, {np.percentile(b,97.5):+.4f}] n={len(x)}"
BR={}
for f in sorted(glob.glob("outputs/v5_local/0[123]/branches/*.parquet")): BR[f.replace("\\","/").split("/")[-1][:-8]]=f
def branch(n,cut=600):
    d=norm(pl.read_parquet(BR[n],columns=["lang","claim_id","abstract_id","rank"]).filter(pl.col("rank")<=cut))
    return d.join(g.select("lang","claim_id").unique(),on=["lang","claim_id"],how="semi").rename({"rank":n})

# --- đồng thuận giữa các nhánh
C=100; ns=list(BR); u=None
for n in ns:
    x=branch(n,C); u=x if u is None else u.join(x,on=K,how="full",coalesce=True)
u=u.with_columns(pl.sum_horizontal([pl.col(n).is_not_null().cast(int) for n in ns]).alias("k")).join(g,on=K,how="left")
sr=(pl.col("gold").is_not_null()&(pl.col("gold")!=NEI))
print(f"8 nhánh, top {C}: theo số nhánh cùng tìm thấy")
print(u.group_by("k").agg(pl.len().alias("ứng viên"),pl.col("gold").is_not_null().sum().alias("có nhãn"),sr.sum().alias("SR"),(sr&(pl.col("rank")<=10)).sum().alias("SR vào top10"),(sr&(pl.col("rank")<=30)).sum().alias("SR vào top30")).sort("k").with_columns((pl.col("SR")/pl.col("ứng viên")).round(5).alias("P(SR)"),(pl.col("SR")/pl.col("có nhãn")).round(3).alias("P(SR|nhãn)"),(pl.col("SR vào top10")/pl.col("SR")).round(3).alias("tỉ lệ top10")).to_pandas().to_string(index=False))
one=u.filter(pl.col("k")==1)
print("chỉ một nhánh tìm thấy:"); 
for n in ns:
    o=one.filter(pl.col(n).is_not_null()); s=o.filter(sr); t=o.filter(pl.col(n)<=10); print(f"{n:11} ứng viên {o.height:6} SR {s.height:4} P {s.height/o.height:.4f} | hạng nhánh<=10: {t.height:5} SR {t.filter(sr).height}")
G=g.filter(pl.col("gold")!=NEI)
for n in ns: G=G.join(branch(n,C),on=K,how="left")
M=np.array([G[n].is_null().to_numpy() for n in ns],float); print("phi của lỗi trượt @100, cặp SR",M.shape[1]); print("            "+" ".join(f"{n[:9]:>9}" for n in ns))
for n,r in zip(ns,np.corrcoef(M)): print(f"{n:11} "+" ".join(f"{x:9.2f}" for x in r))
print("recall@100 mọi cặp",dict(zip(ns,(1-M.mean(1)).round(3).tolist())),"hợp",round(1-M.all(0).mean(),3))

# --- Refutes so với Supports ở top 10
d=g.filter(pl.col("gold")!=NEI).with_columns((pl.col("rank").fill_null(10**6)<=10).cast(float).alias("h"),(pl.col("gold")=="Refutes").alias("R"))
cs=d["claim_id"].unique().sort().to_list(); ix={c:i for i,c in enumerate(cs)}
for l in (["ar"],["de"],["ar","de"]):
    e=d.filter(pl.col("lang").is_in(l)); A=np.zeros((len(cs),4))
    for c,h,r in e.select("claim_id","h","R").rows(): A[ix[c],0 if r else 2]+=h; A[ix[c],1 if r else 3]+=1
    f=lambda s:s[...,0]/s[...,1]-s[...,2]/s[...,3]; b=np.array([f(A[rng.integers(0,len(A),len(A))].sum(0)) for _ in range(5000)])
    print(l,"R-S top10 theo cặp, bootstrap claim",round(f(A.sum(0)),4),np.percentile(b,[2.5,97.5]).round(4))
