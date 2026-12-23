"""Phễu OOF khi đổi pool: cặp S/R mới vào pool nằm ở hạng nào, và bao nhiêu abstract đổi chỗ ở top 10 có nhãn.
    python scripts/paper/pool_funnel.py [pool mốc] [pool mới]     mặc định: V44 E4 (đọc oof_gold/oof_top10 trong outputs/submissions-cc27-v5.0.0-<pool>-*Z)"""
import glob,sys,numpy as np,pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width",220,"display.max_columns",30)
OLD,NEW=sys.argv[1:3] if len(sys.argv)>2 else ("V44","E4")
f=lambda t,s:pd.read_parquet(glob.glob(f"outputs/submissions-cc27-v5.0.0-{t}-*Z/{s}-*.parquet")[0])
g={t:f(t,"oof_gold") for t in(OLD,NEW)}; top={t:f(t,"oof_top10") for t in g}
K=["lang","claim_id","abstract_id"]
for name in("v4_ens","ltr_v4","logreg_v4","rrf_v2_qwen"):
    a,b=(x[x.experiment==name] for x in(g[OLD],g[NEW]))
    m=a[K+["gold","rank"]].merge(b[K+["rank"]],on=K,suffixes=("_v","_e")); assert len(m)==len(a)==len(b)
    s=m[m.gold!="Not Enough Information"]
    bins=lambda r:pd.cut(r.astype(float).fillna(9999),[0,2,5,10,30,60,100,600,1e5],labels=["1-2","3-5","6-10","11-30","31-60","61-100",">100","ngoài pool"])
    print("\n##",name,"cặp S/R",len(s)); print(pd.crosstab(bins(s.rank_v),bins(s.rank_e),margins=True))
    new=s[s.rank_v.isna()&s.rank_e.notna()]; print("mới vào pool",len(new),"rơi khỏi",(s.rank_v.notna()&s.rank_e.isna()).sum(),"hạng trung vị mới",new.rank_e.median(), "top10",(new.rank_e<=10).sum(),"top30",(new.rank_e<=30).sum())
    ta,tb=(x[x.experiment==name][K+["rank"]] for x in(top[OLD],top[NEW]))
    j=set(map(tuple,a[K].values)); r=set(map(tuple,s[K].values))
    A,B=set(map(tuple,ta[K].values)),set(map(tuple,tb[K].values))
    ent,ex=B-A,A-B
    for n,z in(("top10 "+OLD,A),("top10 "+NEW,B),("vào top10",ent),("ra khỏi top10",ex)): print(f"{n}: {len(z)}  có nhãn {len(z&j)} ({len(z&j)/len(z):.1%})  S/R {len(z&r)} ({len(z&r)/len(z):.1%})")
