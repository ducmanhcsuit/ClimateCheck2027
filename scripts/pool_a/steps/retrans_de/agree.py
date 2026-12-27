"""Thăm dò (không đăng ký trước): claim mà các ranker bất đồng ở hạng 1 có T1 thấp hơn không? Mốc mt2, pool A, 658 claim S/R mỗi ngôn ngữ."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
from common import *
d=Data(); L=lambda p: tuple(sum(np.load(str(p)%f)[k] for f in range(5)) for k in ("ltr","lr"))
a,b=L(CACHE/"t1_claude_addcheap_f%d.npz"),L(CACHE/"t1_s2_addcheap_f%d.npz"); s=pct(d,(a[0]+b[0])/2)+pct(d,a[1]); per=t1(d,s)
per=np.asarray(per); print("t1 shape",per.shape)
def top(x,k): 
    x=np.nan_to_num(np.asarray(x,float),nan=-1e9).reshape(d.G,-1); return np.argsort(-x,1,kind="stable")[:,:k]
sig={"ens":s,"lgbm":a[0],"logreg":a[1],"bgeft":d.col(["bgeft_en"])[:,0],"minilm":d.col(["minilm_en"])[:,0],"e5":d.col(["score_dense_nllb13"])[:,0] if "score_dense_nllb13" in d.at else None,"qwen":d.col(["qwen4_orig"])[:,0] if "qwen4_orig" in d.at else None}
sig={k:v for k,v in sig.items() if v is not None}; T={k:top(v,10) for k,v in sig.items()}
score=per[:,4] if per.ndim==2 else per; ok=~np.isnan(score); ar=d.is_ar
rng=np.random.default_rng(27)
def show2(n,m):
    for l,mask in (("ar",ar),("de",~ar)):
        g=ok&mask; x,y=score[g&m],score[g&~m]; bt=[rng.choice(x,len(x)).mean()-rng.choice(y,len(y)).mean() for _ in range(4000)]
        print(f"{n:26}{l}  đồng ý {len(x)/(len(x)+len(y)):.2f}  T1 đồng ý {x.mean():.3f}  bất đồng {y.mean():.3f}  hiệu {x.mean()-y.mean():+.3f} [{np.percentile(bt,2.5):+.3f}, {np.percentile(bt,97.5):+.3f}]")
for p,q in (("bgeft","e5"),("bgeft","qwen"),("lgbm","logreg"),("bgeft","ens"),("qwen","ens")):
    if p in T and q in T: show2(f"hạng 1: {p} = {q}",T[p][:,0]==T[q][:,0])
