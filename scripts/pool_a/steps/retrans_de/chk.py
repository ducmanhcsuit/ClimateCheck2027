import sys; sys.stdout.reconfigure(encoding="utf-8")
from common import *
d=Data(); L=lambda p: tuple(sum(np.load(str(p)%f)[k] for f in range(5)) for k in ("ltr","lr"))
b1,b2=L(CACHE/"t1_claude_addcheap_f%d.npz"),L(CACHE/"t1_s2_addcheap_f%d.npz"); m1,m2=L(OUTC/"t1_main_27_f%d.npz"),L(OUTC/"t1_main_32_f%d.npz")
print("logreg hai bo giong nhau: moc",np.abs(b1[1]-b2[1]).max(),"main",np.abs(m1[1]-m2[1]).max())
for n,(x,y) in {"moc":(b1,b2),"main":(m1,m2)}.items():
    show(d,n+" 27-31",t1(d,pct(d,x[0])+pct(d,x[1]))); show(d,n+" 32-36",t1(d,pct(d,y[0])+pct(d,y[1]))); show(d,n+" 10 seed",t1(d,pct(d,(x[0]+y[0])/2)+pct(d,x[1])))
