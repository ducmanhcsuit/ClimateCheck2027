"""Đo OOF Task 1 của ranker v4 (prior + 5 seed + ensemble) so với ltr_ft_nliFT của v3. Chạy từ thư mục gốc repo."""
import sys, pickle, json; sys.path.insert(0,'notebooks/archive/v4_src/offline')
from experiments import *
import pandas as pd
d=Data('outputs/results (1)/v3_store/features.parquet','data/raw','outputs/results (1)/cc27-cache')
C=list(d.F.columns)
G=lambda p: [c for c in C if c.startswith(p)]
FT=[c for c in C if c.startswith(('rank_','score_','pool_'))]+['n_top50','abs_len','title_len','meta_cites','lang_ar']+G('bge0_')+G('minilm_')+G('qwen4_')+G('nli0_')+G('bgeft_')+G('nliFT_')
ff=FoldFeatures(d,20)
S5=(27,28,29,30,31)
res={}
R=lambda s: pd.Series(s).groupby(d.gids).rank(pct=True).to_numpy()
sc={}
sc['ltr']=run(d,FT); evaluate(d,sc['ltr'],'ltr_ft_nliFT (v3)',res)
sc['ltr_s5']=run(d,FT,seeds=S5); evaluate(d,sc['ltr_s5'],'ltr_ft_nliFT_s5',res)
sc['ltrP_s5']=run(d,FT,fold_feats=ff,seeds=S5); evaluate(d,sc['ltrP_s5'],'ltr_prior_s5',res)
sc['lrP']=run(d,FT,ranker='logreg',fold_feats=ff); evaluate(d,sc['lrP'],'logreg_prior',res)
sc['ltrPSR_s5']=run(d,FT,fold_feats=ff,seeds=S5,label='SR'); evaluate(d,sc['ltrPSR_s5'],'ltr_prior_SR_s5',res)
evaluate(d,R(sc['ltrP_s5'])+R(sc['lrP']),'E1 ltrP_s5+logregP',res)
evaluate(d,R(sc['ltrP_s5'])+R(sc['lrP'])+R(sc['ltrPSR_s5']),'E2 E1+ltrPSR_s5',res)
for n in list(res):
    if n!='ltr_ft_nliFT (v3)': print(n, bootstrap(res,n,'ltr_ft_nliFT (v3)'))
json.dump({n:{'A':r['A'],'B':r['B']} for n,r in res.items()}, open('outputs/v4_offline/final_ens.json','w'), indent=1)
pickle.dump(sc, open('outputs/v4_offline/final_ens.scores.pkl','wb'))
