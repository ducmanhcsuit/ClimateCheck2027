import glob,random,sys,polars as pl
sys.stdout.reconfigure(encoding='utf-8')
S=sys.argv[1]; R='outputs/'
K=['lang','claim_id','abstract_id']; L=R+'v5_local/'
one=lambda t,s:pl.scan_parquet(glob.glob(f'{R}submissions-cc27-{t}-*Z/{s}-*.parquet')[0])
J=pl.read_parquet(L+'00/shared/judgments.parquet'); C=pl.read_parquet(L+'00/shared/claims.parquet')
g=J
for t,n in (('v5.2.0-E4','E4'),('v5.1.0-V44','V44'),('v5.1.0-E1','E1'),('v5.1.0-E5_control','E5c')):
    x=one(t,'oof_gold').filter(pl.col('experiment')=='v4_ens_br_llm').select(*K,pl.col('rank').alias('final_'+n)).collect()
    assert len(x)==len(J); g=g.join(x,on=K,how='left')
for p in sorted(glob.glob(L+'0[123]/branches/*.parquet')):
    b=p.replace('\\','/').split('/')[-1][:-8]
    x=pl.scan_parquet(p).select(pl.col('lang').cast(pl.String),'claim_id','abstract_id',pl.col('rank').alias('br_'+b)).join(J.lazy().select(K),on=K,how='semi').collect()
    g=g.join(x,on=K,how='left')
g=g.join(C.select('lang','claim_id','fold'),on=['lang','claim_id'],how='left')
g.write_parquet(S+'/bundle/gold_master.parquet')
top=one('v5.2.0-E4','oof_top10').filter(pl.col('experiment')=='v4_ens_br_llm').drop('experiment').collect()
top.write_parquet(S+'/bundle/top10_E4.parquet')
C.write_parquet(S+'/bundle/claims.parquet')
rng=random.Random(27); sr=['Supports','Refutes']
hasgold=set(J.filter(pl.col('label').is_in(sr))['claim_id'])
T=top.filter(pl.col('claim_id').is_in(list(hasgold))).sort(K)
un=T.filter(pl.col('gold').is_null()); G=g.filter(pl.col('label').is_in(sr)).sort(K)
deep=pl.scan_parquet(L+'01/branches/bm25.parquet').filter(pl.col('rank').is_between(300,600)).select(pl.col('lang').cast(pl.String),'claim_id','abstract_id').collect().filter(pl.col('claim_id').is_in(list(hasgold))).join(J,on=K,how='anti').sort(K)
def take(d,n,s):
    r=d.select(K).unique(['claim_id'],keep='any',maintain_order=True).rows() if len(d)<n else [tuple(x) for x in rng.sample(d.select(K).rows(),n)]
    return [(s,)+tuple(x) for x in r]
rows=(take(un.filter(pl.col('rank')<=5),50,'unj_1_5')+take(un.filter(pl.col('rank')>5),40,'unj_6_10')
 +take(G.filter(pl.col('final_E4')<=10),25,'gold_top10')+take(G.filter(pl.col('final_E4')>30),20,'gold_deep')+take(G.filter(pl.col('final_E4').is_null()),20,'gold_outpool')
 +take(g.filter(pl.col('label')=='Not Enough Information').sort(K),20,'gold_nei')+take(deep,25,'neg_deep'))
need=set(J['abstract_id'])|set(top['abstract_id'])|{r[3] for r in rows}
D=pl.scan_parquet(L+'00/shared/corpus.parquet').filter(pl.col('abstract_id').is_in(list(need))).collect(engine='streaming')
D.write_parquet(S+'/bundle/docs_small.parquet')
rng.shuffle(rows); doc=dict(zip(D['abstract_id'],D['document'])); en={(a,b):(c,e) for a,b,c,e in C.select('lang','claim_id','claim','claim_en').rows()}
pl.DataFrame([(i,)+r for i,r in enumerate(rows,1)],schema=['item','stratum',*K],orient='row').write_parquet(S+'/private/blind_key.parquet')
for part in (0,1):
    with open(f'{S}/agentD/blind_{part+1}.md','w',encoding='utf-8') as f:
        for i,r in list(enumerate(rows,1))[part*100:(part+1)*100]:
            c,e=en[r[1],r[2]]; f.write(f'## item {i} [{r[1]}]\nCLAIM: {c}\nMT-EN: {e}\nABSTRACT: {doc[r[3]][:1600]}\n\n')
print(len(rows),D.shape,g.shape); print(g.filter(pl.col('label').is_in(sr)).group_by('lang').agg(pl.len(),*(pl.col('final_'+n).is_null().sum().alias('miss_'+n) for n in('E4','V44','E1','E5c')),(pl.col('final_E4')<=10).sum().alias('top10')))
