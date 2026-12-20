import numpy as np,pandas as pd,json,pickle
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
T=Path('fusion/local38')
tr=pd.read_csv('data/train.csv');g=pd.factorize(tr.prompt_id)[0];y=pd.factorize(tr.model,sort=True)[0]
hold=np.random.default_rng(35123).permutation(150)[:50]
sel=json.loads((T/'selected.json').read_text())
assert sel[1]==[16,1.0,18,0]
bs=np.random.default_rng(3700).multinomial(50,np.ones(50)/50,10000)
def run(job):
 r,seed=job;rows=[];folder=T/f'b{r}'
 assert sel[2]==[.68,.10,2.,1.8]
 for k in range(5):
  with open(folder/f'result{seed}_{k}_0.pkl','rb') as f:rows+=pickle.load(f)
 ix,w,p,conf,size,agree=[np.concatenate(u,axis=-1) for u in zip(*rows)]
 assert len(rows)==120 and np.isclose(w.sum(),120) and p.max()<18
 assert all(np.allclose(np.bincount(y[row[0]],weights=row[1]),1/18) for row in rows)
 lp,v=p[:2];enh=np.where((conf<=.65)&(size<18),p[2],v);new=np.where(size<18,p[19 if r<2 else 3],v)
 m=np.bincount(g[ix],w)[hold]
 out=[]
 for name,q,u in [('enh-V4',enh,v),('new-V4',new,v),('new-enh',new,enh),('new-LP22',new,lp)]:
  a=np.bincount(g[ix],w*((q==y[ix]).astype(float)-(u==y[ix])))[hold]
  out.append([r,seed,name,a.sum()/m.sum(),*np.quantile(bs@a/(bs@m),[.025,.975]),(a.sum()-a.max())/m.sum()])
 return out
with ThreadPoolExecutor(6) as pool:df=pd.DataFrame([row for rows in pool.map(run,[(r,s) for r in range(4) for s in [18031,18079]]) for row in rows],columns=['r','seed','model','delta','lo','hi','drop_best_contribution'])
df.to_csv(T/'stress.csv',index=False)
print(df.groupby(['r','model']).delta.mean().unstack().round(6))
print(df.groupby('model').delta.agg(['min','max','mean']))
