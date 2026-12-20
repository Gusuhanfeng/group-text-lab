import numpy as np,pandas as pd
from pathlib import Path
out=Path("fusion/local56")
out.mkdir(exist_ok=True)
hold=np.random.default_rng(35123).permutation(150)[:50]
rows=[];stats=[]
for r in [54,55]:
 root=Path(f"fusion/local{r}")
 tab=pd.read_csv(root/'summary.csv')
 for mode in ['sparse','medium','dense','bimodal']:
  j=tab.index[tab.source==mode+'_rank080'][0]
  base=tab.index[tab.source==mode+'_full'][0]
  for sample,ids in [('review',hold),('dev',np.setdiff1d(np.arange(150),hold))]:
   if sample=='dev' and r==54:continue
   combined=[]
   for seed in (18031,18079):
    folds=[]
    for k in range(5):
     with np.load(root/f'{seed}_{k}.npz') as f:
      x=f['gain'];m=f['mass']
      assert np.allclose(m[base],m[j]) and np.allclose(x[base,0],x[j,0])
      a=x[j,1]
      block=np.stack([a,a-x[j,0],a-x[base,1],m[j]])[:,ids]
      folds.append(block)
      d=block.sum(1)
      rows.append([r,mode,sample,seed,k,*list(d[:3]/d[3])])
    combined.append(np.sum(folds,0))
   z=np.stack(combined)
   bs=np.random.default_rng(56).multinomial(len(ids),np.ones(len(ids))/len(ids),10000)
   for i,key in enumerate(('vsV4','vsLP22','vsV6')):
    def metric(f):return np.mean(f[:,i].sum(1)/f[:,3].sum(1))
    val=metric(z)
    if sample=='review':assert np.isclose(val,tab.loc[j,key])
    cut=np.argsort((z[:,i]/z[:,3].sum(1)[:,None]).mean(0))[:-5]
    ci=np.quantile(((z[:,i]@bs.T)/(z[:,3]@bs.T)).mean(0),[.025,.975])
    stats.append([r,mode,sample,key,val,*ci,metric(z[:,:,cut]),sum(x[5+i]>0 for x in rows[-10:])])
pd.DataFrame(rows,columns=['round','density','sample','seed','fold','vsV4','vsLP22','vsV6']).to_csv(out/'folds.csv',index=False)
s=pd.DataFrame(stats,columns=['round','density','sample','ref','delta','lo','hi','drop5','wins10'])
s.to_csv(out/'stability.csv',index=False)
print(s[(s['round']==55)&(s['sample']=='review')].round(5).to_string(index=False))
