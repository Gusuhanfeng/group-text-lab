from pathlib import Path
import numpy as np, pandas as pd,pickle
from concurrent.futures import ThreadPoolExecutor
T=Path('fusion/local38')
tr=pd.read_csv('data/train.csv')
g=pd.factorize(tr.prompt_id)[0];y=pd.factorize(tr.model,sort=True)[0]
hold=np.random.default_rng(35123).permutation(150)[:50]
def contributions(job):
 r,s=job; a=np.zeros((4,150))
 for k in range(5):
  with open(T/f'b{r}/result{s}_{k}_0.pkl','rb') as f:rows=pickle.load(f)
  for ix,w,p,conf,size,agree in rows:
   lp,base=p[:2];enh=np.where(conf<=.65,p[2],base);alt=np.where(size<18,p[19 if r<2 else 3],base)
   for j,v in enumerate([np.ones(len(w)),base==y[ix],enh==y[ix],alt==y[ix]]):
    a[j]+=np.bincount(g[ix],weights=w*v,minlength=150)
 return a[:,hold]
with ThreadPoolExecutor(6) as pool:parts=np.stack(list(pool.map(contributions,[(r,s) for r in range(4) for s in [18031,18079]])))
bs=np.random.default_rng(380).multinomial(50,np.ones(50)/50,20000)
m=parts[:,0];out=[]
for i,j,label in [(2,1,'V5 - V4'),(3,1,'tuned - V4'),(3,2,'tuned - V5')]:
 d=parts[:,i]-parts[:,j]
 x=(d/m.sum(1)[:,None]).mean(0)
 z=((d@bs.T)/(m@bs.T)).mean(0)
 out.append([label,x.sum(),*np.quantile(z,[.025,.975]),x.sum()-x.max(),(x>1e-9).sum(),(x< -1e-9).sum()])
df=pd.DataFrame(out,columns=['test','gain','low','high','minus_largest_contribution','better','worse'])
df.to_csv(T/'summary.csv',index=False);print(df.round(6).to_string(index=False))
