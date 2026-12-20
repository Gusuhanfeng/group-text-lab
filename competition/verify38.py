import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,pickle,json,itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
T=Path('fusion/local38')
tr=pd.read_csv('data/train.csv');g=pd.factorize(tr.prompt_id)[0];y=pd.factorize(tr.model,sort=True)[0]
hold=np.random.default_rng(35123).permutation(150)[:50]
dev=np.setdiff1d(np.arange(150),hold)
grid=list(itertools.product([.68,.72,.76,.80],[.04,.10,.16],[.5,1.,2.],[1.35,1.8,2.15]))
params=list(itertools.product(range(108),[.45,.65,.85,1.],[2,4,8,18],[0,1,2]))
def work(job):
 r,seed=job;rows=[]
 for k in range(5):
  with open(T/f'b{r}/result{seed}_{k}_0.pkl','rb') as f:rows+=pickle.load(f)
 ix,w,p,conf,size,agree=[np.concatenate(u,axis=-1) for u in zip(*rows)]
 assert len(rows)==120 and np.isclose(w.sum(),120) and p.shape==(111,len(ix))
 mass=np.bincount(g[ix],w)
 mask=(p!=p[1]).any(0)
 ref=p[1,mask];t=y[ix[mask]];group=g[ix[mask]];weights=w[mask]
 def gain(q):return np.bincount(group,weights=weights*((q==t).astype(float)-(ref==t)),minlength=150)
 base=gain(p[0,mask])
 gates=[(conf[mask]<=cut)&(size[mask]<mx)&a for cut,mx,a in itertools.product([.45,.65,.85,1.],[2,4,8,18],[True,agree[mask],~agree[mask]])]
 out=[]
 for q in p[3:,mask]:
  part=weights*((q==t).astype(float)-(ref==t))
  out.extend(np.bincount(group,weights=part*u,minlength=150) for u in gates)
 return mass,base,np.stack(out),gain(np.where(conf[mask]<=.65,p[2,mask],ref))
with ThreadPoolExecutor(4) as pool:
 m,b,a,old=[np.stack(x) for x in zip(*pool.map(work,itertools.product(range(2),[18031,18079])))]
sc=a[:2,:,dev].sum(2)/m[:2,dev].sum(1)[:,None]
crit=sc.mean(0)+sc.min(0)*.75
i=int(crit.argmax())
(T/'selected.json').write_text(json.dumps([i,params[i],grid[params[i][0]]]))
pd.DataFrame(dict(config=list(map(str,params)),split1=sc[0],split2=sc[1],criterion=crit)).to_csv(T/'dev.csv')
print(len(params),i,params[i],grid[params[i][0]],sc[:,i])
bs=np.random.default_rng(37).multinomial(50,np.ones(50)/50,10000)
out=[]
for name,u in [('enhanced vs V4',old),('tuned vs enhanced',a[:,i]-old),('V4 vs LP22',-b),('tuned vs V4',a[:,i]),('tuned vs LP22',a[:,i]-b)]:
 x=u[:,hold];d=m[:,hold]
 z=(x@bs.T)/(d@bs.T)
 lo,hi=np.quantile(z.mean(0),[.025,.975])
 gain=x.sum(1)/d.sum(1)
 out.append([name,*gain,gain.mean(),lo,hi])
df=pd.DataFrame(out,columns=['comparison','A1','A2','B1','B2','mean','lo','hi'])
df.to_csv(T/'check.csv',index=False)
print(df.round(6).to_string(index=False))
np.savez(T/'paired.npz',mass=m,lp=b,joint=a[:,i],hold=hold)
