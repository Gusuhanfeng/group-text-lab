import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,pickle,json,itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
T=Path('fusion/local36')
tr=pd.read_csv('data/train.csv');g=pd.factorize(tr.prompt_id)[0];y=pd.factorize(tr.model,sort=True)[0]
hold=np.random.default_rng(35123).permutation(150)[:50];dev=np.setdiff1d(np.arange(150),hold)
grid=json.loads((T/'grid.json').read_text())
def read(job):
 r,seed,v=job;rows=[]
 for k in range(5):
  with open(T/f'{r}_{seed}_{k}_{v}.pkl','rb') as f:rows+=pickle.load(f)
 ix,w,p,old,agree,conf,size,trust=[np.concatenate(col,axis=-1) for col in zip(*rows)]
 assert np.isclose(w.sum(),120) and len(rows)==120
 assert np.array_equal(p[grid.index([1.,1.,1.,0])],old[0])
 ref,j,d,s=old
 mask=(p!=ref).any(0)|(old!=ref).any(0)
 mass=np.bincount(g[ix],w,minlength=150)
 return mass,g[ix][mask],w[mask],p[:,mask],old[:,mask],agree[mask],conf[mask],size[mask],trust[mask],y[ix[mask]]
pool=ThreadPoolExecutor(6)
data=list(pool.map(read,itertools.product(range(2),[18031,18079],range(3))))
mass=np.stack([x[0] for x in data])
def score(data):
 _,group,w,p,old,agree,conf,size,trust,t=data
 ref,j,d,s=old
 base=(ref==t).astype(float)
 def gain(pred):return np.bincount(group,weights=w*((pred==t)-base),minlength=150)
 if not combos:return np.stack([gain(u) for u in p])

 out=[]
 for a in short:
  u=p[a]
  for thresh in [.25,.5,.7,.85]:
   for maxconf in [.4,.65,.85,1.]:
    for sizecut in [3,6,12,18]:
     trustok=(trust>=thresh)&(size<=sizecut)&(conf<=maxconf)
     pred=np.where(trustok,u,ref)
     out.append(gain(pred))
     out.append(gain(np.where(trustok & ((u==j)|(u==d)|(u==s)),u,ref)))
     out.append(gain(np.where(trustok & (u==ref)&(s==d),s,pred)))
     out.append(gain(np.where(trustok & (u==ref)&~agree,s,pred)))
     out.append(gain(np.where(trustok & (u==ref)&agree,d,pred)))
 return np.stack(out)
def screen(labels):
 a=np.stack(list(pool.map(score,data)))
 z=a[:6,:,dev].sum(2)/mass[:6,dev].sum(1)[:,None]
 df=pd.DataFrame(dict(label=list(map(str,labels)),mean=z.mean(0),worst=z.min(0)))
 df['crit']=df['mean']+.75*df.worst
 return a,df
combos=[]
a,df=screen(grid)
short=[]
for i in df.sort_values('crit',ascending=False).index:
 if all(not np.array_equal(a[:6,i,dev],a[:6,j,dev]) for j in short):short.append(i)
 if len(short)==16:break
df.to_csv(T/'joint.csv')
combos=list(itertools.product(short,[.25,.5,.7,.85],[.4,.65,.85,1.],[3,6,12,18],range(5)))
b,cf=screen(combos);cf.to_csv(T/'combos.csv')
win=cf[[x[-1]>0 for x in combos]].crit.idxmax()
chosen=[('joint',grid[short[0]],a[:,short[0]]),('mix',combos[win],b[:,win])]
(T/'freeze.json').write_text(json.dumps([(n,k) for n,k,v in chosen]))
bs=np.random.default_rng(360).multinomial(50,np.ones(50)/50,10000)
out=[]
for name,config,val in chosen:
 for r in range(2):
  l=slice(6*r,6*r+6);x=val[l][:,hold];m=mass[l][:,hold]
  z=x.sum(1)/m.sum(1);lo,hi=np.quantile(((x@bs.T)/(m@bs.T)).mean(0),[.025,.975])
  out.append([name,config,r,z.mean(),lo,hi,*z])
df=pd.DataFrame(out,columns=['type','config','repeat','gain','lo','hi','q1','normal1','weak1','q2','normal2','weak2'])
df.to_csv(T/'check.csv',index=False)
print(df.round(6).to_string(index=False))
np.savez(T/'parts.npz',mass=mass,hold=hold,**{n:v for n,k,v in chosen})
