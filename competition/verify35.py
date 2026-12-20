import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,json,pickle,itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
T=Path('fusion/local35')
tr=pd.read_csv('data/train.csv');group=pd.factorize(tr.prompt_id)[0];y=pd.factorize(tr.model,sort=True)[0]
hold=np.random.default_rng(35123).permutation(150)[:50];dev=np.setdiff1d(np.arange(150),hold)
grid=json.loads((T/'grid.json').read_text())
keys=[s+str(v) for s,ls in grid.items() for v in ls]
def read(job):
 seed,view=job
 rows=[]
 for k in range(5):
  with open(T/f'pred{seed}_{k}_{view}.pkl','rb') as f:rows.extend(pickle.load(f))
 assert len(rows)==120
 ix,w,p=[np.concatenate(u,axis=-1) for u in zip(*rows)]
 assert len(p)==len(keys) and np.isclose(w.sum(),120)
 return group[ix],w,p,y[ix]
pool=ThreadPoolExecutor(6)
data=list(pool.map(read,itertools.product([18031,18079],range(3))))
def evaluate(job):
 g,w,p,t=job
 mass=np.bincount(g,w)
 base=(p[0]==t).astype(float)
 assert np.all(mass>0)
 scores=[np.bincount(g,w*((v==t)-base)) for v in p]
 if combos:
  sub=np.unique(combos)
  mask=(p[sub]!=p[0]).any(0)
  q=p[:,mask];truth=t[mask];base=base[mask];gm=g[mask];wm=w[mask]
  for a,b,c in combos:
   v=np.where(q[a]!=q[0],q[a],np.where(q[b]!=q[0],q[b],q[c]))
   scores.append(np.bincount(gm,wm*((v==truth)-base),minlength=150))
 return np.stack(scores),mass
def screen():
 global gain,mass
 result=list(pool.map(evaluate,data))
 gain,mass=[np.stack(r) for r in zip(*result)]
 d=gain[:,:,dev].sum(2)/mass[:,dev].sum(1)[:,None]
 df=pd.DataFrame(dict(name=keys,mean=d.mean(0),worst=d.min(0)))
 df['criterion']=df['mean']+.5*df.worst
 return df
combos=[]
df=screen()
best=[]
for kind in grid:
 order=df[(df.index>0)&df.name.str.startswith(kind)].sort_values('criterion',ascending=False).index
 best.append(list(order[:12]))
combos=[p for ids in itertools.product(*best) for p in itertools.permutations(ids)]
keys+=['mix'+str(p) for p in combos]
df=screen()
df.to_csv(T/'screen.csv')
chosen=[b[0] for b in best]+[df.iloc[360:].criterion.idxmax()]
(T/'freeze.json').write_text(json.dumps([int(i) for i in chosen]))
bs=np.random.default_rng(35555).multinomial(50,np.ones(50)/50,10000)
out=[]
for i in chosen:
 a=gain[:,i,:][:,hold];m=mass[:,hold]
 u=a.sum(1)/m.sum(1)
 z=((a@bs.T)/(m@bs.T)).mean(0)
 low,hi=np.quantile(z,[.025,.975])
 out.append([i,keys[i],df.loc[i,'mean'],u.mean(),low,hi,*u])
check=pd.DataFrame(out,columns=['id','config','dev','check','lo','hi','q1','normal1','weak1','q2','normal2','weak2'])
print(len(df),check.round(6).to_string(index=False))
check.to_csv(T/'check.csv',index=False)
np.savez(T/'verify.npz',gain=gain[:,chosen],mass=mass,hold=hold)
