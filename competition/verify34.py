import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd,itertools
from concurrent.futures import ThreadPoolExecutor
T=Path('fusion/local34/strict')
tr=pd.read_csv('data/train.csv')
group=pd.factorize(tr.prompt_id)[0]
y,names=pd.factorize(tr.model,sort=True)
hold=np.random.default_rng(34112).permutation(150)[:50]
dev=np.setdiff1d(np.arange(150),hold)
modes=['qwenmatched','weakmatched','latematched']
seeds=[18031,18079]
def scan(seed):
 data=[]
 for k in range(5):
  with np.load(T/f'fold{seed}_{k}.npz') as z:data.append(dict(z))
 r,h,s,m=[np.concatenate([d[key] for d in data]) for key in ('r','H','same','mode')]
 ix,a,c=r[:,[0,2,3]].astype(int).T
 gap,v=r[:,4:6].T
 w=r[:,1]/80
 ref=np.where(s&(abs(gap-.44*v)<=.35),h[:,0],v)
 base=np.where(gap<.44*ref,c,a)
 for j,mode in enumerate(modes):
  path=Path('fusion/local33')/mode
  target=np.load(path/f'baseline{seed}.npy')+pd.read_csv(path/f'scan{seed}.csv',index_col=0).loc['10100_0.44_0.35_0','gain']
  assert np.isclose(w[m==j].sum(),1) and abs(w[m==j]@(base[m==j]==y[ix[m==j]])-target)<1e-8
 mask=(r[:,6]>0)&((a==y[ix])|(c==y[ix]))
 mass=np.bincount(m*150+group[ix],weights=w,minlength=450).reshape(3,150)
 idx=(m*150+group[ix])[mask]
 wt=w[mask]*np.where(c[mask]==y[ix[mask]],1.,-1.)
 v,ref,h,s,gap,flip=[u[mask] for u in (v,ref,h,s,gap,base==c)]
 h=np.c_[h,np.median(h[:,1:],1),h[:,[1,2,3,4,5]].mean(1)]
 out={}
 for i,scope,alpha,cut,scale in itertools.product(range(1,h.shape[1]),['same','all','cross'],[.2,.4,.65,1.],[.2,.5,1.,2.],[.25,.44,.7]):
  use=(s if scope=='same' else ~s if scope=='cross' else True)&(abs(gap-.44*v)<=cut)
  alt=np.where(use,gap<.44*(1-alpha)*ref+scale*alpha*h[:,i],flip)
  delta=wt*(alt.astype(float)-flip)
  out[f'{i}_{scope}_{alpha}_{cut}_{scale}']=np.bincount(idx,weights=delta,minlength=450).reshape(3,150)
 return out,mass
with ThreadPoolExecutor(2) as pool:results=list(pool.map(scan,seeds))
keys=list(results[0][0])
gain=np.stack([np.stack(list(o.values())) for o,m in results],1)
mass=np.stack([m for o,m in results])
def score(ids):return gain[:,:,:,ids].sum(-1)/mass[:,:,ids].sum(-1)
d=score(dev)
df=pd.DataFrame(dict(mean=d.mean((1,2)),worst=d.min((1,2))),index=keys)
df['criterion']=df['mean']+.5*df.worst
df.to_csv(T/'screen.csv')
win=(T.parent/'freeze.txt').read_text()
(T/'freeze.txt').write_text(win)
i=keys.index(win)
u=score(hold)[i]
bs=np.random.default_rng(343).multinomial(50,np.ones(50)/50,10000)
z=((gain[i][:,:,hold]@bs.T)/(mass[:,:,hold]@bs.T)).mean((0,1))
print(len(keys),win,'dev',d[i],'check',u,'mean',u.mean(),'CI',np.quantile(z,[.025,.975]))
pd.DataFrame(dict(dev=d[i].flatten(),check=u.flatten()),index=[str(seed)+'_'+mode for seed in seeds for mode in modes]).to_csv(T/'check.csv')
np.savez(T/'paired.npz',hold=hold,gain=gain[i],mass=mass,bootstrap=z)
