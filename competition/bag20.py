from spec20 import *
import sys
ftmode=len(sys.argv)>2
out=d20/('bag'+str(seed))
out.mkdir(exist_ok=True)
limits=[.08,.2,.45,.9,1.8,100.]
weights=[.025,.06,.13,.27,.55,1.1,2.2,5.]
types=['binary','hard','mined','contrast']+(['ft','consensus'] if ftmode else [])
def heads(key):
 a,b=foldlist18[key]
 h={}
 for prefix in (['k','ft'] if ftmode else ['k']):
  with load(d20/f'{prefix}{seed}_{key}.npz') as f:
   assert np.array_equal(f['ix'],b)
   for k in f.files:
    if k=='ix':continue
    h[('ft_'+k if prefix=='ft' else k)]=f[k]
 if ftmode:
  votes=np.stack([np.mean([np.sign(v) for k,v in h.items() if k.startswith(kind+'_')],0) for kind in types[:-1]])
  for j,subset in enumerate([[0,1,2,3,4],[0,3,4],[0,2,3],[1,2,4]]):
   for level in [.2,.5,.75]:
    x=votes[subset]
    h[f'consensus_{j}_{level}']=np.where(x.min(0)>=level,x.mean(0),np.where(x.max(0)<=-level,x.mean(0),0))
 return h
cols=list(heads('0'))
cfg=list(itertools.product(cols,limits,weights))
ids={t:np.array([j for j,c in enumerate(cfg) if c[0].startswith(t+'_')]) for t in types}
ids['best']=np.arange(len(cfg))
def evaluate(key,locks=None):
 a,b=foldlist18[key]
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 h=heads(key);assert list(h)==cols
 H=np.stack(list(h.values()))
 assert np.isfinite(H).all()
 rec=[];raw=[]
 for j,(c,e) in enumerate(pairs):
  m=(y[b]==c)|(y[b]==e)
  raw.append(((H[:,m,j]>0)==(y[b[m]]==c)).mean(axis=1))
 for f in sorted(d20.glob(f'b{seed}_{key}_*.npz')):
  scene=f.stem.split('_')[-1]
  with load(f) as z:ix,u,v,gap=[z[k] for k in ['ix','u','v','gap']]
  t=y[ix];w=1/(18*np.bincount(t)[t])
  pair=pairmap[u,v];m=np.flatnonzero(pair>=0);p=pair[m]
  inc=w[m]*((t[m]==v[m]).astype(float)-(t[m]==u[m]))
  assert (loc[ix]>=0).all()
  diff=H[:,loc[ix[m]],p]*np.where(u[m]<v[m],-1,1)
  valid=((gap[m]<np.array(limits)[:,None,None])&(gap[m]<diff[:,None,None,:]*np.array(weights)[:,None])).reshape(len(cfg),len(m))
  scores=np.zeros((len(pairs),len(cfg)))
  for j in range(len(pairs)):
   i=np.flatnonzero((p==j)&(inc!=0))
   if len(i):scores[j]=valid[:,i]@inc[i]
  if locks is not None:
   changes=np.stack([(alpha@valid)>=threshold for alpha,threshold in locks])
   ans=np.tile(u,(len(locks),1))
   ans[:,m]=np.where(changes,v[m],u[m])
   gains=((ans==t).astype(float)-(u==t))@w

   np.savez(out/('check_'+f.stem.split('_',1)[1]+'.npz'),ix=ix,ref=u,pred=ans,pair=pair)
   rec.append((scene,gains))
  else:rec.append((scene,scores))
 assert len(rec)==(7 if locks is None else 19)
 return np.stack([np.mean([s for r,s in rec if r==sc],0) for sc in scenes]),np.stack(raw)
labels=[f'{name}_{top}_{pct}' for name in ('best','mined','contrast','ft') for top in (20,100) for pct in (35,60,85)]
locks={};details={}
with ThreadPoolExecutor(3) as pool:
 for i in range(5):
  d=np.concatenate([x[0] for x in pool.map(evaluate,[f'{i}-{j}' for j in range(3)])])
  avg=d.mean(0);sd=d.std(0);rank=avg-.3*sd
  tot=d.sum(1)
  idx=ids['best']
  ls=[]
  for family in ('best','mined','contrast','ft'):
   for top in (20,100):
    votes=np.zeros(len(cfg))
    for cut in range(3):
     x=np.delete(tot.reshape(3,7,-1),cut,axis=0).reshape(14,-1)
     idx=ids[family]
     r=x.mean(0)-.35*x.std(0)
     pick=idx[np.argsort(-r[idx])[:top]]
     votes[pick]+=1/(3*top)
    ls.extend([(votes,pct/100) for pct in (35,60,85)])
  locks[str(i)]=ls
  np.savez(out/f'weights{i}.npz',weights=np.stack([z[0] for z in ls]))
  np.savez(out/f'dev{i}.npz',avg=avg,sd=sd)
 (out/'locks.json').write_text(json.dumps(dict(pairs=pairs,choices=details,grid=cfg),indent=1))
 log('locked',len(cfg))
 result=list(pool.map(lambda k:evaluate(k,locks[k]),locks))
df=pd.concat([pd.DataFrame(r,index=scenes,columns=labels).assign(fold=i) for i,(r,_) in enumerate(result)])
df.to_csv(out/'outer.csv')
pd.DataFrame(np.mean([a for _,a in result],0),index=[names[u]+' vs '+names[v] for u,v in pairs],columns=cols).to_csv(out/'raw.csv')
print(df.mean().round(6).to_string())
