from spec20 import *
import sys
ftmode=len(sys.argv)>2
out=d20/(('all' if ftmode else 'base')+str(seed))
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
   selected=locks[:,p]
   changes=valid[selected,np.arange(len(m))]&(selected>=0)
   ans=np.tile(u,(len(locks),1))
   ans[:,m]=np.where(changes,v[m],u[m])
   gains=((ans==t).astype(float)-(u==t))@w
   assert np.allclose(gains,np.where(locks>=0,scores[np.arange(len(pairs)),locks],0).sum(1))
   np.savez(out/('check_'+f.stem.split('_',1)[1]+'.npz'),ix=ix,ref=u,pred=ans,pair=pair)
   rec.append((scene,gains))
  else:rec.append((scene,scores))
 assert len(rec)==(7 if locks is None else 19)
 return np.stack([np.mean([s for r,s in rec if r==sc],0) for sc in scenes]),np.stack(raw)
labels=list(ids)+['shared','cautious','vote_global','ft_global']
locks={};details={}
with ThreadPoolExecutor(3) as pool:
 for i in range(5):
  d=np.concatenate([x[0] for x in pool.map(evaluate,[f'{i}-{j}' for j in range(3)])])
  avg=d.mean(0);sd=d.std(0);rank=avg-.3*sd
  pick=[idx[rank[:,idx].argmax(1)] for idx in ids.values()]
  tot=d.sum(1);shared=(tot.mean(0)-.3*tot.std(0)).argmax()
  pick.extend([np.full(len(pairs),shared),np.where((rank.max(1)>.0003)&((d[:,np.arange(len(pairs)),pick[-1]]>1e-10).sum(0)>=6),pick[-1],-1)])
  for kind in ['consensus','ft']:
   idx=ids[kind]
   pick.append(np.full(len(pairs),idx[(tot.mean(0)-.3*tot.std(0))[idx].argmax()]))
  locks[str(i)]=np.stack(pick)
  details[i]={k:[cfg[c] if c>=0 else None for c in arr] for k,arr in zip(labels,pick)}
  np.savez(out/f'dev{i}.npz',avg=avg,sd=sd)
 (out/'locks.json').write_text(json.dumps(dict(pairs=pairs,choices=details,grid=cfg),indent=1))
 log('locked',len(cfg))
 result=list(pool.map(lambda k:evaluate(k,locks[k]),locks))
df=pd.concat([pd.DataFrame(r,index=scenes,columns=labels).assign(fold=i) for i,(r,_) in enumerate(result)])
df.to_csv(out/'outer.csv')
pd.DataFrame(np.mean([a for _,a in result],0),index=[names[u]+' vs '+names[v] for u,v in pairs],columns=cols).to_csv(out/'raw.csv')
print(df.mean().round(6).to_string())
