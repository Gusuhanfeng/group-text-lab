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
