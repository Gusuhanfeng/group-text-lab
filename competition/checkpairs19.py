from kernels import *
d=Path('fusion/research19')
rows=[]
for seed in [18031,18079]:
 p=d/f'pairs_{seed}'
 for f in p.glob('swap_*_*_*.npz'):
  _,fold,rep,scene=f.stem.split('_')
  with np.load(f) as z:
   ix,base,pred=z['ix'],z['ref'],z['pred']
  with np.load(Path('fusion/nested18')/str(seed)/f'outer_{fold}_{rep}_{scene}.npz') as ref:
   assert np.array_equal(ix,ref['ix']) and np.array_equal(base,ref['pred'][0])
  assert np.array_equal(np.sort(pred),np.sort(base))
  t=y[ix]
  rows.append(dict(seed=seed,fold=int(fold),scene=scene,rep=int(rep),gain=ba(t,pred)-ba(t,base),fixed=((pred==t)&(base!=t)).sum(),lost=((pred!=t)&(base==t)).sum(),swaps=(pred!=base).sum()//2))
 a=pd.DataFrame(rows)
 score=pd.read_csv(p/'swap.csv',index_col=0)
 assert np.allclose(a[a.seed==seed].groupby(['fold','scene']).gain.mean().unstack()[score.columns],score)
assert len(rows)==190
a.to_csv(d/'pairs_audit.csv',index=False)
print(a.groupby('seed')[['fixed','lost','swaps']].sum())
w=a.groupby(['seed','fold','scene']).gain.mean()
print(w.groupby(level=0).mean(),w.mean(),(w.groupby(level=[0,1]).mean()>1e-10).sum())
