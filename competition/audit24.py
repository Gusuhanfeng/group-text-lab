from kernels import *
import sys
d=Path('fusion/local24')
mode=sys.argv[1]
rows=[]
for seed in [18031,18079]:
 p=d/(mode+str(seed))
 df=pd.read_csv(p/'outer.csv',index_col=0)
 cols=df.columns[:-1].tolist()
 for f in sorted(p.glob('check_*.npz')):
  _,fold,rep,scene=f.stem.split('_')
  with np.load(f) as z:ix,ref,pred=[z[k] for k in ('ix','ref','pred')]
  with np.load(Path('fusion/v23')/f'{seed}_{fold}_{rep}_{scene}.npz') as r:
   assert np.array_equal(ix,r['ix']) and np.array_equal(ref,r['ans'] if r['ok'] else r['ref'])
  t=y[ix];w=1/(18*np.bincount(t)[t])
  assert np.isclose(w.sum(),1) and pred.shape==(len(cols),len(ix))
  gain=((pred==t).astype(float)-(ref==t))*w
  groups=pd.factorize(G)[0][ix]
  rows.append(dict(seed=seed,fold=int(fold),scene=scene,ref=w@(ref==t),**dict(zip(cols,gain.sum(1))),parts=np.stack([np.bincount(groups,weights=v,minlength=150) for v in gain]),fixed=(gain>0).sum(1),lost=(gain<0).sum(1)))
 a=pd.DataFrame(rows)
 assert np.allclose(a[a.seed==seed].groupby(['fold','scene'])[cols].mean(),df.rename_axis('scene').reset_index().set_index(['fold','scene'])[cols].sort_index())
assert len(rows)==190
def agg(k):return sum(r[k]/(1 if r['scene']=='full' else 3) for r in rows)/70
v=agg('parts')
bs=np.random.default_rng(2020).multinomial(150,np.ones(150)/150,size=10000)@v.T
b=a.groupby(['seed','fold','scene'])[['ref']+cols].mean()
assert np.allclose(b[cols].mean(),v.sum(1))
print('ref',b.ref.mean())
s=pd.DataFrame(dict(gain=b[cols].mean(),wins=(b[cols].groupby(level=[0,1]).mean()>1e-10).sum(),fixed=sum(a.fixed),lost=sum(a.lost),low=np.quantile(bs,.025,axis=0),high=np.quantile(bs,.975,axis=0)))
s.to_csv(d/(mode+'audit.csv'))
b.to_csv(d/(mode+'scores.csv'))
print(b.groupby(level=2).mean().to_string())
print(s.to_string());print(b.groupby(level=0).mean().to_string())
