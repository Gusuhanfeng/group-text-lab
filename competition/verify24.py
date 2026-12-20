from kernels import *
from ot24 import correct
d=Path('fusion/local24')
a=pd.concat([pd.read_csv(f) for f in d.glob('stress*.csv')])
assert len(a)==300
parts=np.zeros(150)
for row in a.itertuples():
 with np.load(d/f'stress{row.seed}_{row.fold}_{row.rep}_{row.scene}.npz') as z:
  ix,ref,pred=z['ix'],z['ref'],z['pred'];t=y[ix]
  assert (pred!=ref).mean()<=.02
  diff=((pred==t).astype(float)-(ref==t))/(18*np.bincount(t)[t])
  assert np.isclose(diff.sum(),row.gain) and np.isclose(ba(t,pred)-ba(t,ref),row.gain)
  np.add.at(parts,pd.factorize(G)[0][ix],diff/300)
assert np.isclose(parts.sum(),a.gain.mean())
print(a.groupby('scene').gain.mean(),a.groupby('seed').gain.mean())
print(a.ref.mean(),a.gain.mean(),a.fixed.sum(),a.lost.sum(),(a.groupby(['seed','fold']).gain.mean()>0).sum(),np.quantile(np.random.default_rng(24).multinomial(150,np.ones(150)/150,10000)@parts,[.025,.975]))
for n in [1,8,14,15,18,20]:
 z=np.zeros((n,18));u=np.zeros(n,int)
 assert np.array_equal(correct(z,np.zeros(n,int),z,u,np.ones(n,bool)),u)
try:correct(z*np.nan,np.zeros(n,int),z,u,np.ones(n,bool))
except ValueError:pass
else:raise AssertionError()
