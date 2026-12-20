from kernels import *
d=Path('fusion/mix21')
a=pd.concat([pd.read_csv(d/str(n)/'stress.csv') for n in (18031,18079)])
assert len(a)==240
p=np.zeros(150)
for r in a.itertuples():
 with np.load(d/str(r.seed)/f'stress{r.fold}_{r.rep}.npz') as z:
  ix=z['ix'];t=y[ix]
  gain=((z['pred']==t).astype(float)-(z['ref']==t))/(18*np.bincount(t)[t])
  assert np.isclose(gain.sum(),r.gain)
  p+=np.bincount(pd.factorize(G)[0][ix],weights=gain,minlength=150)/240
print(a.groupby('case').gain.mean(),a.gain.mean(),(a.groupby(['seed','fold']).gain.mean()>0).sum(),a.fixed.sum(),a.lost.sum(),np.quantile(np.random.default_rng(21).multinomial(150,np.ones(150)/150,10000)@p,[.025,.975]))
a.to_csv(d/'stress.csv',index=False)
