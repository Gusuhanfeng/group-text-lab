from kernels import *
d=Path('fusion/v23')
df=pd.concat([pd.read_csv(d/f'{n}.csv') for n in [18031,18079]])
b=df.groupby(['seed','fold','scene']).guarded.mean()
p=np.zeros(150)
for f in d.glob('*.npz'):
 with np.load(f) as z:
  ix=z['ix'];t=y[ix]
  delta=((z['ans']==t).astype(float)-(z['ref']==t))/(18*np.bincount(t)[t])
  np.add.at(p,pd.factorize(G)[0][ix],delta*z['ok']/70/(1 if f.stem.endswith('full') else 3))
assert np.isclose(b.mean(),p.sum())
print(b.mean(),b.groupby(level=0).mean(),(b.groupby(level=[0,1]).mean()>0).sum(),df.ok.sum(),np.quantile(np.random.default_rng(23).multinomial(150,np.ones(150)/150,10000)@p,[.025,.975]))
print((.004789272030651359+.000005351008393605916+.002761048863990023)/3)
