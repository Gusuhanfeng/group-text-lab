from kernels import *
import sys
d=Path('fusion/test22')
mode=sys.argv[1]
df=pd.concat([pd.read_csv(d/(mode+str(n))/'stress.csv') for n in (18031,18079)])
assert len(df)==320
p=np.zeros((150,5));cnt=np.zeros((2,5))
for r in df.itertuples():
 with np.load(d/(mode+str(r.seed))/f'stress{r.fold}_{r.rep}.npz') as z:
  ix=z['ix'];t=y[ix]
  delta=((z['pred']==t).astype(float)-(z['ref']==t))/(18*np.bincount(t)[t])
  assert np.allclose(delta.sum(1),r[5:])
  np.add.at(p,pd.factorize(G)[0][ix],delta.T/320)
  cnt+=np.stack([(delta>0).sum(1),(delta<0).sum(1)])
bs=np.random.default_rng(20261218).multinomial(150,np.ones(150)/150,10000)@p
z=df.groupby(['seed','fold']).mean().iloc[:,2:]
assert np.allclose(p.sum(0),z.mean())
a=pd.DataFrame(dict(gain=z.mean(),wins=(z>1e-10).sum(),fixed=cnt[0],lost=cnt[1],lo=np.quantile(bs,.025,axis=0),hi=np.quantile(bs,.975,axis=0)))
a.to_csv(d/(mode+'stress.csv'))
print(a.to_string());print(df.groupby('case').mean().iloc[:,3:].to_string());print('extra',np.quantile(bs[:,0]-bs[:,1],[.025,.975]))
