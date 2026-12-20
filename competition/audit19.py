from kernels import *
import sys
d=Path('fusion/research19')
prefix='_'.join(sys.argv[1:])
g=pd.factorize(G)[0]
allrows=[]
for seed in [18031,18079]:
 p=d/(prefix+'_'+str(seed))
 df=pd.read_csv(p/'outer.csv',index_col=0)
 cols=df.columns[:-1].tolist()
 assert len(df)==35
 for f in sorted(p.glob('check_*.npz')):
  _,fold,rep,scene=f.stem.split('_')
  with np.load(f) as z:
   ix,base,pred=z['ix'],z['ref'],z['pred']
  t=y[ix]
  w=1/(18*np.bincount(t)[t])
  assert np.isclose(w.sum(),1)
  gain=((pred==t).astype(float)-(base==t))*w
  allrows.append(dict(seed=seed,fold=int(fold),scene=scene,ref=w@(base==t),**dict(zip(cols,gain.sum(1))),parts=np.array([np.bincount(g[ix],weights=a,minlength=g.max()+1) for a in gain])))
 tmp=pd.DataFrame(allrows)
 check=tmp[tmp.seed==seed].groupby(['fold','scene'])[cols].mean()
 assert np.allclose(check,df.rename_axis('scene').reset_index().set_index(['fold','scene'])[cols].sort_index())
assert len(allrows)==190
contrib=np.sum([r['parts']/(1 if r['scene']=='full' else 3) for r in allrows],axis=0)/70
a=pd.DataFrame(allrows).drop(columns='parts').groupby(['seed','fold','scene']).mean()
assert np.allclose(a[cols].mean(),contrib.sum(1))
bs=np.random.default_rng(19).multinomial(g.max()+1,np.ones(g.max()+1)/(g.max()+1),size=10000)@contrib.T
summary=pd.DataFrame(dict(gain=a[cols].mean(),wins=(a[cols].groupby(level=[0,1]).mean()>1e-10).sum(),low=np.quantile(bs,.025,axis=0),high=np.quantile(bs,.975,axis=0)))
print('ref',a.ref.mean());print(summary);print(a.groupby(level=0).mean().to_string());print(a.groupby(level=2).mean().to_string())
summary.to_csv(d/(prefix+'_audit.csv'))
a.to_csv(d/(prefix+'_scores.csv'))
