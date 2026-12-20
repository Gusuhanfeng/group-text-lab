from kernels import *
import itertools
d=Path('fusion/mix21')
cfg=list(itertools.product([4,6,8,10,12,14,16,18,999],[.15,.4,1.,100],['att','bag','both','union','switch']))
scores=[];parts=np.zeros((len(cfg),150));prompts=pd.factorize(G)[0]
for seed in [18031,18079]:
 p=d/str(seed)
 for f in p.glob('check*.npz'):
  _,fold,rep,scene=f.stem.split('_')
  with np.load(f) as z:ix,u,a=z['ix'],z['ref'],z['pred'][0]
  with np.load(Path('fusion/spec20')/('bag'+str(seed))/f.name) as z:
   assert np.array_equal(ix,z['ix']) and np.array_equal(u,z['ref'])
   b=z['pred'][3]
  with np.load(p/f.name[6:]) as z:
   assert np.array_equal(ix,z['ix'])
   g=z['g'];pr=z['p']
  size=np.bincount(g)[g];sv=np.argsort(-pr,axis=1)[:,:2]
  assert np.array_equal(sv[:,0],u)
  v=sv[:,1];gap=pr[np.arange(len(u)),u]-pr[np.arange(len(u)),v]
  assert ((a==u)|(a==v)).all() and ((b==u)|(b==v)).all()
  x=a!=u;h=b!=u
  masks=dict(att=x,bag=h,both=x&h,union=x|h,switch=np.where(size<=7,x,h))
  changes=np.stack([(size<=sz)&(gap<th)&masks[mode] for sz,th,mode in cfg])
  t=y[ix];gain=changes*((t==v).astype(float)-(t==u))/(18*np.bincount(t)[t])
  scores.append((seed,int(fold),scene,gain.sum(1)))
  for j in np.unique(prompts[ix]):parts[:,j]+=gain[:,prompts[ix]==j].sum(1)/(70 if scene=='full' else 210)
assert len(scores)==190
z=pd.DataFrame([x[3] for x in scores],index=pd.MultiIndex.from_tuples([x[:3] for x in scores])).groupby(level=[0,1,2]).mean()
assert np.allclose(z.mean(),parts.sum(1))
bs=np.random.default_rng(21).multinomial(150,np.ones(150)/150,size=10000)@parts.T
r=pd.DataFrame(cfg,columns=['size','threshold','method'])
r['gain']=z.mean();r['wins']=(z.groupby(level=[0,1]).mean()>1e-10).sum()
r['low'],r['high']=np.quantile(bs,[.025,.975],axis=0)
for sc,row in z.groupby(level=2).mean().iterrows():r[sc]=row
r.to_csv(d/'explore.csv',index=False)
print(r.sort_values('gain',ascending=False).head(4).to_string());print(r.loc[(r['size']==8)&(r.threshold==100)].to_string())
