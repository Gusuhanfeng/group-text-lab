from kernels import *
rows=[]
for model in ['proxy22','rob22']:
 d=Path('fusion/v21_'+model)
 df=pd.read_csv(d/'metrics.csv')
 for ref in ['baseline','combined']:
  for variant in ['stack0.15','stack0.4']:
   p=np.zeros((150,2));l=[]
   for r in df[df.model==variant].itertuples():
    with np.load(d/f'{r.seed}_{r.fold}_{r.rate}.npz') as z:
     t=y[z['ix']];assert np.array_equal(t,z['y'])
     delta=((z[variant]==t).astype(float)-(z[ref]==t))/(18*np.bincount(t)[t])
     np.add.at(p,pd.factorize(G)[0][z['ix']],delta[:,None]*np.array([1/135,(r.rate!='rare')/120]))
     l.append((r.seed,r.fold,r.rate,delta.sum()))
   bs=np.random.default_rng(22).multinomial(150,np.ones(150)/150,10000)@p
   a=pd.DataFrame(l,columns=['seed','fold','scene','delta'])
   for j,name in enumerate(['all','without_rare']):
    b=a if j==0 else a[a.scene!='rare']
    assert np.isclose(b.delta.mean(),p[:,j].sum())
    rows.append([model,ref,variant,name,b.delta.mean(),*np.quantile(bs[:,j],[.025,.975]),(b.groupby(['seed','fold']).delta.mean()>0).sum()])
r=pd.DataFrame(rows,columns=['model','ref','variant','scene','gain','low','high','wins'])
r.to_csv('fusion/test22/comparison.csv',index=False);print(r[r.variant=='stack0.4'].to_string())
