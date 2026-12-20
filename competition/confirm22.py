from kernels import *
d=Path('fusion/v21_proxy22')
df=pd.read_csv(d/'metrics.csv')
p=np.zeros((150,2));a=df[df.model=='stack0.4']
assert len(a)==135
for r in a.itertuples():
 with np.load(d/f'{r.seed}_{r.fold}_{r.rate}.npz') as z:
  t=y[z['ix']];assert np.array_equal(t,z['y'])
  delta=((z['stack0.4']==t).astype(float)-(z['baseline']==t))/(18*np.bincount(t)[t])
  assert np.isclose(delta.sum(),r.delta)
  np.add.at(p,pd.factorize(G)[0][z['ix']],delta[:,None]*np.array([1/135,(r.rate!='rare')/120]))
bs=np.random.default_rng(22).multinomial(150,np.ones(150)/150,10000)@p
print(p.sum(0),np.quantile(bs,[.025,.975],axis=0),a.groupby('seed').delta.mean(),(a.groupby(['seed','fold']).delta.mean()>0).sum())
pd.DataFrame(p,columns=['all','without_rare']).to_csv(d/'by_prompt.csv')
