from head21 import *
from prep21 import root21
from scipy.special import softmax
mode=sys.argv[2]
d=Path('fusion/test22')
root=d/(mode+str(seed))
config=json.loads((root/'locks.json').read_text())
with load(d/(mode+'.npz')) as f:vec=np.split(f['x'],2,axis=1)
def one(i):
 key=str(i);a,b=foldlist18[key]
 H=np.stack(list(heads(key).values()))
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 wt=load(out/f'weights{i}.npz')['weights'][3]
 nm,limit,scale,sz=config['cfg'][config['locks'][key][2]]
 typ,temp,j=nm.split('_')
 with load(F/f'{key}.npz') as f:A,B=f['atlas'],f['deb']
 rng=np.random.default_rng(20261218+seed+i)
 rows=[]
 for rep in range(32):
  case=rep%4
  if case==0:ix=b[rng.random(len(b))<.4]
  if case==1:ix=b[rng.random(len(b))<rng.uniform(.3,1,18)[y[b]]]
  if case==2:ix=b[rng.random(len(b))<.9]
  if case==3:ix=b[rng.random(len(b))<rng.uniform(.2,1,30)[pd.factorize(G[b])[0]]]
  assert len(np.unique(y[ix]))==18
  T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
  sim=.55*(T@T.T).toarray()+.45*ft.kernels['semantic'][np.ix_(ix,ix)]
  g=fcluster(linkage(squareform(np.clip(1-sim,0,2),checks=False),method='average'),.72,criterion='distance')
  ib=loc[ix];s=.65*(q[ix]+.5*A[ib]+.25*B[ib])
  p=log_softmax(s,axis=1)
  mat=normalize(vec[int(typ[-1])][ix])
  uniform=np.zeros_like(s)
  val=[softmax(s,axis=1),A[ib],B[ib]][int(j)]
  h=np.zeros_like(s)
  for l in np.unique(g):
   m=np.flatnonzero(g==l)
   if 2<=len(m)<=18:
    p[m]=np.log(post(s[m]).clip(1e-25))
    z=float(temp)*(mat[m]@mat[m].T);np.fill_diagonal(z,-np.inf)
    uniform[m]=-(val[m].sum(0)-val[m])/(len(m)-1)
    h[m]=-softmax(z,axis=1)@val[m]
  u,v=np.argsort(-p,axis=1)[:,:2].T
  idx=np.arange(len(ix));gap=p[idx,u]-p[idx,v]
  change=(gap<limit)&(gap<scale*(h[idx,v]-h[idx,u]))
  pair=pairmap[u,v];m=np.flatnonzero(pair>=0)
  diff=H[:,ib[m],pair[m]]*np.where(u[m]<v[m],-1,1)
  valid=((gap[m]<np.array(limits)[:,None,None])&(gap[m]<diff[:,None,None,:]*np.array(weights)[:,None])).reshape(len(cfg),len(m))
  bag=np.zeros_like(change)
  bag[m]=(wt@valid)>=.35
  size=np.bincount(g)[g]
  att=change&(size<=sz)
  flat=(gap<limit)&(gap<scale*(uniform[idx,v]-uniform[idx,u]))&(size<=sz)
  fixed=(gap<.15)&(size<=16)
  take=np.stack([att,flat,bag&fixed,(att|bag)&fixed,(att&bag)&fixed])
  pred=np.where(take,v,u);t=y[ix]
  delta=((pred==t).astype(float)-(u==t))/(18*np.bincount(t)[t])
  np.savez(root/f'stress{i}_{rep}.npz',ix=ix,ref=u,pred=pred)
  rows.append([seed,i,case,rep,*delta.sum(1)])
 return rows
with ThreadPoolExecutor(3) as pool:
 df=pd.DataFrame(sum(pool.map(one,range(5)),[]),columns=['seed','fold','case','rep','attention','uniform','bag','union','agree'])
 df.to_csv(root/'stress.csv',index=False);print(df.mean().to_string())
