from search18 import *
from sklearn.metrics import balanced_accuracy_score
views=['styledistance','distilgpt2','ModernBERT-base','roberta']
def feature(k):
 if k=='roberta':x=ft.robot[:,:768]
 else:
  with load(Path('fusion/research19')/(k+'.npz')) as f:
   assert np.array_equal(f['ids'],tr.id.values)
   x=f['x']
 z=normalize(x.astype(float))
 return z@z.T
dest=Path('fusion/research19')/('pairs_'+str(seed));dest.mkdir(exist_ok=True)
K={k:feature(k) for k in views}
pairs18=[(7,8),(9,10),(0,9),(0,10),(1,2),(12,13)]
def heads(task):
 key,a,b=task
 result={}
 for u,v in pairs18:
  m=a[y[a]==u];n=a[y[a]==v]
  _,j,h=np.intersect1d(G[m],G[n],return_indices=True)
  m,n=m[j],n[h]
  assert np.array_equal(G[m],G[n])
  for name in views:
   k=K[name]
   if k is None:
    x=aux if name=='style' else np.c_[q[:,u]-q[:,v],ll[:,u]-ll[:,v],ss[:,u]-ss[:,v]]
    x=StandardScaler().fit(x[a]).transform(x).clip(-5,5)
    d=x[m]-x[n];H=d@d.T;B=x[b]@d.T
   else:
    H=k[np.ix_(m,m)]+k[np.ix_(n,n)]-k[np.ix_(m,n)]-k[np.ix_(n,m)]
    B=k[np.ix_(b,m)]-k[np.ix_(b,n)]
   for reg in [.05,.5,5.]:
    z=B@solve(H+np.eye(len(m))*max(np.trace(H)/len(m),1e-6)*reg,np.ones(len(m)),assume_a='pos')
    result[u,v,name,reg]=z
 return result
configs=list(itertools.product(views+['encoders','alltext'],[.05,.5,5.],[.15,.35,.7,1.4,2.8],[.3,.8,2.,100.],['gem','all']))
def evaluate2(key):
 signals=heads((key,*foldlist18[key]))
 b=foldlist18[key][1]
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 out=[]
 for rep in range(1 if '-' in key else 3):
  for z in batch(key,rep):
   ix=z['ix'];gt=y[ix];w=1/(18*np.bincount(gt)[gt])
   T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
   sim=.55*(T@T.T).toarray()+.45*ft.kernels['semantic'][np.ix_(ix,ix)]
   g=fcluster(linkage(squareform(np.clip(1-sim,0,2),checks=False),method='average'),.72,criterion='distance')
   raw=.65*(q[ix]+.5*z['atlas']+.25*z['deb'])
   p=log_softmax(raw,axis=1)
   for c in np.unique(g):
    ids=np.flatnonzero(g==c)
    if 2<=len(ids)<=18:p[ids]=np.log(post(raw[ids]).clip(1e-25))
   top=np.sort(np.argsort(-p,axis=1)[:,:2],axis=1)
   ref=p.argmax(1)
   data=[]
   for u,v in pairs18:
    j=np.flatnonzero((top==[u,v]).all(1))
    _,ind,count=np.unique(g[j],return_inverse=True,return_counts=True)
    ids=j[count[ind]==2]
    if not len(ids):continue
    ids=ids[np.argsort(g[ids])].reshape(-1,2)
    assert np.all(g[ids[:,0]]==g[ids[:,1]])
    diff=(p[ids[:,0],u]-p[ids[:,0],v]-p[ids[:,1],u]+p[ids[:,1],v])/2
    Z=[]
    for name in views:
     Z.append(np.stack([signals[u,v,name,c][loc[ids[:,0]]]-signals[u,v,name,c][loc[ids[:,1]]] for c in [.05,.5,5.]]))
    Z=np.stack(Z)
    Z=np.concatenate([Z,Z[[0,2,3]].mean(0,keepdims=True),Z[:4].mean(0,keepdims=True)])
    data.append((u,v,ids,diff,Z))
   gains=np.zeros(len(configs));changed={}
   for u,v,ids,diff,Z in data:
    zz=Z[:,:,None,None,None,:]*np.array([.15,.35,.7,1.4,2.8])[None,None,:,None,None,None]
    margin=diff+zz
    use=(np.abs(diff)<=np.array([.3,.8,2.,100.])[:,None,None])&np.array([u==7,True])[:,None]
    # Only test swaps for pairs that already have two distinct predictions.
    take=use&(ref[ids[:,0]]!=ref[ids[:,1]])&((margin>=0)!=(ref[ids[:,0]]==u))
    take=take.reshape(len(configs),-1)
    inc=(w[ids]*((ref[ids[:,::-1]]==gt[ids]).astype(int)-(ref[ids]==gt[ids]))).sum(1)
    gains+=take@inc
    if '-' not in key:changed[u,v]=ids[take[locks[int(key)]]]
   if '-' not in key:
    pred=ref.copy()
    for ids in changed.values():pred[ids]=ref[ids[:,::-1]]
    assert np.isclose(ba(gt,pred)-ba(gt,ref),gains[locks[int(key)]])
    np.savez(dest/f'swap_{key}_{rep}_{z["scene"]}.npz',ix=ix,ref=ref,pred=pred)
   out.append((z['scene'],gains))
 return pd.DataFrame([s for _,s in out],index=[m for m,_ in out]).groupby(level=0).mean()
locks={}
with ThreadPoolExecutor(3) as pool:
 inner=list(pool.map(evaluate2,[f'{i}-{j}' for i in range(5) for j in range(3)]))
 for i in range(5):
  d=pd.concat(inner[3*i:3*i+3])
  rank=d.mean()-.25*d.std()
  locks[i]=int(rank.idxmax())
  log(i,configs[locks[i]],rank.max())
  pd.DataFrame(dict(config=list(map(str,configs)),mean=d.mean(),sd=d.std(),rank=rank)).to_csv(dest/f'swap_dev{i}.csv')
 outer=list(pool.map(evaluate2,list(map(str,range(5)))))
 scores=pd.DataFrame([v[locks[i]] for i,v in enumerate(outer)])
 scores.to_csv(dest/'swap.csv')
 print(scores.mean().to_string(),scores.mean(axis=1).to_list(),scores.mean().mean())
