from search18 import *
d20=Path('fusion/spec20')
pairs=[(7,8),(9,10),(0,9),(0,10),(6,7),(12,13),(13,14),(11,16)]
pairmap=np.full((18,18),-1)
for j,(u,v) in enumerate(pairs):pairmap[u,v]=pairmap[v,u]=j
views={}
for name in ['ModernBERT-base','styledistance']:
 with load('fusion/research19/'+name+'.npz') as f:
  assert np.array_equal(f['ids'],tr.id)
  views[name]=f['x']
views['signals']=np.c_[L,S,center(q),aux]
def fit20(key):
 a,b=foldlist18[key]
 assert not set(G[a])&set(G[b])
 path=d20/f'k{seed}_{key}.npz'
 if not path.exists():
  heads={}
  kernels={}
  for name,x in views.items():
   z=normalize(StandardScaler().fit(x[a]).transform(x).clip(-5,5)).astype(np.float32)
   kernels[name]=z@z.T
  kernels['texture']=sum(ft.kernels[s] for s in ['mask','edge','punct','char'])/4
  kernels['mix']=sum(kernels.values())/4
  for j,(u,v) in enumerate(pairs):
   m=a[y[a]==u];n=a[y[a]==v]
   _,i,h=np.intersect1d(G[m],G[n],return_indices=True)
   m=m[i];n=n[h]
   assert np.array_equal(G[m],G[n])
   r=np.r_[m,n];t=np.where(y[r]==u,1.,-1.)
   hard=expit(-t*(q[r,u]-q[r,v]))
   for name,K in kernels.items():
    H=K[np.ix_(r,r)].astype(float);B=K[np.ix_(b,r)].astype(float)
    J=len(m)
    D=H[:J,:J]+H[J:,J:]-H[J:,:J]-H[:J,J:]
    E=B[:,:J]-B[:,J:]
    for c in [.03,.3,3.]:
     for typ,weight in [('binary',np.ones(len(t))),('hard',.25+3*hard),('mined',.1+2*(hard>.33)),('contrast',None)]:
      if weight is None:
       pred=E@solve(D+c*np.eye(J),np.ones(J),assume_a='pos')
      else:
       pred=B@solve(H+np.diag(c/weight),t,assume_a='pos')
      heads.setdefault(f'{typ}_{name}_{c}',[]).append(pred)
  np.savez(path,ix=b,**{k:np.stack(v,axis=1) for k,v in heads.items()})
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 for rep in range(1 if '-' in key else 3):
  for z in batch(key,rep):
   f=d20/f'b{seed}_{key}_{rep}_{z["scene"]}.npz'
   if f.exists():continue
   ix=z['ix'];t=y[ix]
   T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
   sim=.55*(T@T.T).toarray()+.45*ft.kernels['semantic'][np.ix_(ix,ix)]
   g=fcluster(linkage(squareform(np.clip(1-sim,0,2),checks=False),method='average'),.72,criterion='distance')
   raw=.65*(q[ix]+.5*z['atlas']+.25*z['deb'])
   p=log_softmax(raw,axis=1)
   for j in np.unique(g):
    m=np.flatnonzero(g==j)
    if 2<=len(m)<=18:p[m]=np.log(post(raw[m]).clip(1e-25))
   u,v=np.argsort(-p,axis=1)[:,:2].T
   if '-' not in key:
    with load(F/f'outer_{key}_{rep}_{z["scene"]}.npz') as ref:
     assert np.array_equal(ix,ref['ix']) and np.array_equal(u,ref['pred'][0])
   idx=np.arange(len(ix))
   np.savez(f,ix=ix,u=u,v=v,gap=p[idx,u]-p[idx,v],grp=g)
 log(key)
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:list(pool.map(fit20,foldlist18))
