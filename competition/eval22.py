from prep21 import *
from spec20 import pairmap
from scipy.special import softmax
from sklearn.linear_model import Ridge
d=Path('fusion/test22');dest=d/str(seed)
mode=sys.argv[2]
out=d/(mode+str(seed));out.mkdir(exist_ok=True)
with load(d/(mode+'.npz')) as f:
 assert np.array_equal(f['ids'],tr.id)
 vectors=np.split(f['x'],2,axis=1)
gates=[.05,.1,.15,.25,.4,.8,1.5,100]
weights=[.02,.05,.1,.2,.4,.7,1.,1.5,3.]
sizes=[6,10,14,16,18,1000]
def one(key,sel=None):
 a,b=foldlist18[key];assert not set(G[a])&set(G[b])
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 heads={}
 for j,x in enumerate(vectors):
  z=normalize(StandardScaler().fit(x[a]).transform(x).clip(-5,5))
  for c in [.1,1.,10.]:
   heads['embed'+str(j)+'_'+str(c)]=norm(Ridge(alpha=c).fit(z[a],Y[a]).predict(z[b]))
 with load(F/f'{key}.npz') as f:
  assert np.array_equal(b,f['ix'])
  A=f['atlas'];B=f['deb'];raw=.65*(q[b]+.5*A+.25*B)
 rec=[]
 for path in sorted(root21.glob(key+'_*.npz')):
  with load(path) as z:ix,g,p=z['ix'],z['g'],z['p']
  ib=loc[ix];assert (ib>=0).all()
  t=y[ix];w=1/(18*np.bincount(t)[t]);idx=np.arange(len(ix))
  u,v=np.argsort(-p,axis=1)[:,:2].T
  gap=p[idx,u]-p[idx,v];size=np.bincount(g)[g]
  delta=w*((t==v).astype(float)-(t==u))
  features={}
  def add(k,h):features[k]=h[idx,v]-h[idx,u]
  for k,h in heads.items():add(k,h[ib])
  with load(dest/path.name) as f:
   assert np.array_equal(ix,f['ix'])
   for epoch in [5,10,20]:
    h=norm(f[str(epoch)])
    add('net'+str(epoch),h)
    add('netres'+str(epoch),h-norm(raw[ib]))
    add('netpair'+str(epoch),h*(pairmap[u,v]>=0)[:,None])
    add('netmix'+str(epoch),h+.3*heads['embed1_1.0'][ib])
  for j,x in enumerate(vectors):
   mat=normalize(x[ix]);groups=[np.flatnonzero(g==l) for l in np.unique(g)]
   for temp in [2,8,24]:
    val=np.zeros((3,len(ix),18))
    for m in groups:
     if not 2<=len(m)<=18:continue
     scores=temp*(mat[m]@mat[m].T);np.fill_diagonal(scores,-np.inf)
     val[:,m]=-softmax(scores,axis=1)@np.stack([softmax(raw[ib[m]],axis=1),A[ib[m]],B[ib[m]]])
    for l,h in enumerate(val):add(f'cross{j}_{temp}_{l}',h)
  cfg=list(itertools.product(features,gates,weights,sizes))
  diff=np.stack(list(features.values()))
  def votes(i):
   return ((gap[i]<np.array(gates)[:,None,None])&(gap[i]<diff[:,i,None,None].reshape(len(diff),1,1,len(i))*np.array(weights)[:,None])).reshape(-1,len(i))
  sub=np.flatnonzero(delta!=0)
  scores=(votes(sub)@((size[sub,None]<=sizes)*delta[sub,None])).ravel()
  if sel is not None:
   choices=np.array([(size<=sz)&(gap<th)&(gap<features[k]*alpha) for k,th,alpha,sz in [cfg[l] for l in sel]])
   pred=np.where(choices,v,u)
   assert np.allclose(((pred==t).astype(float)-(u==t))@w,scores[sel])
   np.savez(out/('check_'+path.name),ix=ix,ref=u,pred=pred)
  rec.append((path.stem.split('_')[-1],scores))
 assert len(rec)==(7 if sel is None else 19)
 return np.stack([np.mean([x for k,x in rec if k==scene],0) for scene in scenes]),cfg
labels=['net','embed','cross','best','guard']
locks={}
with ThreadPoolExecutor(3) as pool:
 for i in range(5):
  r=list(pool.map(one,[f'{i}-{k}' for k in range(3)]))
  cfg=r[0][1];assert all(x[1]==cfg for x in r)
  z=np.stack([x[0] for x in r]);rank=z.mean((0,1))-.35*z.std((0,1))
  sel=[]
  for name in labels:
   m=np.array([k[0].startswith(name) or name in ('best','guard') for k in cfg])
   if name=='guard':m&=(z[:,0].mean(0)>=0)&(z.mean(1).min(0)>=-1e-10)
   sel.append(int(np.where(m,rank,-np.inf).argmax()))
  locks[str(i)]=sel
  np.savez(out/f'dev{i}.npz',z=z)
  log(i,len(cfg),sel)
 (out/'locks.json').write_text(json.dumps(dict(labels=labels,cfg=cfg,locks=locks)))
 def test(k):
  z,config=one(k,locks[k]);assert cfg==config
  return pd.DataFrame(z[:,locks[k]],index=scenes,columns=labels).assign(fold=int(k))
 df=pd.concat(pool.map(test,locks))
 df.to_csv(out/'outer.csv')
 print(df.mean())
