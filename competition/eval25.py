from prep21 import *
from pairs24 import candidates
from scipy.special import softmax
from sklearn.linear_model import Ridge
from fusion23 import revise
from tokenizers import Tokenizer
tok=Tokenizer.from_file('qa/qwen3token.json')
length=np.array([min(len(x.ids)+1,384) for x in tok.encode_batch(X[:N].tolist(),add_special_tokens=False)])
d=Path('fusion/local25');out=d/('methods'+str(seed));out.mkdir(exist_ok=True)
def read(k):
 with load('fusion/'+k+'.npz') as z:
  assert np.array_equal(z['ids'],tr.id)
  return z['x'].astype(float)

ext=dict(load(d/'ext.npz'))
vec=np.load(d/'vec.npy')
stat=np.load(d/'stat.npy')
tf=load(d/'transfer.npz')
assert np.array_equal(tf['ids'],tr.id)
families={'glm':[0,9,10],'gem':[6,7,8]}
gates=[.1,.3,.75,1.5,100.]
weights=[.025,.05,.1,.2,.4,.8,1.5,3.]
sizes=[8,14,1000]
def one(key,sel=None):
 a,b=foldlist18[key];assert not set(G[a])&set(G[b])
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 heads={};limits={}
 with load(F/f'{key}.npz') as f:
  assert np.array_equal(b,f['ix'])
  A=f['atlas'];B=f['deb']
 for name in ['net','tok']:
  with load(d/f'{name}{seed}_{key}.npz') as z:
   assert np.array_equal(b,z['ix'])
   for k in z.files:
    if k!='ix':heads[k]=norm(z[k])
 for j,x in enumerate(np.split(vec,4,axis=1)+[stat]):
  Z=normalize(StandardScaler().fit(x[a]).transform(x).clip(-5,5))
  for alpha in [.2,2.]:
   heads[f'read{j}_{alpha}']=norm(Ridge(alpha=alpha).fit(Z[a],Y[a]).predict(Z[b]))
  if j in (1,3,4):
   for k,c in families.items():
    aa=a[np.isin(y[a],c)]
    for alpha in [.1,2.]:
     name=f'{k}ridge{j}_{alpha}'
     heads[name]=norm(Ridge(alpha=alpha).fit(Z[aa],Y[aa][:,c]).predict(Z[b]))
     limits[name]=c
 for k,c in dict(ext=list(range(18)),**families).items():
  for subset in ['both','all']:
   stack=[]
   for kind in ['word','char','shape']:
    name=k+kind+subset
    h=ext[('' if k=='ext' else k)+kind+subset][b]
    stack.append(norm(h))
    heads[name]=stack[-1];limits[name]=c
   heads[k+subset]=np.mean(stack,0);limits[k+subset]=c
  if k!='ext':
   h=tf['h'][:,c,:]
   assert (h<0).all()
   for name,x in [('avg',h.mean(2)),('median',np.median(h,2)),('one',h[:,:,0])]:
    x=center(x);heads['style'+k+name]=norm(x[b]-x[a].mean(0));limits['style'+k+name]=c
   heads[k+'blend']=heads[k+'both']+.3*heads[k+'ridge1_2.0']+.25*heads['tok12.0_0.35'][:,c]
   limits[k+'blend']=c
 heads['mix1']=heads['extall']+.35*heads['tok12.0_0.35']
 heads['mix2']=heads['extboth']+.3*heads['con8']+.2*heads['read1_2.0']
 for k,h in heads.items():
  assert np.isfinite(h).all()
  if k in limits and h.shape[1]!=18:
   z=np.zeros((len(b),18));z[:,limits[k]]=h;heads[k]=z
 rec=[]
 for path in sorted(root21.glob(key+'_*.npz')):
  with load(path) as z:ix,g,p=z['ix'],z['g'],z['p']
  ib=loc[ix];assert (ib>=0).all()
  t=y[ix];w=1/(18*np.bincount(t)[t]);idx=np.arange(len(ix))
  rank=np.argsort(-p,axis=1)[:,:2];u,v=rank.T
  gap=p[idx,u]-p[idx,v];size=np.bincount(g)[g]
  skip=np.array([n.startswith(('glm-','gpt-','kimi-')) for n in names])
  r=np.flatnonzero((gap<1.75)&~skip[u]&~skip[v])
  vote=np.zeros(len(ix))
  for l,h in np.unique(rank[r],axis=0):
   m=np.flatnonzero((u==l)&(v==h))
   feat=(ll[:,h]-ll[:,l])*np.sqrt(length)
   left,right=feat[a[y[a]==l]],feat[a[y[a]==h]]
   vote[m]=np.clip((feat[ix[m]]-(left.mean()+right.mean())/2)*(right.mean()-left.mean())/((left.var()+right.var())/2+1e-8),-8,8)
  ref=u.copy();ref[r]=np.where(.44*vote[r]>gap[r],v[r],u[r])
  if sel is None:
   ans,stats=revise(p,g,B[ib],r,rank[r],gap[r],vote[r],u,ref,skip[u],post)
   if stats['changed']<=.02*len(ix):ref=ans
  else:
   with load(Path('fusion/v23')/f'{seed}_{path.name}') as z:
    assert np.array_equal(z['ix'],ix) and np.array_equal(z['ref'],ref)
    if z['ok']:ref=z['ans']
  u=ref;v=np.where(ref==rank[:,0],rank[:,1],rank[:,0])
  delta=w*((t==v).astype(float)-(t==u))
  features={}
  def add(k,h):features[k]=h[idx,v]-h[idx,u]

  for k,h in heads.items():
   add(k,h[ib])
   if k in limits:
    c=limits[k]
    features[k]*=np.isin(u,c)&np.isin(v,c)
  for name in ['avg','median','one']:
   features['style'+name]=sum(features.pop('style'+k+name) for k in families)
  features['keep']=np.zeros(len(ix))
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
labels=['ext','glm','gem','tok','read','dis','con','style','plain','both','mix','best','guard']
locks={}
with ThreadPoolExecutor(3) as pool:
 for i in range(5):
  r=list(pool.map(one,[f'{i}-{k}' for k in range(3)]))
  cfg=r[0][1];assert all(x[1]==cfg for x in r)
  z=np.stack([x[0] for x in r]);rank=z.mean((0,1))-.35*z.std((0,1))
  sel=[]
  for name in labels:
   m=np.array([k[0].startswith(name) or k[0]=='keep' or name in ('best','guard') for k in cfg])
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
