from prep21 import *
from pairs24 import candidates
from scipy.special import softmax
from sklearn.linear_model import Ridge
from fusion23 import revise
from tokenizers import Tokenizer
tok=Tokenizer.from_file('qa/qwen3token.json')
length=np.array([min(len(x.ids)+1,384) for x in tok.encode_batch(X[:N].tolist(),add_special_tokens=False)])
d=Path('fusion/local24');out=d/('methods'+str(seed));out.mkdir(exist_ok=True)
def read(k):
 with load('fusion/'+k+'.npz') as z:
  assert np.array_equal(z['ids'],tr.id)
  return z['x'].astype(float)
finger=np.c_[read('mix21/finger'),read('research19/distilgpt2'),L,S]
emb=[read('test22/qwen')[:,1024:],read('research19/styledistance')]
experts=[q,L,S]
def meta(x):
 z=norm(x);top=np.sort(z)[:,-2:]
 return np.c_[top,top[:,1]-top[:,0],softmax(z,1).max(1),np.eye(18)[x.argmax(1)]]
metaX=np.column_stack([meta(x) for x in experts]+[np.log1p(length)])
gates=[.1,.3,.75,2.,100.]
weights=[.025,.05,.1,.2,.4,.8,1.5,3.]
sizes=[8,14,18,1000]
def one(key,sel=None):
 a,b=foldlist18[key];assert not set(G[a])&set(G[b])
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 heads={}
 with load(d/f'expert{seed}_{key}.npz') as e:
  pairs={tuple(x):j for j,x in enumerate(e['ab'])}
  outs=[e[str(i)] for i in (4,8,12)]
 with load(F/f'{key}.npz') as f:
  assert np.array_equal(b,f['ix'])
  A=f['atlas'];B=f['deb'];raw=.65*(q[b]+.5*A+.25*B)
 Z=normalize(StandardScaler().fit(finger[a]).transform(finger).clip(-5,5))
 for alpha in [.1,1,10]:
  heads['finger'+str(alpha)]=norm(Ridge(alpha=alpha).fit(Z[a],Y[a]).predict(Z[b]))
 target=np.stack([x[a].argmax(1)==y[a] for x in experts],1).astype(float)
 for alpha in [1,30]:
  r=Ridge(alpha=alpha).fit(metaX[a],target).predict(metaX[b])
  for temp in [2,6]:
   heads[f'moe{alpha}_{temp}']=(softmax(r*temp,1)[:,:,None]*np.stack([norm(x[b]) for x in experts],1)).sum(1)
 for smooth in [.2,2]:
  scores=[]
  for x in experts:
   cm=Y[a].T@np.eye(18)[x[a].argmax(1)]+smooth
   scores.append(np.log(cm/cm.sum(1,keepdims=True)).T[x[b].argmax(1)])
  heads['bayes'+str(smooth)]=sum(scores)
  heads['bayesaux'+str(smooth)]=sum(scores[1:])
 vectors=[normalize(x-x[a].mean(0)) for x in emb]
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
  for k,h in heads.items():add(k,h[ib])
  for j,x in enumerate(vectors):
   sim=x[ix]@x[ix].T
   sim[g[:,None]==g[None,:]]=0
   for th in [.8,.97]:
    conf=softmax(p,1).max(1)
    pseudo=np.eye(18)[u]*(conf>th)[:,None]
    add(f'tta{j}_{th}',norm((sim@pseudo)/(3+pseudo.sum(0))))
  valid=np.flatnonzero((size>=2)&(size<=18))
  groups,gi=np.unique(g[valid],return_inverse=True)
  ci=np.empty(len(valid),int);ci[np.argsort(gi,kind='stable')]=np.arange(len(gi))-np.repeat(np.cumsum(np.bincount(gi))-np.bincount(gi),np.bincount(gi))
  for temp in [.6,1.,1.6]:
   z=np.ones((len(groups),18,18))
   z[gi,ci]=softmax(temp*raw[ib[valid]],1)
   for _ in range(25):
    z/=z.sum(2,keepdims=True);z/=z.sum(1,keepdims=True)
   h=np.zeros_like(p);h[valid]=np.log(z[gi,ci].clip(1e-25))/temp-raw[ib[valid]]
   add('ot'+str(temp),h)
  val=np.zeros((3,len(ix)))
  for j,m,n in candidates(ix,g,p):
   k=pairs[tuple(sorted((ix[m],ix[n])))]
   s=np.array([x[k,j] for x in outs])*np.sign(ix[n]-ix[m])
   val[:,m]-=s;val[:,n]+=s
  for name,x in zip(['cross','lora8','lora12'],val):features[name]=np.where(u==rank[:,0],x,-x)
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
labels=['finger','moe','bayes','tta','ot','cross','lora','best','guard']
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
