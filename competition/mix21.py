from prep21 import *
from spec20 import pairmap,d20
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.linear_model import Ridge
d=Path('fusion/mix21')
with load(d/'finger.npz') as f:
 assert np.array_equal(f['ids'],tr.id)
 M=f['x']
with load('fusion/research19/distilgpt2.npz') as f:
 assert np.array_equal(f['ids'],tr.id)
 D=f['x']
signals=[M,np.c_[M,D],np.c_[M,D,aux,L,S],np.c_[M,L,S]]
length=np.array([len(x) for x in X[:N]])
code=np.array([bool(re.search(r'```|\\frac|\\begin|\$\$',x)) for x in X[:N]])
wts=[.015,.04,.08,.16,.32,.6,1.,1.6]
gates=[.08,.22,.5,1.,2.,100.]
def evaluate(key,selected=None):
 a,b=foldlist18[key]
 assert not set(G[a])&set(G[b])
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 heads={}
 for j,x in enumerate(signals):
  x=StandardScaler().fit(x[a]).transform(x).clip(-5,5)
  for c in [.1,1.,10.,100.]:
   heads[f'fp{j}_{c}']=norm(Ridge(alpha=c*len(a)/10).fit(x[a],Y[a]).predict(x[b]))
 with load(F/f'{key}.npz') as f:
  assert np.array_equal(b,f['ix'])
  A=f['atlas'];B=f['deb'];raw=.65*(q[b]+.5*A+.25*B)
 with load(d20/f'k{seed}_{key}.npz') as f:
  assert np.array_equal(b,f['ix'])
  experts=np.mean([np.sign(f[k]) for k in f.files if k.startswith(('mined_','contrast_','binary_'))],axis=0)
 result=[]
 for path in sorted(root21.glob(key+'_*.npz')):
  if path.stem.startswith('check'):continue
  with load(path) as z:ix,g,p=z['ix'],z['g'],z['p']
  t=y[ix];w=1/(18*np.bincount(t)[t]);idx=np.arange(len(ix))
  ib=loc[ix];assert (ib>=0).all()
  s=raw[ib];at=A[ib];de=B[ib]
  u,v=np.argsort(-p,axis=1)[:,:2].T
  gap=p[idx,u]-p[idx,v]
  gain=w*((t==v).astype(float)-(t==u))
  groups=[np.flatnonzero(g==j) for j in np.unique(g)]
  groups=[m for m in groups if 2<=len(m)<=18]
  size=np.bincount(g)[g]
  feat={}
  def add(name,h):
   feat[name]=h[idx,v]-h[idx,u]
  for k,h in heads.items():add(k,h[ib])
  for nm,mat in [('semantic',mini[ix]),('style',normalize(aux[ix])),('prob',normalize(softmax(s,axis=1)))]:
   for temp in [0,3,10,25]:
    val=np.zeros((3,len(ix),18))
    for m in groups:
     score=temp*(mat[m]@mat[m].T);np.fill_diagonal(score,-np.inf)
     cross=softmax(score,axis=1)
     val[:,m]=-(cross@np.stack([softmax(s[m],axis=1),at[m],de[m]]))
    for j,h in enumerate(val):add(f'att{nm}_{temp}_{j}',h)
  pair=pairmap[u,v];e=np.where(pair>=0,experts[ib,pair]*np.where(u<v,-1,1),0)
  conf=softmax(s,axis=1).max(1)
  for name,gate in dict(short=length[ix]<500,long=length[ix]>900,code=code[ix],plain=~code[ix],uncertain=conf<.65,small=size<=8,large=size>=12,same=pair>=0,blend=1-conf,agree=at.argmax(1)==de.argmax(1)).items():
   for j,h in enumerate([at,de,at-de,heads['fp2_10.0'][ib],-at,-de]):
    add(f'dyn{name}_{j}',gate[:,None]*h)
   feat['dyn'+name+'_expert']=gate*e
  preds=[];cfg=[];scores=[]
  for kind in ['att','fp','dyn']:
   keys=[k for k in feat if k.startswith(kind)]
   diff=np.stack([feat[k] for k in keys])
   valid=((gap<np.array(gates)[:,None,None])&(gap<diff[:,None,None,:]*np.array(wts)[:,None])).reshape(-1,len(ix))
   cfg.extend(itertools.product(keys,gates,wts));scores.extend(valid@gain)
   if selected is not None:
    for j in selected:
     if len(cfg)-len(valid)<=j<len(cfg):preds.append((j,np.where(valid[j-len(cfg)],v,u)))
  adjust=np.zeros_like(p);adjust[idx,v]=e/2;adjust[idx,u]=-e/2
  for nm,h in [('base',np.zeros_like(p)),('expert',adjust),('atlas',at),('fp',heads['fp2_10.0'][ib])]:
   for alpha in ([0] if nm=='base' else [.12,.4,.9]):
    for method in ['map','risk','soft']:
     answer=u.copy()
     for m in groups:
      r=(s if method=='map' else p)[m]+alpha*h[m]
      if method=='soft':
       mat=softmax(r,axis=1)
       for _ in range(6):
        mat/=np.maximum(1,mat.sum(0));mat/=mat.sum(1,keepdims=True)
       answer[m]=mat.argmax(1)
      else:
       _,answer[m]=linear_sum_assignment(-(r if method=='map' else softmax(r,axis=1)))
       assert len(np.unique(answer[m]))==len(m)
     for minsize in [2,8,14,18]:
      yhat=np.where(size>=minsize,answer,u)
      if selected is not None and len(cfg) in selected:preds.append((len(cfg),yhat))
      cfg.append(('joint'+nm,alpha,method,minsize))
      scores.append(w@((yhat==t).astype(float)-(u==t)))
  if selected is not None:
   pred=np.stack([dict(preds)[j] for j in selected])
   assert np.allclose(((pred==t).astype(float)-(u==t))@w,np.array(scores)[selected])
   np.savez(root21/('check_'+path.name),ix=ix,ref=u,pred=pred)
  result.append((path.stem.split('_')[-1],np.asarray(scores)))
 assert len(result)==(7 if selected is None else 19)
 return np.stack([np.mean([x for k,x in result if k==scene],0) for scene in scenes]),cfg

labels=['att','fp','dyn','joint','best','stable']
locks={}
with ThreadPoolExecutor(3) as pool:
 for i in range(5):
  r=list(pool.map(evaluate,[f'{i}-{k}' for k in range(3)]))
  cfg=r[0][1];assert all(x[1]==cfg for x in r)
  z=np.stack([x[0] for x in r])
  rank=z.mean((0,1))-.3*z.std((0,1))
  sel=[]
  for name in labels:
   m=np.array([k[0].startswith(name) or name in ('best','stable') for k in cfg])
   if name=='stable':m&=(z[:,0].mean(0)>=0)&(z.mean(1).min(0)>=-1e-10)
   sel.append(int(np.where(m,rank,-np.inf).argmax()))
  locks[str(i)]=sel
  np.savez(root21/f'dev{i}.npz',z=z)
  log(i,len(cfg),sel)
 (root21/'locks.json').write_text(json.dumps(dict(labels=labels,cfg=cfg,locks=locks)))
 def test(k):
  z,config=evaluate(k,locks[k]);assert cfg==config
  return pd.DataFrame(z[:,locks[k]],index=scenes,columns=labels).assign(fold=int(k))
 df=pd.concat(pool.map(test,locks))
 df.to_csv(root21/'outer.csv')
 print(df.groupby(level=0).mean().to_string());print(df.mean())
