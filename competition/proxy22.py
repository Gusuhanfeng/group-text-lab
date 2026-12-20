import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from qa_eval import *
from sklearn.linear_model import LogisticRegression
from tokenizers import Tokenizer
names=enc.classes_
q=np.load('qa/replay0.npz')['Qwen']
ll=pd.read_parquet('qa/oof_all.parquet').set_index('id').loc[tr.id,['LL_'+s for s in names]].values.astype(float)
mini=normalize(np.load('qa/all-MiniLM-L6-v2.features.npy')[:N,:384])
tok=Tokenizer.from_file('qa/qwen3token.json')
length=np.array([min(384,len(t.ids)+1) for t in tok.encode_batch(X[:N].tolist(),add_special_tokens=False)])
def dual(a,ix,old,weight):
 order=np.argsort(-old,axis=1)[:,:2]
 gap=np.take_along_axis(old,order,axis=1)@np.array([1,-1])
 result=old.argmax(1)
 for i,j in np.unique(order[gap<1.75],axis=0):
  if any(names[c].startswith(('glm-','gpt-','kimi-')) for c in (i,j)):continue
  selected=(order[:,0]==i)&(order[:,1]==j)&(gap<1.75)
  diff=(ll[:,j]-ll[:,i])*np.sqrt(length)
  u,v=diff[a[y[a]==i]],diff[a[y[a]==j]]
  delta=((diff[ix]-(u.mean()+v.mean())*.5)*(v.mean()-u.mean())/((v.var()+u.var())*.5+1e-8)).clip(-8,8)
  margin=gap-weight*delta
  result[selected&(margin<0)]=j
  if names[i].split('-')[0]!=names[j].split('-')[0]:continue
  l,r=ll[:,i],ll[:,j]
  x=np.c_[(r-l)*np.sqrt(length),(r+l)/2,np.log(length)]
  u,v=a[y[a]==i],a[y[a]==j]
  _,ii,jj=np.intersect1d(G[u],G[v],return_indices=True)
  p,t=x[u[ii]],x[v[jj]]
  cov=.25*(np.cov(p.T)+np.cov(t.T)+np.cov((p-t).T))
  w=np.linalg.solve(.55*cov+.45*np.diag(cov.diagonal()),t.mean(0)-p.mean(0))
  vote=((x[ix]-(p.mean(0)+t.mean(0))/2)@w).clip(-8,8)
  close=selected&(np.abs(margin)<=.35)
  result[close]=np.where((weight*vote)[close]>gap[close],j,i)
 return result
rows=[]
dist=np.load('fusion/distil15.npz')
assert (dist['ids']==tr.id.to_numpy(dtype=str)).all()
family=np.array([n.split('-')[0] for n in names])
import sys
tag='proxy22'
Path('fusion/v21_proxy22').mkdir(exist_ok=True)
for seed in [22017,22039,22061]:
 rng=np.random.default_rng(seed)
 for f,(a,b) in enumerate(folds(seed)):
  assert not set(G[a])&set(G[b])
  z=ll-ll.mean(1,keepdims=True)
  sc=StandardScaler().fit(z[a])
  al=LogisticRegression(C=.1,max_iter=500).fit(sc.transform(z[a]),y[a]).predict_log_proba(sc.transform(z[b]))
  def encod(key):
   z=np.load('qa/'+key+'.features.npy')[:N]
   z=normalize(StandardScaler().fit(z[a]).transform(z).clip(-5,5))
   K=z@z.T
   return K[np.ix_(b,a)],K[np.ix_(a,a)]+np.eye(len(a))*.5

  K,H=encod('deberta-v3-small')
  d=K@solve(H,Y[a],assume_a='pos')
  for rate in ['uniform','skew','family','blocks','variable','rare','full','mild','strong']:
   yc=rng.permutation(np.linspace(.25,1,18))
   if rate=='uniform':yc[:]=.55
   if rate=='family':yc=np.repeat(rng.permutation([.25,.4,.6,.8,.9,1.]),[5,4,2,5,1,1])
   if rate in ['blocks','full']:yc[:]=1
   if rate=='rare':yc=rng.permutation([1.]*9+[.2]*9)
   if rate in ('mild','strong'):yc=rng.permutation([1.]*9+([.5] if rate=='mild' else [.33])*9)
   keep=np.ones(len(b),bool)
   for c in range(18):
    j=np.flatnonzero(y[b]==c)
    if rate=='blocks':
     keep[j]=((pd.factorize(G[b])[0][j]%2)==(c%2))
    elif rate=='variable':
     prob=np.clip(yc[c]*np.where(pd.factorize(G[b])[0][j]%2==0,1.2,.6),.1,1.)
     keep[j]=rng.random(len(j))<prob
    else:keep[rng.permutation(j)[max(1,round(len(j)*yc[c])):]]=False
    if not keep[j].any():keep[j[0]]=True
   assert np.unique(y[b][keep]).size==18
   ix=b[keep]
   T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
   D=np.clip(1-.55*(T@T.T).toarray()-.45*(mini[ix]@mini[ix].T),0,2)
   groups=fcluster(linkage(squareform(D,checks=False),method='average'),.72,criterion='distance')
   def match(s):
    p=softmax(s*.65,axis=1)
    for g in np.unique(groups):
     j=np.flatnonzero(groups==g)
     if 2<=len(j)<=18:p[j]=post(s[j]*.65)
    return np.log(p.clip(1e-15))

   base=q[ix]+.5*al[keep]+.25*norm(d)[keep]

   old=match(base)

   baseline=dual(a,ix,old,.44)
   freq=np.exp(old).mean(0)
   ratio=freq.std()/freq.mean()
   cnt=np.bincount(groups)[groups]
   calibrated=old.copy()
   if ratio>.25:
    odds=np.clip(freq/np.quantile(freq,.85)*.87,.05,.93)
    adjusted=match(base+(.55/.65)*np.log(odds/(1-odds)))-.55*np.log(freq*18)
    mask=(cnt>=3)&(cnt<18)
    calibrated[mask]=adjusted[mask]
   variants={'calibration':dual(a,ix,calibrated,.44)}
   order=np.argsort(-old,axis=1)[:,:2]
   gap=np.take_along_axis(old,order,axis=1)@np.array([1,-1])
   # Adapt to the arriving pair margin. Actual Kimi probe is unavailable here.
   wt=.44-.14*np.clip((gap-.25)/1.25,0,1)
   variants['dynamic']=dual(a,ix,old,wt)

   def combine(scores):
    top=np.sort(scores,axis=1)[:,-2:]
    return dual(a,ix,scores,.44-.14*np.clip((top[:,1]-top[:,0]-.25)/1.25,0,1))
   variants['combined']=combine(calibrated)
   assert np.array_equal(combine(old),variants['dynamic'])
   if ratio<=.25:assert np.array_equal(variants['combined'],variants['dynamic'])
   # Apply a fixed correction only when the original tiebreak preserved the top class.
   i=np.arange(len(ix))
   top1,top2=order.T
   shift=np.zeros_like(old)
   for grp in np.unique(groups):
    m=np.flatnonzero(groups==grp)
    if 2<=len(m)<=14:
     h=norm(d)[keep][m]
     shift[m]=(h-h.sum(0))/(len(m)-1)
   for key0,pred0 in [('plain',baseline),('stack',variants['combined'])]:
    for cutoff in [.15,.4]:
     use=(pred0==top1)&(gap<cutoff)&(gap<.2*(shift[i,top2]-shift[i,top1]))
     variants[key0+str(cutoff)]=np.where(use,top2,pred0)
   np.savez_compressed(f'fusion/v21_{tag}/{seed}_{f}_{rate}.npz',ix=ix,y=y[ix],baseline=baseline,**variants)
   for key,pr in variants.items():
    good=baseline==y[ix];ok=pr==y[ix]
    rows.append([seed,f,rate,key,ba(y[ix],baseline),ba(y[ix],pr),sum(ok&~good),sum(good&~ok),sum(pr!=baseline)])
 print(seed,flush=True)
df=pd.DataFrame(rows,columns='seed fold rate model base score fixed lost changes'.split())
df['delta']=df.score-df.base
assert len(df)==945 and not df.isna().any().any()
df.to_csv(f'fusion/v21_{tag}/metrics.csv',index=False)
print(df.groupby(['model','rate']).delta.mean().unstack().T)
print(df.groupby(['model','seed']).delta.mean())
print(df.groupby('model').agg({'delta':'mean','changes':'sum','fixed':'sum','lost':'sum'}))
