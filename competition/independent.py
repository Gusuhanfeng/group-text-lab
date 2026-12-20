from qa_eval import *
import zlib,itertools
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
q=np.load('qa/replay0.npz')['Qwen']
names=enc.classes_
ll=pd.read_parquet('qa/oof_all.parquet').set_index('id').loc[tr.id,['LL_'+s for s in names]].values.astype(float)
mini=normalize(np.load('qa/all-MiniLM-L6-v2.features.npy')[:N,:384])
length=np.array([len(t.encode()) for t in X[:N]]).clip(1)
texts=[t.encode()[:1400] for t in X[:N]]
def compress(a,b):
 def entropy(buf,d):
  z=zlib.compressobj(2,zdict=d)
  return len(z.compress(buf)+z.flush())
 out=[]
 for c in range(18):
  data=[texts[i] for i in a[y[a]==c]]
  dictionaries=[b'\n'.join(t[:480] for t in data[j::2])[-32768:] for j in range(2)]
  out.append([sum(entropy(texts[i],d) for d in dictionaries) for i in b])
 s=-np.array(out).T.astype(float)
 return (s-s.mean(1,keepdims=True))/s.std(1,keepdims=True).clip(.5)
def paired(a,b):
 s=np.zeros((len(b),18))
 for i,j in itertools.combinations(range(18),2):
  if names[i].split('-')[0]!=names[j].split('-')[0]:continue
  l,r=ll[:,i],ll[:,j]
  x=np.c_[(r-l)*np.sqrt(length),(r+l)/2,np.log(length)]
  u,v=a[y[a]==i],a[y[a]==j]
  _,ii,jj=np.intersect1d(G[u],G[v],return_indices=True)
  p,t=x[u[ii]],x[v[jj]]
  cov=.25*(np.cov(p.T)+np.cov(t.T)+np.cov((p-t).T))
  w=np.linalg.solve(.55*cov+.45*np.diag(cov.diagonal()),t.mean(0)-p.mean(0))
  vote=((x[b]-(p.mean(0)+t.mean(0))/2)@w).clip(-4,4)
  s[:,i]-=vote/2;s[:,j]+=vote/2
 return s/np.array([sum(k.split('-')[0]==n.split('-')[0] for k in names) for n in names])
Ks={}
for key,txt in [('masked',list(map(mask,X[:N]))),('punct',[re.sub(r'\w+','W',t) for t in X[:N]]),('char',X[:N])]:
 A=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=5,max_features=32000,sublinear_tf=True,dtype=np.float32).fit_transform(txt)
 Ks[key]=(A@A.T).toarray()
 print(key,flush=True)
def style(a,b):
 s=[]
 for key in ['masked','punct','char','deberta-v3-small.features','roberta-base.features']:
  z=Ks[key] if key in Ks else np.load('qa/'+key+'.npy')[:N]
  if z.shape[1]==N:K=z
  else:
   z=normalize(StandardScaler().fit(z[a]).transform(z).clip(-5,5))
   K=z@z.T
  v=solve(K[np.ix_(a,a)]+np.eye(len(a))*.5,Y[a],assume_a='pos')
  s.append(K[np.ix_(b,a)]@v)
 return [norm(np.mean(m,0)) for m in [s[:3],s[3:]]]
rows=[]
for seed in [915,1215]:
 rng=np.random.default_rng(seed)
 results={}
 for f,(a,b) in enumerate(folds(seed)):
  assert not set(G[a])&set(G[b])
  sty,emb=style(a,b)
  cp=compress(a,b)
  pair=paired(a,b)
  z=ll-ll.mean(1,keepdims=True)
  sc=StandardScaler().fit(z[a])
  al=LogisticRegression(C=.1,max_iter=500).fit(sc.transform(z[a]),y[a]).predict_log_proba(sc.transform(z[b]))
  for key,m in dict(style=sty,encoder=emb,compression=cp,paired=pair,atlas=al).items():
   results.setdefault(key,np.zeros_like(q))[b]=m
  for rate in [1,.6,.25]:
   keep=rng.random(len(b))<np.where(np.isin(y[b],rng.choice(18,9,replace=False)),rate,1)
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
   base=q[ix]+.5*al[keep]
   old=match(base)
   ref=old.argmax(1)
   for k,m in dict(style=.25*sty,encoder=.25*emb,compression=.25*cp,paired=.5*pair,combined=.15*(sty+emb+cp)+.35*pair).items():
    m=m[keep]
    for pos,score in [('before',match(base+m)),('after',old+.65*m)]:
     p=score.argmax(1)
     ok=p==y[ix];r=ref==y[ix]
     rows.append([seed,f,rate,k,pos,ba(y[ix],ref),ba(y[ix],p),sum(ok&~r),sum(~ok&r)])
  print(seed,f,flush=True)
 np.savez_compressed('fusion/independent%d.npz'%seed,**results)
d=pd.DataFrame(rows,columns='seed fold rate model pos base BA gain loss'.split())
d['delta']=d.BA-d.base
d.to_csv('fusion/independent.csv',index=False)
print(d.groupby(['model','pos','rate']).delta.mean().unstack())
