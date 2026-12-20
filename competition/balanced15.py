from qa_eval import *
from sklearn.linear_model import LogisticRegression
from tokenizers import Tokenizer
names=enc.classes_
q=np.load('qa/replay0.npz')['Qwen']
ll=pd.read_parquet('qa/oof_all.parquet').set_index('id').loc[tr.id,['LL_'+s for s in names]].values.astype(float)
mini=normalize(np.load('qa/all-MiniLM-L6-v2.features.npy')[:N,:384])
tok=Tokenizer.from_file('qa/qwen3token.json')
length=np.array([min(512,len(t.ids)+1) for t in tok.encode_batch(X[:N].tolist(),add_special_tokens=False)])
def dual(a,ix,old):
 order=np.argsort(-old,axis=1)[:,:2]
 gap=np.take_along_axis(old,order,axis=1)@np.array([1,-1])
 result=old.argmax(1)
 for i,j in np.unique(order[gap<=.35],axis=0):
  if names[i].split('-')[0] not in ('gemini','claude') or names[i].split('-')[0]!=names[j].split('-')[0]: continue
  l,r=ll[:,i],ll[:,j]
  x=np.c_[(r-l)*np.sqrt(length),(r+l)/2,np.log(length)]
  u,v=a[y[a]==i],a[y[a]==j]
  _,ii,jj=np.intersect1d(G[u],G[v],return_indices=True)
  p,t=x[u[ii]],x[v[jj]]
  cov=.25*(np.cov(p.T)+np.cov(t.T)+np.cov((p-t).T))
  w=np.linalg.solve(.55*cov+.45*np.diag(cov.diagonal()),t.mean(0)-p.mean(0))
  vote=((x[ix]-(p.mean(0)+t.mean(0))/2)@w).clip(-8,8)
  result[(order[:,0]==i)&(order[:,1]==j)&(gap<=.35)&(.4*vote>gap)]=j
 return result
rows=[]
for seed in [38,613]:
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
  d,r=encod('deberta-v3-small'),encod('roberta-base')
  D0,R0=d,r
  wd=solve(d[1],Y[a],assume_a='pos')
  d=d[0]@wd
  r=r[0]@solve(r[1],Y[a],assume_a='pos')
  residual=R0[0]@solve(R0[1],wd,assume_a='pos')
  joint=(R0[0]+D0[0])@solve(R0[1]+D0[1],Y[a],assume_a='pos')
  for rate in [1,.6,.25,.15]:
   keep=np.ones(len(b),bool)
   for c in rng.choice(18,9,replace=False):
    j=np.flatnonzero(y[b]==c)
    keep[rng.permutation(j)[max(1,round(len(j)*rate)):]]=False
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
   base=q[ix]+.5*al[keep]
   old=match(base)
   ref=old.argmax(1)
   deb=match(base+.25*norm(d)[keep])
   ref=deb.argmax(1)
   for k,m in [('ordinary',.15*norm(r)),('residual',.15*norm(residual)),('joint',.25*(norm(joint)-norm(d))),('swap',.25*(norm(r)-norm(d)))]:
    bl=ref
    pr=match(base+.25*norm(d)[keep]+m[keep]).argmax(1)
    ok=pr==y[ix];good=bl==y[ix]
    rows.append([seed,f,rate,k,ba(y[ix],bl),ba(y[ix],pr),sum(ok&~good),sum(~ok&good)])
 print(seed,flush=True)
df=pd.DataFrame(rows,columns='seed fold rate model base BA corrected lost'.split())
df['delta']=df.BA-df.base
df.to_csv('fusion/balanced15.csv',index=False)
print(df.groupby(['model','rate']).delta.mean().unstack())
print(df.groupby(['model','seed']).delta.mean().unstack())
