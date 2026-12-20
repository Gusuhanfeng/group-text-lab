from qa_eval import *
from sklearn.linear_model import LogisticRegression
from tokenizers import Tokenizer
names=enc.classes_
q=np.load('qa/replay0.npz')['Qwen']
ll=pd.read_parquet('qa/oof_all.parquet').set_index('id').loc[tr.id,['LL_'+s for s in names]].values.astype(float)
mini=normalize(np.load('qa/all-MiniLM-L6-v2.features.npy')[:N,:384])
tok=Tokenizer.from_file('qa/qwen3token.json')
length=np.array([min(512,len(t.ids)+1) for t in tok.encode_batch(X[:N].tolist(),add_special_tokens=False)])

import sys
use_lm='lm' in sys.argv
if use_lm:
 data=np.load('fusion/distil15.npz')
 assert np.array_equal(data['ids'],tr.id.to_numpy(dtype=str))
 lm=data['x']
def fit(x,a,b,C=.03):
 scale=StandardScaler().fit(x[a])
 m=LogisticRegression(C=C,max_iter=800).fit(scale.transform(x[a]).clip(-5,5),y[a])
 return m.decision_function(scale.transform(x[b]).clip(-5,5))
def family(z,a,b):
 ans=np.zeros((len(b),18))
 for pref in ['gemini','gpt','claude']:
  c=np.flatnonzero([n.startswith(pref+'-') for n in names])
  j=a[np.isin(y[a],c)]
  pred=fit(np.c_[z[:,c],q[:,c]-q[:,c].mean(1,keepdims=True),np.log(length)],j,b,.1)
  ans[:,c]=(pred-pred.mean(1,keepdims=True)).clip(-5,5)
 return ans
rows=[]
for seed in [320,1512]:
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
  spec=family(z,a,b)
  if use_lm:
   likelihood=fit(lm[:,:12],a,b,.1)
   hidden=fit(lm[:,12:],a,b,.002)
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

   base=q[ix]+.5*al[keep]+.25*norm(d)[keep]
   old=match(base)
   ref=old.argmax(1)
   p=softmax(base*.65,axis=1)
   prior=np.ones(18)
   for _ in range(12):
    u=p*prior
    prior=.2+.8*18*(u/u.sum(1,keepdims=True)).mean(0)

   cnt=np.bincount(groups)[groups]
   # Approximate probabilities of model presence in an incomplete group.
   freq=np.exp(old).mean(0)
   include=np.clip(freq/np.quantile(freq,.85)*.87,.05,.93)
   odds=np.log(include/(1-include))
   shift=np.log(freq*18)
   variants={}
   for strength in [.25,.55,1.]:
    m=base+(strength/.65)*odds
    pred=match(m)-strength*shift
    pr=np.where((cnt>=3)&(cnt<18),pred.argmax(1),ref)
    k='presence'+str(strength)
    bl=ref
    ok=pr==y[ix];good=bl==y[ix]
    rows.append([seed,f,rate,k,ba(y[ix],bl),ba(y[ix],pr),sum(ok&~good),sum(~ok&good)])
 print(seed,flush=True)
df=pd.DataFrame(rows,columns='seed fold rate model base BA corrected lost'.split())
df['delta']=df.BA-df.base
df.to_csv('fusion/presence15.csv',index=False)
print(df.groupby(['model','rate']).delta.mean().unstack())
print(df.groupby(['model','seed']).delta.mean().unstack())
