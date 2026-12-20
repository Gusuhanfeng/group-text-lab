import sys
import qa_eval, fusion.top8
sys.modules['dp_fusion']=qa_eval
sys.modules['top8']=fusion.top8
from fusion.run8 import fuse
from qa_eval import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from pathlib import Path
names=enc.classes_
q=np.load('qa/replay0.npz')['Qwen']
l=pd.read_parquet('qa/oof_all.parquet').set_index('id').loc[tr.id,['LL_'+s for s in names]].values.astype(float)
l-=l.mean(1,keepdims=True)
mini=normalize(np.load('qa/all-MiniLM-L6-v2.features.npy')[:N,:384])
rows=[]; errors=[]
from fusion.top8 import *
import json
top=np.argsort(-q,axis=1)[:,:8]
x=sparse(top,np.take_along_axis(l,top,axis=1))
def fit_head(a):
 def head(ix):
  st=StandardScaler().fit(x[ix])
  m=LogisticRegression(C=.1,max_iter=800).fit(st.transform(x[ix]),y[ix])
  return [v.tolist() for v in (st.mean_,st.scale_,m.coef_,m.intercept_)]
 return dict(main=head(a),gem=head(a[np.isin(names[y[a]],['gemini-3.7-flash','gemini-3.8-flash'])]))
for seed in [1214,513]:

 rng=np.random.default_rng(seed)
 for f,(a,b) in enumerate(folds(seed)):
  assert not set(G[a])&set(G[b])
  h=fit_head(a)
  for rate in [1,.6,.25]:
   keep=rng.random(len(b))<np.where(np.isin(y[b],rng.choice(18,9,replace=False)),rate,1)
   ix=b[keep]
   T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
   D=np.clip(1-.55*(T@T.T).toarray()-.45*(mini[ix]@mini[ix].T),0,2)
   groups=fcluster(linkage(squareform(D,checks=False),method='average'),.72,criterion='distance')
   def match(s):
    p=softmax(s*.65,axis=1)
    for g in np.unique(groups):
     j=np.where(groups==g)[0]
     if 2<=len(j)<=18:p[j]=post(s[j]*.65)
    return np.log(p.clip(1e-15))
   for proxy,raw in [('raw',q[ix]),('prior',.5*q[ix]+.5*match(q[ix])),('strong',match(q[ix]))]:
    cand8=np.argsort(-raw,axis=1)[:,:8]

    if proxy=='raw':continue
    ll=np.take_along_axis(l[ix],cand8,axis=1)
    gap=np.take_along_axis(raw,cand8[:,0:1],1).ravel()-np.take_along_axis(raw,cand8[:,1:2],1).ravel()
    old=raw.argmax(1)
    for frac in [.1,.25,.5,1]:
     target=round(frac*len(ix))
     chunks=[np.flatnonzero(groups==g) for g in np.unique(groups)]
     chunks.sort(key=lambda c:gap[c].mean())
     j=np.concatenate(chunks[:max(1,np.searchsorted(np.cumsum(list(map(len,chunks))),target,side="right"))])
     def run(j,old):
      return fuse(raw,old,groups,j,ll[j],dict(heads=h,names=names), 'fixed')
     pred=run(j,old)
     assert np.all((pred==old)|np.isin(np.arange(len(old)),j))
     if f==0 and rate==1:
      assert np.array_equal(pred,run(j[::-1],old))
      alt=(old+1)%18
      assert np.array_equal(alt,run(j,alt))
     rows.append([seed,f,rate,proxy,frac,ba(y[ix],old),ba(y[ix],pred)])
pd.DataFrame(rows,columns='seed fold rate proxy fraction base BA'.split()).to_csv('fusion/groups8.csv',index=False)
