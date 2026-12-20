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
Path('fusion/heads.json').write_text(json.dumps(dict(names=names.tolist(),heads=fit_head(np.arange(N)))))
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
    methods=variants(raw,sparse(cand8,np.take_along_axis(l[ix],cand8,axis=1)),h,names)
    if proxy=='raw':methods={k:match(v) for k,v in methods.items()}
    else:
     for k in list(methods):
      if k=='base':continue
      methods[k]=np.log(.5*softmax(methods[k],axis=1)+.5*np.exp(match(methods[k])))
      protect=np.array([s.startswith(('glm-','gpt-')) for s in names])
      mask=protect[raw.argmax(1)]|protect[methods[k].argmax(1)]
      methods[k][mask]=raw[mask]
    base=methods['base']
    for n,v in methods.items():
     ref=base.argmax(1);cand=v.argmax(1)
     rows.append((seed,f,rate,proxy,n,ba(y[ix],cand),sum((ref!=y[ix])&(cand==y[ix])),sum((ref==y[ix])&(cand!=y[ix]))))
pd.DataFrame(rows,columns='seed fold rate proxy method BA corrected lost'.split()).to_csv('fusion/aligned.csv',index=False)
