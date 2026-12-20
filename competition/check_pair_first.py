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
for seed in [73,918]:
 rng=np.random.default_rng(seed)
 for f,(a,b) in enumerate(folds(seed)):
  assert not set(G[a])&set(G[b])
  def cal(x):
   st=StandardScaler().fit(x[a])
   return LogisticRegression(C=.1,max_iter=800).fit(st.transform(x[a]),y[a]).predict_log_proba(st.transform(x[b]))
  from fusion.rules import calibrate
  w,c=calibrate(l[a],y[a])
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
   raw=q[ix]; base=match(raw)
   top=np.argsort(-raw,axis=1)[:,:2]
   i,j=top.T
   m=np.arange(len(ix))
   vote=np.clip(w[i,j]*(l[ix,i]-l[ix,j])+c[i,j],-3,3)
   methods={'base':base}
   for mode in ['all','protect','gemini']:
    mask=raw[m,i]-raw[m,j]<1
    if mode=='protect':mask &= ~np.array([x.startswith(('glm-','gpt-')) for x in names])[top].any(1)
    if mode=='gemini':mask &= np.array([x.startswith('gemini-') for x in names])[top].all(1)
    zz=raw.copy()
    zz[m,i]+=.15*mask*vote
    zz[m,j]-=.15*mask*vote
    res=match(zz)
    if mode=='protect':
     fixed=np.array([x.startswith(('glm-','gpt-')) for x in names])
     freeze=fixed[base.argmax(1)]|fixed[res.argmax(1)]
     res[freeze]=base[freeze]
    methods[mode]=res
   for n,v in methods.items():
    ref=base.argmax(1); cand=v.argmax(1)
    rows.append((seed,f,rate,n,ba(y[ix],cand),int(((ref!=y[ix])&(cand==y[ix])).sum()),int(((ref==y[ix])&(cand!=y[ix])).sum())))
    if rate==1 and seed==73:errors.extend(zip(ix,[n]*len(ix),names[y[ix]],names[cand]))
pd.DataFrame(rows,columns='seed fold rate method BA corrected lost'.split()).to_csv('fusion/pair_first.csv',index=False)
pd.DataFrame(errors,columns='row method true pred'.split()).to_csv('fusion/pair_first_errors.csv',index=False)
