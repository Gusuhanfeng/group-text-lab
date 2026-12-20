from qa_eval import *
from sklearn.linear_model import LogisticRegression
d=np.load('qa/oof__q38r4__oof.npz',allow_pickle=False)
names=enc.classes_
q=pd.DataFrame(d['lp'],index=d['ids'],columns=d['labels']).loc[tr.id,names].values.astype(float)
l=pd.read_parquet('qa/oof_all.parquet').set_index('id').loc[tr.id,['LL_'+s for s in names]].values
assert q.shape==l.shape==(N,18) and np.isfinite(q+l).all()
l=l-l.mean(1,keepdims=True)
mini=normalize(np.load('qa/all-MiniLM-L6-v2.features.npy')[:N,:384])

rows=[]
for seed in [0,2026]:
 rng=np.random.default_rng(420)
 for rate in [1,.7,.4,.15]:
  for rep in range(1 if rate==1 else 3):
   ids=np.where(rng.random(N)<np.where(np.isin(y,rng.choice(18,9,replace=False)),rate,1.))[0]
   preds=[]
   for a,b in folds(seed):
    b=b[np.isin(b,ids)]
    T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[b])
    D=np.clip(1-.55*(T@T.T).toarray()-.45*(mini[b]@mini[b].T),0,2)
    labels=fcluster(linkage(squareform(D,checks=False),method='average'),.72,criterion='distance')
    atlas=np.load('qa/replay%d.npz'%seed)['ATLAS-cal'][b]
    s=q[b]+.5*atlas
    p0=q[b].copy();p1=s.copy()
    for g in np.unique(labels):
     j=np.where(labels==g)[0]
     if 2<=len(j)<=18:
      p0[j]=post(q[b[j]]*.65)
      p1[j]=post(s[j]*.65)
    preds.append(np.array([y[b],q[b].argmax(1),s.argmax(1),p0.argmax(1),p1.argmax(1)]))
   ref,*out=np.hstack(preds)
   rows.append([seed,rate,rep,len(ref)]+[round(ba(ref,v),6) for v in out])
   print(*rows[-1],flush=True)
   pd.DataFrame(rows,columns=['split','retention','repeat','n','Qwen','blend','QwenDP','blendDP']).to_csv('qa/strong.csv',index=False)
