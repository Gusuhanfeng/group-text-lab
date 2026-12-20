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
 pred={'Qwen':q}
 for a,b in folds(seed):
  T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[b])
  D=np.clip(1-.55*(T@T.T).toarray()-.45*(mini[b]@mini[b].T),0,2)
  labels=fcluster(linkage(squareform(D,checks=False),method='average'),.72,criterion='distance')
  st=StandardScaler().fit(l[a])
  atlas=LogisticRegression(C=.1,max_iter=500).fit(st.transform(l[a]),y[a]).predict_log_proba(st.transform(l[b]))
  pred.setdefault('ATLAS-cal',q.copy())[b]=atlas
  for w in [0,.25,.5]:
   s=q[b]+w*atlas
   pred.setdefault('blend'+str(w),q.copy())[b]=s
   for t in [.65,1]:pred.setdefault('dp%s_t%s'%(w,t),q.copy())[b]=s
   for g in np.unique(labels):
    j=np.where(labels==g)[0]
    if 2<=len(j)<=18:
     for t in [.65,1]:
      p=post(s[j]*t)
      pred.setdefault('dp%s_t%s'%(w,t),q.copy())[b[j]]=np.log(p.clip(1e-30))
 for k,v in pred.items():
  ok=v.argmax(1)==y;ref=q.argmax(1)==y
  rows.append((seed,k,score(v),sum(ok&~ref),sum(~ok&ref),*[round(ba(y[b],v[b].argmax(1))-ba(y[b],q[b].argmax(1)),4) for a,b in folds(seed)]))
  print(*rows[-1],flush=True)
 np.savez_compressed('qa/replay%d.npz'%seed,**pred)
pd.DataFrame(rows,columns=['split','method','BA','corrected','lost','delta1','delta2','delta3','delta4','delta5']).to_csv('qa/replay.csv',index=False)
