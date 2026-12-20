from qa_eval import *
from fusion.rules import calibrate,review,pairs,choose
names=enc.classes_
ll=pd.read_parquet('qa/oof_all.parquet').set_index('id').loc[tr.id,['LL_'+s for s in names]].values.astype(float)
mini=normalize(np.load('qa/all-MiniLM-L6-v2.features.npy')[:N,:384])
summary=[]
for seed in [0,2026]:
 d=np.load('qa/replay%d.npz'%seed)
 rng=np.random.default_rng(54)
 pred={}
 for f,(a,b) in enumerate(folds(seed)):
  params=calibrate(ll[a],y[a])
  for rate in [1,.7,.4,.15]:
   ix=b[rng.random(len(b))<np.where(np.isin(y[b],rng.choice(18,9,replace=False)),rate,1)]
   T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
   D=np.clip(1-.55*(T@T.T).toarray()-.45*(mini[ix]@mini[ix].T),0,2)
   groups=fcluster(linkage(squareform(D,checks=False),method='average'),.72,criterion='distance')
   q=d['Qwen'][ix]
   prior=q.copy()
   for g in np.unique(groups):
    j=np.where(groups==g)[0]
    if 2<=len(j)<=18:
     p=softmax(q[j],axis=1)
     for _ in range(3):
      p/=np.maximum(p.sum(0),1)**.6
      p/=p.sum(1,keepdims=True)
     prior[j]=np.log(p.clip(1e-15))
   for g in np.unique(groups):
    j=np.where(groups==g)[0]
    if 2<=len(j)<=5:prior[j]=np.log(post(q[j]*.65).clip(1e-15))
   for kind,z in [('strong',.8*prior+.2*np.load('qa/extra%d.npz'%seed)['new_emb_soft'][ix])]:

    old=z.argmax(1)
    adj,fix=review(z,groups,names,old,post)
    out=[old]
    for score in [z,adj]:
     r,t=pairs(score,fix,names)
     vals=np.take_along_axis(ll[ix[r]],t[r],axis=1)
     if score is adj:out.append(np.where(fix,old,score.argmax(1)))
     out.append(choose(score,old,fix,r,t,vals,params))
     assert np.all(out[-1][fix]==old[fix])
    pred.setdefault((kind,rate),[]).append(np.stack([ix,y[ix],*out]))
 for (kind,rate),ls in pred.items():
  ix,truth,base,atlas,dp,both=np.hstack(ls)
  np.savez_compressed('fusion/%s_%s_%s.npz'%(seed,kind,rate),idx=ix,truth=truth,base=base,atlas=atlas,dp=dp,both=both)
  boot=np.random.default_rng(99)
  g,gr=np.unique(G[ix],return_inverse=True)
  gain=((both==truth).astype(float)-(base==truth))/np.bincount(truth)[truth]/18
  diff=np.bincount(gr,weights=gain)
  ci=np.quantile(boot.choice(diff,(3000,len(g))).sum(1),[.025,.975])
  summary.append([seed,kind,rate,len(ix),*[ba(truth,v) for v in [base,atlas,dp,both]],*ci,sum((base!=truth)&(both==truth)),sum((base==truth)&(both!=truth))])
pd.DataFrame(summary,columns='seed proxy retention n base atlas exact both low high gained lost'.split()).to_csv('fusion/strong_check.csv',index=False,float_format='%.5f')
