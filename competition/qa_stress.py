from qa_eval import *
from scipy.special import softmax
from sklearn.metrics import adjusted_rand_score
def cluster(ids):
 T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ids])
 E=normalize(mini[ids,:384])
 D=np.clip(1-.55*(T@T.T).toarray()-.45*(E@E.T),0,2)
 return fcluster(linkage(squareform(D,checks=False),method='average'),.72,criterion='distance')
mini=np.load('qa/all-MiniLM-L6-v2.features.npy')
def test(seed):
 d=np.load('qa/extra%d.npz'%seed)
 rng=np.random.default_rng(420)
 for rate in [1,.7,.4]:
  for k in range(2):
   ids=np.where(rng.random(N)<np.where(np.isin(y,rng.choice(18,9,replace=False)),rate,1.))[0]
   if rate==1 and k:continue
   scores=[]
   for a,b in folds(seed):
    bi=np.intersect1d(b,ids);gi=cluster(bi)
    views=[]
    for name in ['all-MiniLM-L6-v2','deberta-v3-small','roberta-base']:
     z=np.load('qa/'+name+'.features.npy')[:N]
     views.append(fit(z,a,bi,gi))
    u,v=np.array(views).transpose(1,0,2,3)
    S=norm(.35*d['plain'][bi]+np.average(.2*u+.45*v,axis=0,weights=[.12,.48,.4]))
    orig=S.copy(); dp=S.copy()
    for g in np.unique(gi):
     j=np.where(gi==g)[0]
     if 2<=len(j)<=18:dp[j]=post(orig[j]*1.7)
     if 3<=len(j)<=18:
      P=softmax(S[j]*1.7,axis=1)
      for _ in range(3):
       P=P/np.maximum(P.sum(0),1)**.6
       P=P/P.sum(1,keepdims=True)
      S[j]=np.log(P.clip(1e-8))
    scores.append(np.stack([y[bi],orig.argmax(1),S.argmax(1),dp.argmax(1)]))
   ref,p,q,r=np.hstack(scores)
   print(seed,rate,k,round(ba(ref,p),5),round(ba(ref,q),5),round(ba(ref,r),5),len(ref),flush=True)
for s in [0,2026]:test(s)
