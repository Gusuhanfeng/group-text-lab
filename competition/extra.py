from strict import *
from scipy.special import softmax
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold
def trials():
 names=['all-MiniLM-L6-v2','deberta-v3-small','roberta-base']
 encs=[np.load('qa/'+q+'.features.npy')[:N] for q in names]
 for seed in [0,2026]:
  d=np.load('qa/strict%d.npz'%seed)
  vals={k:np.zeros_like(Y) for k in ['new','new_emb','new_emb_soft','two_head','old_soft','no_subject','plain']}
  for a,b in folds(seed):
   T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[b])
   E=normalize(encs[0][b,:384])
   D=np.clip(1-.55*(T@T.T).toarray()-.45*(E@E.T),0,2)
   labels=fcluster(linkage(squareform(D,checks=False),method='average'),.72,criterion='distance')
   U,V=np.array([fit(z,a,b,labels) for z in encs]).transpose(1,0,2,3)
   def avg(Z):return np.average(Z,axis=0,weights=[.12,.48,.40])
   plain=avg(U)
   tw=avg(V)
   base=d['base'][b]
   vals['plain'][b]=base
   vals['new'][b]=.45*base+.25*plain+.3*tw
   vals['new_emb'][b]=.35*base+.20*plain+.45*tw
   vals['two_head'][b]=.4*base+.2*plain+.2*tw+.2*d['centered'][b]
   vals['no_subject'][b]=.45*base+.25*plain+.30*d['centered'][b]
   for start,end in [('new_emb','new_emb_soft'),('plain','old_soft')]:
    S=norm(vals[start][b] if start!='plain' else d['blend'][b])
    for g in np.unique(labels):
     j=np.where(labels==g)[0]
     if 3<=len(j)<=18:
      P=softmax(S[j]*1.7,axis=1)
      for _ in range(3):
       P=P/np.maximum(P.sum(0),1)**.6
       P=P/P.sum(1,keepdims=True)
      S[j]=np.log(P.clip(1e-8))
    vals[end][b]=S
   print(seed,'mixed clustering ARI',round(adjusted_rand_score(G[b],labels),4),flush=True)
  print(seed,{k:score(v) for k,v in vals.items()},flush=True)
  np.savez_compressed('qa/extra%d.npz'%seed,**vals)
trials()
