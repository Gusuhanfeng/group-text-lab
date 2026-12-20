from fit28 import *
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from tokenizers import Tokenizer
T=Path('fusion/local34/strict')
n=np.array([min(len(r.ids)+1,384) for r in Tokenizer.from_file('qa/qwen3token.json').encode_batch(X[:N].tolist(),add_special_tokens=False)])
group=pd.factorize(G)[0]
T.mkdir(exist_ok=True); hold=np.random.default_rng(34112).permutation(150)[:50]
def train34(job):
 seed,k=job
 with load(f'fusion/nested18/{seed}/{k}.npz') as z:train,b=z['train'],z['ix']
 train=train[~np.isin(group[train],hold)]
 assert not set(G[train])&set(G[b])
 frames=[]
 for mode in ['qwenmatched','weakmatched','latematched']:
  r=load(f'fusion/local33/{mode}/rows{seed}_{k}.npy')
  frames.append(r[r[:,8]==10100])
 r=np.concatenate(frames)
 ix,a,c=r[:,[0,2,3]].astype(int).T
 assert np.isin(ix,b).all()
 valid=r[:,6]>0
 same=(fam[a]==fam[c])&np.isin(fam[a],['gemini','claude'])&valid
 H=np.zeros((len(ix),16))
 for i,j in itertools.combinations(range(18),2):
  sel=valid&(np.minimum(a,c)==i)&(np.maximum(a,c)==j)
  if not sel.any():continue
  l,h=[train[y[train]==u] for u in [i,j]]
  _,li,hi=np.intersect1d(G[l],G[h],return_indices=True)
  l,h=l[li],h[hi]
  x=np.c_[(ll[:,j]-ll[:,i])*np.sqrt(n),ll[:,[i,j]].mean(1),np.log(n)]
  u,v=x[l],x[h]
  cov=.25*(np.cov(u.T)+np.cov(v.T)+np.cov((u-v).T))
  coef=np.linalg.solve(.55*cov+.45*np.diag(cov.diagonal())+np.eye(3)*1e-10,(v-u).mean(0))
  ids,inv=np.unique(ix[sel],return_inverse=True)
  direction=np.sign(c[sel]-a[sel])
  with load(f"fusion/nested18/{seed}/{k}.npz") as z: orig=z["train"]
  l0,h0=[orig[y[orig]==u0] for u0 in [i,j]]
  _,li0,hi0=np.intersect1d(G[l0],G[h0],return_indices=True)
  u,v=x[l0[li0]],x[h0[hi0]]
  cov=.25*(np.cov(u.T)+np.cov(v.T)+np.cov((u-v).T))
  coef=np.linalg.solve(.55*cov+.45*np.diag(cov.diagonal())+np.eye(3)*1e-10,(v-u).mean(0))
  H[sel,0]=np.clip((x[ids]-(v+u).mean(0)/2)@coef,-8,8)[inv]*direction
  trn=np.r_[l,h];t=(y[trn]==j).astype(int)
  mid=np.c_[x,(ss[:,j]-ss[:,i])*np.sqrt(n),L[:,[i,j]],S[:,[i,j]]]
  for d,X0 in enumerate([mid,np.c_[mid,L,S],np.c_[mid,L,S,aux]]):
   X1=StandardScaler().fit(X0[trn]).transform(X0).clip(-5,5)
   for m,clf in enumerate([LogisticRegression(C=.03),LogisticRegression(C=.3),LinearDiscriminantAnalysis(solver='lsqr',shrinkage=.65),SVC(C=2),ExtraTreesClassifier(n_estimators=48,min_samples_leaf=4,random_state=34,n_jobs=1)]):
    clf.fit(X1[trn],t)
    if m==4:
     p=clf.predict_proba(X1[ids])[:,1].clip(.001,.999);val=np.log(p/(1-p))
    else:val=clf.decision_function(X1[ids])*(2 if m==3 else 1)
    H[sel,1+5*d+m]=np.clip(val,-8,8)[inv]*direction
 np.savez(T/f'fold{seed}_{k}',r=r,H=H,same=same,mode=np.repeat(range(3),list(map(len,frames))))
 log(seed,k,len(r))
if __name__=='__main__':
 with ThreadPoolExecutor(6) as pool:list(pool.map(train34,jobs))
