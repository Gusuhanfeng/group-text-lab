from rapid17 import *
from tokenizers import Tokenizer
from scipy.special import log_softmax
from sklearn.svm import LinearSVC
out=Path("fusion/local27")
tok=Tokenizer.from_file('qa/qwen3token.json')
lenx=np.array([min(len(x.ids)+1,384) for x in tok.encode_batch(X[:N].tolist(),add_special_tokens=False)])
old=load('fusion/local25/ext.npz')
ext=np.mean([norm(old[k+'all']) for k in ['word','char','shape']],0)
Z=TfidfVectorizer(analyzer='char',ngram_range=(3,5),lowercase=False,min_df=4,sublinear_tf=True,dtype=np.float32).fit_transform(X[:N])
K=(Z@Z.T).toarray().astype(float)
np.save(out/'styleK.npy',K)
def prepare(pair):
 seed,k=pair
 with load(f'fusion/nested18/{seed}/{k}.npz') as z:a,b=z['train'],z['ix']
 assert not set(G[a])&set(G[b])
 from sklearn.svm import SVC
 svc=SVC(C=4,kernel='precomputed',decision_function_shape='ovo').fit(K[np.ix_(a,a)],y[a])
 m=svc.decision_function(K[np.ix_(b,a)])
 i,j=np.triu_indices(18,1);v=np.zeros((len(b),18,18));v[:,i,j]=m;v[:,j,i]=-m
 scores=norm(v.sum(2))
 votes=np.zeros((len(b),18,18))
 for i,j in zip(i,j):
  f=(ll[:,j]-ll[:,i])*np.sqrt(lenx)
  l,r=f[a[y[a]==i]],f[a[y[a]==j]]
  votes[:,i,j]=np.clip((f[b]-(l.mean()+r.mean())/2)*(r.mean()-l.mean())/((l.var()+r.var())/2+1e-8),-8,8)
  votes[:,j,i]=-votes[:,i,j]
 np.savez(out/f'fold{seed}_{k}',b=b,votes=votes,svc=scores)
 def group(p,g):
  h=log_softmax(p,axis=1)
  for t in np.unique(g):
   ix=np.flatnonzero(g==t)
   if 2<=len(ix)<=18:h[ix]=np.log(post(p[ix]).clip(1e-20))
  return h
 for f in sorted(Path('fusion/local25').glob(f'stress{seed}_{k}_*.npz')):
  with load(f) as z:p,g,ix=z['p'],z['g'],z['ix']
  delta=group(p+.35*ext[ix],g)-group(p,g)
  np.save(out/(f.stem+'.npy'),delta)
 log(seed,k)
with ThreadPoolExecutor(5) as pool:list(pool.map(prepare,itertools.product([18031,18079],range(5))))
