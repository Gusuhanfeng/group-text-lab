from strict import *
from scipy.optimize import linear_sum_assignment
import ctypes,itertools
dll=ctypes.CDLL(str(Path('qa/distinct.dll').resolve()))
ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
dll.post.argtypes=[ctypes.c_int,ctypes.c_int,ptr,ptr]
dll.post.restype=None
def post(s):
 s=np.ascontiguousarray(s,dtype=np.float64)
 n,k=s.shape
 if not 0<n<=k<=18 or not np.isfinite(s).all():raise ValueError()
 p=np.zeros_like(s)
 dll.post(n,k,s,p)
 assert np.allclose(p.sum(1),1) and p.sum(0).max()<1.00001
 return p
if __name__=='__main__':
 for n,k in [(1,4),(3,4),(5,5),(4,7)]:
  z=np.random.default_rng(42).normal(size=(n,k))
  q=np.zeros_like(z)
  for labels in itertools.permutations(range(k),n):
   idx=np.arange(n),labels
   q[idx]+=np.exp(z[idx].sum())
  assert np.allclose(post(z),q/q.sum(1,keepdims=True))
 print('enumeration tests passed',flush=True)
 mini=np.load('qa/all-MiniLM-L6-v2.features.npy')
 for seed in [0,2026]:
  d=np.load('qa/extra%d.npz'%seed)
  raw=norm(d['new_emb']);old=d['new_emb_soft']
  tests={name:old.copy() for name in ['hard','marginal1.7','marginal2.3','marginal3','mix']}
  for a,b in folds(seed):
   T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[b])
   E=normalize(mini[b,:384])
   D=np.clip(1-.55*(T@T.T).toarray()-.45*(E@E.T),0,2)
   labels=fcluster(linkage(squareform(D,checks=False),method='average'),.72,criterion='distance')
   for g in np.unique(labels):
    idx=b[labels==g]
    if not 2<=len(idx)<=18:continue
    z=raw[idx]
    tests['hard'][idx]=np.eye(18)[linear_sum_assignment(-z)[1]]
    for t in [1.7,2.3,3]:tests['marginal'+str(t)][idx]=post(z*t)
    tests['mix'][idx]=.7*tests['marginal2.3'][idx]+.3*softmax(old[idx],axis=1)
  print(seed,'old',score(old),{k:score(v) for k,v in tests.items()},flush=True)
  np.savez_compressed('qa/dp%d.npz'%seed,**tests)
