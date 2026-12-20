from rapid17 import *
from scipy.special import expit,log_softmax
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.svm import SVC
from sklearn.metrics import adjusted_rand_score
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import KFold
R=Path('fusion/nested18');R.mkdir(exist_ok=True,parents=True)
seed=int(sys.argv[1])
F=R/str(seed);F.mkdir(exist_ok=True)
def gram(seq,kind,rg):
 z=HashingVectorizer(analyzer=kind,ngram_range=rg,n_features=2**19,alternate_sign=False,lowercase=False,dtype=np.float32).transform(seq)
 return (z@z.T).toarray()
def prep():
 text=X[:N]
 maskeds=[re.sub('[a-zA-Z]+',lambda m:m[0].lower() if m[0].lower() in ENGLISH_STOP_WORDS else ('C' if m[0][0].isupper() else 'x')+str(min(9,len(m[0]))),s) for s in text]
 edges=[' '.join([u[:70]+'|'+u[-70:] for u in re.split('[.!?] |\n',s) if u.strip()]) for s in text]
 punct=[re.sub(r'\w+','x',s) for s in text]
 for k,txt,rg in [('mask',maskeds,(3,5)),('edge',edges,(3,4)),('punct',punct,(2,5))]:
  np.save(R/f'{k}.npy',gram(txt,'char',rg))
  log(k)
 for k,txt,rg in [('word',text,(1,2)),('char',text,(4,4))]:
  v=HashingVectorizer(analyzer='word' if k=='word' else 'char_wb',ngram_range=rg,n_features=2**19,alternate_sign=False,stop_words='english' if k=='word' else None,binary=True,dtype=np.float32)
  z=v.transform(txt)
  np.save(R/f'{k}.npy',(z@z.T).toarray())
 np.save(R/'semantic.npy',mini@mini.T)
 log('features ready')
def splits():
 for i,(a,b) in enumerate(folds(seed)):
  yield str(i),a,b
  for k,(h,j) in enumerate(GroupKFold(3,shuffle=True,random_state=seed+301+i).split(a,groups=G[a])):
   yield f'{i}-{k}',a[h],a[j]
def init():
 global kernels,deb,robot
 kernels={k:np.load(R/f'{k}.npy',mmap_mode='r') for k in ['word','char','semantic','mask','edge','punct']}
 deb=load('qa/deberta-v3-small.features.npy')[:N]
 robot=load('qa/roberta-base.features.npy')[:N]
def sim(rows,cols):
 a,b,c=[kernels[k][rows,cols] for k in ('word','semantic','char')]
 return np.stack([a,b,c,a*b,c*b,np.minimum(a,b),np.maximum(c,a),a*a,b*b,c*c],axis=-1)
def fit18(task):
 key,a,b=task
 assert not set(G[a])&set(G[b])
 path=F/f'{key}.npz'
 if path.exists():
  with load(path) as f:
   assert np.array_equal(f['ix'],b) and np.array_equal(f['train'],a)
  return
 out=dict(ix=b,train=a)
 rng=np.random.default_rng(seed+len(a)+b[0])
 rows,cols=np.triu_indices(len(a),1)
 rows=a[rows];cols=a[cols]
 pos=G[rows]==G[cols]
 sample=pos|(rng.random(len(rows))<.034)
 lr=LogisticRegression(C=5,max_iter=300).fit(sim(rows[sample],cols[sample]),pos[sample])
 out['related']=lr.decision_function(sim(b[:,None],b[None,:]).reshape(-1,10)).reshape(len(b),len(b))
 out['atlas']=logistic(L,a,b,.1)
 def ridge(k,alpha):
  return norm(k[np.ix_(b,a)]@solve(k[np.ix_(a,a)]+np.eye(len(a))*alpha,Y[a],assume_a='pos'))
 for name,z in [('deb',deb),('rob',robot),('dist',dist['x'])]:
  h=normalize(StandardScaler().fit(z[a]).transform(z).clip(-5,5))
  out[name]=ridge(h@h.T,.5)
 for name in ['mask','edge','punct']:
  for alpha in [.08,.65]:
   out[name+str(alpha)]=ridge(kernels[name],alpha)
 et=ExtraTreesClassifier(n_estimators=180,min_samples_leaf=2,max_features=.4,n_jobs=1,random_state=seed)
 et.fit(aux[a],y[a])
 out['trees']=norm(np.log(et.predict_proba(aux[b])+.002))
 h=a[np.isin(y[a],[7,8])]
 assert len(h)==2*len(np.unique(G[h]))
 pair=np.c_[q[:,7]-q[:,8],ll[:,7]-ll[:,8],ss[:,7]-ss[:,8]]
 for name,z in [('stats',aux),('tiny',pair),('mixed',np.c_[pair,aux]),('joint',np.c_[L,S,center(q),aux]),('loss',np.c_[pair,dist['x'][:,:12]])]:
  u=StandardScaler().fit(z[h]).transform(z).clip(-6,6)
  for c in [.003,.03,.3,3.]:
   for mode in ['log','rbf']:
    model=LogisticRegression(C=c,max_iter=500) if mode=='log' else SVC(kernel='rbf',C=c)
    raw=-model.fit(u[h],y[h]).decision_function(u[b])
    out[f'g_{name}_{mode}_{c}']=raw
 for name in ['mask','edge','punct']:
  K=kernels[name]
  for c in [.02,.2,2.]:
   out[f'g_{name}_{c}']=K[np.ix_(b,h)]@solve(K[np.ix_(h,h)]+np.eye(len(h))*c,np.where(y[h]==7,1.,-1.),assume_a='pos')
 assert all(np.isfinite(v).all() for v in out.values())
 np.savez(path.with_suffix('.tmp.npz'),**out)
 path.with_suffix('.tmp.npz').replace(path)
 log(key,'cached')
if __name__=='__main__':
 if not (R/'semantic.npy').exists():prep()
 init()
 with ThreadPoolExecutor(4) as pool:list(pool.map(fit18,splits()))
