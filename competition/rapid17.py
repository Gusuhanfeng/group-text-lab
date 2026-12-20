import os,time,sys,hashlib,json,itertools
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from qa_eval import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import ComplementNB
from catboost import CatBoostClassifier
from concurrent.futures import ThreadPoolExecutor
threadpool_limits(1)
folder=Path('fusion/rapid17');folder.mkdir(exist_ok=True)
start=time.perf_counter()
def log(*msg):print(round(time.perf_counter()-start,2),*msg,flush=True)
def load(f):return np.load(f,allow_pickle=False)
names=enc.classes_
d=load('qa/oof__q38r4__oof.npz')
q=pd.DataFrame(d['lp'],index=d['ids'],columns=d['labels']).loc[tr.id,names].values.astype(float)
t=pd.read_parquet('qa/oof_all.parquet').set_index('id').loc[tr.id]
assert (np.array([k[3:] for k in t if k.startswith('LL_')])[t.y]==tr.model).all()
dist=load('fusion/distil15.npz')
assert (dist['ids']==tr.id).all()
ll=t[['LL_'+s for s in names]].values.astype(float)
ss=t[['S_'+s for s in names]].values.astype(float)
def center(z):return z-z.mean(1,keepdims=True)
L=center(ll);S=center(ss)
mini=normalize(load('qa/all-MiniLM-L6-v2.features.npy')[:N,:384])
style=np.array(list(map(desc,X[:N])))
aux=np.c_[style,dist['x'][:,:12]]
feat=np.c_[center(q),L,S,aux]
pairs=[(7,8),(9,10),(0,9)]
assert names[7]=='gemini-3.7-flash' and names[9]=='glm-5.3' and names[0]=='claude-fable-5'
dev=np.flatnonzero(~np.isin(G,np.random.default_rng(217531).permutation(np.unique(G))[:45]))
hold=np.setdiff1d(np.arange(N),dev)
assert not set(G[dev])&set(G[hold])
foldlist=[(dev[a],dev[b]) for a,b in GroupKFold(5,shuffle=True,random_state=2764).split(dev,groups=G[dev])]+[(dev,hold)]
def logistic(z,a,b,c):
 sc=StandardScaler().fit(z[a])
 clf=LogisticRegression(C=c,max_iter=700).fit(sc.transform(z[a]),y[a])
 if len(clf.classes_)==2:
  return np.c_[np.zeros(len(b)),clf.decision_function(sc.transform(z[b]))]
 return clf.predict_log_proba(sc.transform(z[b]))
def train(i):
 a,b=foldlist[i]
 assert not set(G[a])&set(G[b])
 out=dict(ix=b,q=q[b])
 for c in [.025,.1,.4]:
  out['ll'+str(c)]=logistic(L,a,b,c)
  out['stack'+str(c)]=logistic(feat,a,b,c)
 out['multi']=logistic(np.c_[L,S],a,b,.1)
 for depth in [4,6]:
  tree=CatBoostClassifier(iterations=95,depth=depth,learning_rate=.095,l2_leaf_reg=4,random_seed=75,thread_count=2,allow_writing_files=False,verbose=False)
  tree.fit(feat[a],y[a])
  out['cat'+str(depth)]=tree.predict(feat[b],prediction_type='RawFormulaVal',thread_count=1)
 for name,z in [('deb',load('qa/deberta-v3-small.features.npy')[:N]),('rob',load('qa/roberta-base.features.npy')[:N]),('lm',dist['x'])]:
  sc=StandardScaler().fit(z[a])
  A=normalize(sc.transform(z[a]).clip(-5,5));B=normalize(sc.transform(z[b]).clip(-5,5))
  out[name]=norm((B@A.T)@solve(A@A.T+np.eye(len(a))*.5,Y[a],assume_a='pos'))
 # Topic-reduced character patterns learned only from training prompts
 masked=np.array([re.sub(r'[A-Za-z]+',lambda m:m[0].lower() if m[0].lower() in ENGLISH_STOP_WORDS else 'W',s) for s in X[:N]])
 v=CountVectorizer(analyzer='char',ngram_range=(2,5),min_df=3,lowercase=False,max_features=50000)
 A=v.fit_transform(masked[a]);B=v.transform(masked[b])
 out['nb']=norm(ComplementNB(alpha=.4).fit(A,y[a]).predict_log_proba(B))
 for j,(u,v) in enumerate(pairs):
  h=a[np.isin(y[a],[u,v])]
  for c in [.01,.1,1.]:
   z=np.c_[q[:,u]-q[:,v],ll[:,u]-ll[:,v],ss[:,u]-ss[:,v],aux]
   x=logistic(z,h,b,c)
   out['p%d_%s'%(j,c)]=(x[:,0]-x[:,1]).clip(-5,5)
 assert all(np.isfinite(z).all() for z in out.values())
 np.savez(folder/f'fold{i}.npz',**out)
 log('fit',i)
if __name__=='__main__' and sys.argv[1]=='fit':
 with ThreadPoolExecutor(3) as pool:list(pool.map(train,range(5)))
