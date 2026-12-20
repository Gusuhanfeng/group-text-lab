from kernels import *
from sklearn.svm import LinearSVC
from sklearn.metrics import adjusted_rand_score
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import squareform
from scipy.special import softmax
from sklearn.linear_model import RidgeClassifier
def center(Z,groups):
 _,j=np.unique(groups,return_inverse=True)
 avg=np.zeros((j.max()+1,Z.shape[1]),dtype=Z.dtype)
 np.add.at(avg,j,Z)
 return Z-avg[j]/np.bincount(j)[j,None]
def topics(text):
 T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(text)
 D=(1-(T@T.T).toarray()).clip(0)
 np.fill_diagonal(D,0)
 return fcluster(linkage(squareform(D,checks=False),method='average'),.85,criterion='distance')
def fit(Z,a,b,ids):
 S=StandardScaler().fit(Z[a])
 A,B=S.transform(Z[a]).clip(-6,6),S.transform(Z[b]).clip(-6,6)
 def pred(u,v):
  return norm(RidgeClassifier(alpha=.25).fit(normalize(u),y[a]).decision_function(normalize(v)))
 vanilla=pred(A,B)
 delta=pred(center(A,G[a]),center(B,ids))
 valid=np.bincount(ids)[ids]
 return vanilla,np.where(((valid>=2)&(valid<=18))[:,None],delta,vanilla)
def calibrate(L):
 P=softmax(L,axis=1)
 for _ in range(35):
  P/=P.sum(0)
  P/=P.sum(1,keepdims=True)
 return P
def score(s):return round(ba(y,s.argmax(1)),6)
def cv(names):
 results=[]
 for seed in [0,2026]:
  scores={k:np.zeros_like(Y) for k in names+['text','blend','adjust','base','centered','uncentered','raw','no_mini','no_roberta','no_deberta']}
  for a,b in folds(seed):
   ids=topics(X[b])
   print(seed,'topic ARI',round(adjusted_rand_score(G[b],ids),3),flush=True)
   views=[]
   for name in names:
    Z=np.load('qa/'+name+'.features.npy')[:N]
    u,v=fit(Z,a,b,ids)
    scores[name][b]=u
    views.append((u,v))
   tf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),lowercase=False,min_df=2,max_features=250000,sublinear_tf=True,dtype=np.float32)
   A=tf.fit_transform(X[a]);B=tf.transform(X[b])
   c=norm(LinearSVC(C=3.,dual=True,random_state=42,max_iter=5000,class_weight='balanced').fit(A,y[a]).decision_function(B))
   Z=np.array(list(map(desc,X)))
   st=StandardScaler().fit(Z[a])
   h=norm(LinearSVC(C=.05,dual=True,random_state=42,max_iter=5000,class_weight='balanced').fit(st.transform(Z[a]),y[a]).decision_function(st.transform(Z[b])))
   tf=TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=2,max_features=150000,sublinear_tf=True,dtype=np.float32)
   A=tf.fit_transform(X[a]);B=tf.transform(X[b])
   w=norm(LinearSVC(C=3.,dual=True,random_state=42,max_iter=5000,class_weight='balanced').fit(A,y[a]).decision_function(B))
   base= .55*c+.25*w+.20*h
   scores['base'][b]=base
   scores['text'][b]=c
   U,V=np.array(views).transpose(1,0,2,3)
   ww=np.array([.12,.48,.40])
   plain=np.average(U,axis=0,weights=ww)
   twin=np.average(V,axis=0,weights=ww)
   scores['uncentered'][b]=plain
   scores['centered'][b]=twin
   blend=.50*base+.30*plain+.20*twin
   scores['raw'][b]=.50*base+.5*plain
   scores['blend'][b]=blend
   scores['adjust'][b]=calibrate(norm(blend)*1.8)
   for i,n in enumerate(['no_mini','no_deberta','no_roberta']):
    ab=ww.copy();ab[i]=0
    scores[n][b]=.5*base+.5*np.average(.6*U+.4*V,axis=0,weights=ab)
  np.savez_compressed('qa/strict%d.npz'%seed,**scores)
  for k,s in scores.items():results.append((seed,k,score(s)));print(seed,k,score(s),flush=True)
  pd.DataFrame(results,columns=['split','classifier','balanced_accuracy']).to_csv('comparison.csv',index=False)
if __name__=='__main__':cv(['all-MiniLM-L6-v2','deberta-v3-small','roberta-base'])
