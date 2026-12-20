import numpy as np,pandas as pd,re
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler,normalize,LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.metrics import balanced_accuracy_score as ba
from sklearn.metrics.pairwise import rbf_kernel
from scipy.linalg import solve
from pathlib import Path
from threadpoolctl import threadpool_limits
threadpool_limits(4)
root=next(p for p in [Path('/kaggle/input/competitions/name-that-llm'),Path('/kaggle/input/name-that-llm'),Path('data')] if (p/'train.csv').is_file())
tr=pd.read_csv(root/'train.csv')
te=pd.read_csv(root/'test.csv')
enc=LabelEncoder()
y=enc.fit_transform(tr.model)
Y=np.eye(18)[y]
G=tr.prompt_id.to_numpy()
N=len(y)
X=pd.concat([tr.text,te.text]).fillna('').to_numpy()
def mask(s):
 return re.sub(r'[A-Za-z]+',lambda m:m[0] if m[0].lower() in ENGLISH_STOP_WORDS else ('U' if m[0][0].isupper() else 'w')+str(min(len(m[0]),12)),s)
def desc(s):
 words=re.findall(r"\b\w+\b",s.lower()) or ['']
 w=np.array(list(map(len,words)))
 n=max(len(s),1)
 parts=[len(k.split()) for k in re.split(r'[.!?]+',s) if k.strip()] or [0]
 return [n,len(w),len(set(words))/len(w),w.mean(),w.std(),len(parts),np.mean(parts),np.std(parts),sum(c.isupper() for c in s)/n,sum(c.isdigit() for c in s)/n]+[s.count(c)/n for c in ',.:;!?…—–-()[]“”’"/\n']+[(w==i).mean() for i in range(1,13)]
def norm(s):
 return (s-s.mean(1,keepdims=True))/s.std(1,keepdims=True).clip(1e-8)
def folds(seed):
 return GroupKFold(5,shuffle=True,random_state=seed).split(y,y,G) if seed else GroupKFold(5).split(y,y,G)
def predict(K,a,b,alpha=.12):
 A=K[np.ix_(a,a)].astype(float)
 B=K[np.ix_(b,a)].astype(float)
 coef=solve(A+alpha*np.eye(len(a)),Y[a]-1/18,assume_a='pos')
 return norm(B@coef)
def evaluate(K,name):
 out=[]
 for seed in [0,2026]:
  pred=np.zeros_like(Y)
  for a,b in folds(seed):
   pred[b]=predict(K,a,b)
  out.append(pred)
  print(name,seed,round(ba(y,pred.argmax(1)),5),flush=True)
 np.save('qa/'+name+'.npy',out)
def matrices():
 for name,seq,mode,span in [('word',X,'word',(1,2)),('char',X,'char',(3,5)),('masked',list(map(mask,X)),'char',(3,5)),('punct',[re.sub(r'\w+','A',s) for s in X],'char',(2,6))]:
  v=TfidfVectorizer(analyzer=mode,ngram_range=span,lowercase=False,min_df=3,max_features=150000,dtype=np.float32,sublinear_tf=True)
  V=v.fit_transform(seq)
  K=(V@V.T).toarray()
  yield name,K
 Z=StandardScaler().fit_transform(list(map(desc,X))).clip(-4,4)
 yield 'style',rbf_kernel(Z,gamma=.009)
if __name__=='__main__':
 for name,K in matrices():evaluate(K,name)
