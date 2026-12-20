import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import re
def style73(X,tr,b,y):
 def strip(s):
  return re.sub(r"[A-Za-z]+",lambda m:m[0].lower() if m[0].lower() in 'the a an to of for if it and as that on at in by or is was you i they we he she with but'.split() else ('A' if m[0][0].isupper() else 'x')+str(min(10,len(m[0]))),s)
 v=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=4,sublinear_tf=True,lowercase=False)
 f=v.fit_transform([strip(X[i]) for i in tr])
 m=LinearSVC(C=2,dual=True,random_state=73).fit(f,y[tr])
 return m.decision_function(v.transform([strip(X[i]) for i in b]))
def alternatives(B,strong,T,g,style,configs):
 from scipy.sparse import csr_matrix
 W=csr_matrix(T)
 out=[B,strong]
 cache={}
 for kind,a,b in configs:
  if kind=='style':
   update=style-np.mean(style,1,keepdims=True)
   update=update*(1-softmax(strong,1).max(1,keepdims=True))**a
  elif kind=='cap':
   if a not in cache:
    _,j=np.unique(g,return_inverse=True)
    p=softmax(B/a,1)
    for _ in range(8):
     sums=np.zeros((max(j)+1,18))
     np.add.at(sums,j,p)
     p/=np.maximum(sums[j],1.)
     p/=p.sum(1,keepdims=True)
    cache[a]=a*np.log(p.clip(1e-30))-B
   update=cache[a]
  else:
   if a not in cache:
    p=softmax(B/.9,1)
    for _ in range(3):
     cost=W@np.log1p(-p.clip(0,.9999))
     p=.5*p+.5*softmax((B+a*np.maximum(cost,-5))/.9,1)
    cache[a]=a*np.maximum(cost,-5)-(strong-B)
   update=cache[a]
  out.append(strong+b*update)
 return out
