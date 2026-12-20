from kernels import *
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
d=Path('fusion/local26');e=pd.read_csv(d/'large.csv',keep_default_na=False)
yt=enc.transform(e.model)
out={};scores={}
for kind,rg in [('word',(1,2)),('shape',(2,4)),('char',(2,4))]:
 def transform(T):
  text=T if kind!='shape' else T.map(lambda x:re.sub('[a-zA-Z]+',lambda m:m[0].lower() if m[0].lower() in ENGLISH_STOP_WORDS else ('U' if m[0][0].isupper() else 'x')+str(min(len(m[0]),9)),x))
  M=HashingVectorizer(analyzer='word' if kind!='char' else 'char',ngram_range=rg,lowercase=False,n_features=2**17,alternate_sign=False,token_pattern=r'\w+|[^\w\s]',dtype=np.float32).transform(text)
  M.data=np.log1p(M.data);return normalize(M)
 clf=SGDClassifier(loss='modified_huber',alpha=.00008,random_state=26,n_jobs=4)
 test=transform(tr.text)
 for i in range(0,len(e),4096):
  M=transform(e.text.iloc[i:i+4096]);y0=yt[i:i+4096]
  for _ in range(3):clf.partial_fit(M,y0,classes=np.arange(18),sample_weight=(len(e)/18/np.bincount(yt)[y0]).astype('f'))
  if i%32768==0:print(kind,i,ba(y,clf.predict(test)))
 out[kind+'W']=clf.coef_;out[kind+'b']=clf.intercept_
 scores[kind]=clf.decision_function(test)
 print(kind,ba(y,clf.predict(test)))
 np.savez(d/'largepred.npz',**scores)
np.savez_compressed(d/'largeweights.npz',**out,labels=enc.classes_.astype('U'))
