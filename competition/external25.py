import numpy as np,re
from sklearn.feature_extraction.text import HashingVectorizer,ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
def external25(texts,labels,path):
 with np.load(path,allow_pickle=False) as z:
  order=z['labels'].tolist()
  if len(set(labels))!=18 or sorted(order)!=sorted(labels):raise ValueError('labels')
  if not len(texts) or not all(isinstance(x,str) and x.strip() for x in texts):raise ValueError('texts')
  out=[]
  for kind,rg in [('word',(1,2)),('char',(2,4)),('shape',(2,4))]:
   text=texts if kind!='shape' else [re.sub('[a-zA-Z]+',lambda m:m[0].lower() if m[0].lower() in ENGLISH_STOP_WORDS else ('U' if m[0][0].isupper() else 'x')+str(min(len(m[0]),9)),x) for x in texts]
   M=HashingVectorizer(analyzer='word' if kind!='char' else 'char',ngram_range=rg,lowercase=False,n_features=2**17,alternate_sign=False,token_pattern=r'\w+|[^\w\s]',dtype=np.float32).transform(text)
   M.data=np.log1p(M.data)
   h=normalize(M)@z[kind+'W'].T+z[kind+'b']
   out.append((h-h.mean(1,keepdims=True))/h.std(1,keepdims=True).clip(1e-8))
  ans=np.mean(out,0)[:,[order.index(k) for k in labels]]
  if not np.isfinite(ans).all():raise ValueError('nonfinite')
  return ans
if __name__=='__main__':
 from kernels import *
 d=Path('fusion/local25');path=d/'weights25.npz'
 old=np.load(d/'ext.npz')
 target=np.mean([norm(old[k+'all']) for k in ['word','char','shape']],0)
 new=external25(tr.text.tolist(),enc.classes_,path)
 print('max difference',np.max(abs(new-target)))
 assert np.allclose(new,target,atol=1e-5)
 assert np.allclose(external25(tr.text.tolist()[:1],enc.classes_[::-1],path),target[:1,::-1],atol=1e-5)
 for t,c in [([],enc.classes_),([''],enc.classes_),(['abc'],enc.classes_[:-1])]:
  try:external25(t,c,path)
  except ValueError:continue
  raise AssertionError
 print('passed')
