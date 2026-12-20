from pathlib import Path
import pickle,numpy as np,pandas as pd
from scipy.special import softmax
T=Path('fusion/local35')
tr=pd.read_csv('data/train.csv'); y,labels=pd.factorize(tr.model,sort=True)
skip=np.array([k.startswith(('glm-','gpt-','kimi-')) for k in labels])
for root in [T,T/'repeat']:
 count=0
 for f in root.glob('pred*.pkl'):
  with open(f,'rb') as a,open(root/f.name[4:],'rb') as b:
   preds=pickle.load(a);rows=pickle.load(b)
  assert len(preds)==len(rows)==24
  for (ix,w,p),r in zip(preds,rows):
   assert p.shape==(360,len(ix)) and np.array_equal(r['ix'],ix)
   assert np.allclose(np.bincount(y[ix],weights=w),1/18)
   B=r['base'];g=r['g'];a=B.argmax(1)
   locked=skip[a]|np.isin(r['z'].argmax(1),[9,10])
   assert (p[:168,skip[a]]==a[skip[a]]).all()
   count+=1
 print(root,count)
