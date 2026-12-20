import numpy as np,pandas as pd
from pathlib import Path
tr=pd.read_csv('data/train.csv')
y=pd.Categorical(tr.model).codes
tasks=[(7,8),(9,10),(0,9),(0,10)]
def candidates(ix,g,p):
 u,v=np.argsort(-p,axis=1)[:,:2].T
 for j,(c,d) in enumerate(tasks):
  for a in np.flatnonzero((u==c)&(v==d)):
   for b in np.flatnonzero((g==g[a])&(u==d)&(v==c)):
    yield j,a,b
if __name__=='__main__':
 pairs=set()
 for f in Path('fusion/mix21').glob('18???/[0-4]*_*.npz'):
  with np.load(f) as r:
   ix=r['ix']
   for j,a,b in candidates(ix,r['g'],r['p']):pairs.add(tuple(sorted((ix[a],ix[b]))))
 print('candidates',len(pairs))
 train=[]
 for _,ix in tr.groupby('prompt_id').indices.items():
  m=dict(zip(y[ix],ix))
  for j,(c,d) in enumerate(tasks):
   if c in m and d in m:
    pairs.add(tuple(sorted((m[c],m[d]))));train.append((j,m[c],m[d]))
 ab=np.array(sorted(pairs))
 print(len(ab))
 np.savez('fusion/local24/pairs.npz',ab=ab,train=train)
