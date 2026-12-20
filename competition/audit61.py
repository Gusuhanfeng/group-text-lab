import numpy as np,pandas as pd
from pathlib import Path
from policy60 import plan60,require60
for t,token in [(0,184000),(21400,184000),(21401,147200),(22600,147200),(22601,110400),(23800,110400),(23801,73600)]:
 p=plan60(t);assert p[0]==token and list(p[1:])==sorted(p[1:]) and p[-1]<=31200
for status in ['skipped','fallback_s10','error_sanity',None]:
 try:require60(dict(status=status))
 except RuntimeError:pass
 else:raise AssertionError(status)
require60({'status':'applied'})
print('12 checks passed')
for num,n,idx in [(60,4,45),(61,9,2)]:
 r=Path('fusion/local'+str(num))
 data=[dict(np.load(f)) for f in sorted(r.glob('*.npz'))]
 if len(data)!=10: print('pending',num,len(data));continue
 a,b=[np.stack([sum(x[key] for x in data[i:i+5]) for i in [0,5]]) for key in ('stats','den')]
 assert (a<=b[:,:,None]).all() and (a>=0).all()
 ids=data[0]['hold']
 bs=np.random.default_rng(610).multinomial(50,np.ones(50)/50,10000)
 records=[]
 for i,name in enumerate(data[0]['counts']):
  ref=i-i%n
  assert np.array_equal(b[:,i],b[:,ref])
  if num==60 and i%n:continue
  den=b[:,i,ids,:].astype(float)
  assert den.shape==(2,50,18)
  bd=bs@den
  assert bd.min()>0
  for j in ([idx] if num==60 else [0,1,2,3]):
   delta=(a[:,i,j]-a[:,ref,1])[:,ids,:].astype(float)
   means=(delta.sum(1)/den.sum(1)).mean(1)
   ci=np.quantile(((bs@delta)/bd).mean((0,2)),[.025,.975])
   records.append([name,j,*means,means.mean(),*ci])
 df=pd.DataFrame(records,columns='mode index s1 s2 delta lo hi'.split())
 df.to_csv(r/'intervals.csv',index=False)
 if num==60:print(df)
 else:
  print(df[df['mode'].str.startswith('random') & (df['index']==2)])
  print(df[df['index']==2].groupby(df['mode'].str[-2:]).delta.agg(['min','mean']))
