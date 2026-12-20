import numpy as np,pandas as pd,sys
from pathlib import Path
r=Path('fusion/local'+sys.argv[1])
files=sorted(r.glob('*.npz'))
assert len(files)==10
data=[dict(np.load(f)) for f in files]
a,b=[np.stack([sum(x[key] for x in data[i:i+5]) for i in [0,5]]) for key in ('stats','den')]
assert (a<=b[:,:,None]).all() and (a>=0).all()
h=data[0]['hold']
assert all(np.array_equal(h,x['hold']) for x in data)
records=[]
for split,ids in [('dev',np.setdiff1d(np.arange(150),h)),('review',h)]:
 bs=np.random.default_rng(637).multinomial(len(ids),np.ones(len(ids))/len(ids),10000)
 for i,name in enumerate(data[0]['counts']):
  mode,config=name.split('_')
  budget,power=map(int,config.split('p'))
  ref=i-i%16
  assert np.array_equal(b[:,i],b[:,ref])
  if budget==100:assert np.array_equal(a[:,i],a[:,ref])
  den=b[:,i,ids,:].astype(float)
  bd=bs@den
  assert bd.min()>0
  def dif(idx,j):
   delta=(a[:,i,2]-a[:,idx,j])[:,ids,:].astype(float)
   means=(delta.sum(1)/den.sum(1)).mean(1)
   ci=np.quantile(((bs@delta)/bd).mean((0,2)),[.025,.975])
   return [*means,means.mean(),*ci]
  records.append([split,mode,budget,power,*dif(ref,1),*dif(i-i%4,2),*dif(ref,2)])
df=pd.DataFrame(records,columns=['split','mode','budget','power']+[p+s for p in ['lp','reorder','full'] for s in ['1','2','mean','lo','hi']])
df.to_csv(r/'token.csv',index=False)
print(df.query('split=="review"').groupby(['budget','power'])[['lpmean','reordermean','fullmean']].mean().round(5))
print(df.query('split=="review" and budget==100 and power==0')[['mode','lp1','lp2','lplo','lphi']])
