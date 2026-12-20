import numpy as np,pandas as pd
from pathlib import Path
r=Path('fusion/local60')
files=sorted(r.glob('*.npz'));assert len(files)==10
d=[dict(np.load(f)) for f in files];grid=d[0]['grid'];hold=d[0]['hold']
a,b=[np.stack([sum(x[key] for x in d[i:i+5]) for i in [0,5]]) for key in ('stats','den')]
assert (a<=b[:,:,None]).all() and (a>=0).all()
for i in range(20):assert np.array_equal(b[:,i],b[:,i-i%4])
assert np.array_equal(a[:,:,1],a[:,:,7])
rows=[]
for subset,ids in [('dev',np.setdiff1d(np.arange(150),hold)),('review',hold)]:
 for i,c in enumerate(d[0]['counts']):
  mode,opt=c.split('_')
  denom=b[:,i][:,ids].sum(1)
  assert denom.min()>0
  diff=a[:,i]-a[:,i-i%4,1:2]
  delta=(diff[:,:,ids].sum(2)/denom[:,None]).mean(2)
  for j,g in enumerate(grid):rows.append([subset,mode,opt,*g,*delta[:,j],delta[:,j].mean()])
df=pd.DataFrame(rows,columns='subset mode opt force smooth atlas seed1 seed2 delta'.split())
df.to_csv(r/'grid.csv',index=False)
z=df.query('subset=="review"')
print(z.query('mode=="random" and ((opt=="full" and smooth==0 and force in [0,1]) or (opt=="fallback" and force==0 and smooth==0) or (opt=="lengthgate" and force==1 and smooth==0.65 and atlas>0))').to_string(index=False))
v=df.query('atlas>0').groupby(['subset','opt','force','smooth']).delta.agg(['mean','min']).unstack(0)
print(v.sort_values(('min','dev')).tail(4))
print(z.query('opt=="full" and force==1 and smooth==0 and atlas>0').to_string(index=False))
