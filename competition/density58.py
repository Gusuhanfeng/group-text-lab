import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd
from pathlib import Path
root=Path('fusion/local58')
out=Path('fusion/local58')
out.mkdir(exist_ok=True)
data=np.stack([sum(np.load(root/f'{s}_{k}.npz')['mc57'] for k in range(5)) for s in (18031,18079)])
assert data.shape==(2,12,4,150,18)
assert (data[:,:,1:]<=data[:,:,:1]).all()
g=pd.read_csv(root/'global.csv')
hold=np.random.default_rng(35123).permutation(150)[:50]
records=[]
for sample,ids in [('review',hold),('dev',np.setdiff1d(np.arange(150),hold))]:
 bs=np.random.default_rng(58).multinomial(len(ids),np.ones(len(ids))/len(ids),10000).astype(float)
 def boot(z):
  return np.stack([bs@w for w in z])
 for j,label in enumerate(g.source.unique()):
  sub=data[:,j][:,:,ids,:]; base=data[:,j-j%3][:,:,ids,:]
  assert np.array_equal(sub[:,:3],base[:,:3])
  den=boot(sub[:,0])
  assert den.min()>0
  for ref,baseval in [('V4',sub[:,1]),('LP22',sub[:,2]),('foldV6',base[:,3])]:
   d=sub[:,3]-baseval
   avg=(d.sum(1)/sub[:,0].sum(1)).mean(1)
   row=g[(g.subset==sample)&(g.source==label)&(g.ref==ref)].iloc[0]
   assert np.allclose(avg,[row.seed1,row.seed2])
   vals=(boot(d)/den).mean((0,2))
   ci=np.quantile(vals,[.025,.975])
   loo=((d.sum(1,keepdims=True)-d)/(sub[:,0].sum(1,keepdims=True)-sub[:,0])).mean((0,2))
   records.append([sample,label,ref,avg.mean(),*ci,avg.min(),loo.min()])
df=pd.DataFrame(records,columns=['sample','source','reference','gain','low','high','min_seed','min_leave_one'])
df.to_csv(out/'density.csv',index=False)
print(df[(df['sample']=='review')&((df.source.str.startswith('sparse'))|((df.reference=='foldV6')&df.source.str.endswith('lengthgate')))].round(6).to_string(index=False))
