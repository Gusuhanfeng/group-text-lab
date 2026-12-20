import numpy as np,pandas as pd
from pathlib import Path
T=Path('fusion/local33')
k='10100_0.44_0.35_0'
bs=np.random.default_rng(633).multinomial(150,np.ones(150)/150,10000)
rows=[]
for mode in ['qwen','weak','late']:
 a,b=[T/(mode+x) for x in ['matched','gate']]
 def vals(folder):
  return np.mean([np.load(folder/f'parts{s}.npz')[k] for s in [18031,18079]],0)
 for seed in [18031,18079]:
  for i in range(5):
   def read(p):
    x=np.load(p/f'rows{seed}_{i}.npy');return x[x[:,8]==0]
   assert np.array_equal(read(a),read(b))
 x,y=vals(a),vals(b)
 rows.append([mode,x.sum(),y.sum(),(y-x).sum(),*np.quantile(bs@(y-x),[.025,.975])])
df=pd.DataFrame(rows,columns=['mode','joint','gate','diff','low','high'])
print(df.round(6).to_string());df.to_csv(T/'paired.csv',index=False)
