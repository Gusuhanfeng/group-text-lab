import numpy as np,pandas as pd
from pathlib import Path
r=Path('fusion/local70')
h=np.load(r/'hold.npy')
z=np.stack([sum(np.load(r/f'{s}_{k}.npz')['mc'] for k in range(5)) for s in [18031,18079]])
z=z[:,:,:,h].sum(3).reshape(2,4,5,6,18)
assert (z[:,:,:,0]>0).all()
acc=(z[:,:,:,1:]/z[:,:,:,:1]).mean(-1)
records=[]
for j,size in enumerate([1,2,10,14]):
 for k,name in enumerate(['V8','V9','V10','V11'],1):
  d=acc[:,j,:,k]-acc[:,j,:,0]
  u=acc[:,j,:,k]-acc[:,j,:,1]
  records.append([size,name,d.mean(),u.mean(),*u.mean(1)])
df=pd.DataFrame(records,columns=['n','model','vsLP22','vsV8','vsV8seed1','vsV8seed2'])
df.to_csv(r/'density.csv',index=False)
print(df.round(5).to_string(index=False))
