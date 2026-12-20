import numpy as np,pandas as pd,itertools
from pathlib import Path
R=Path('fusion/local43')
hold=np.random.default_rng(35123).permutation(150)[:50]
d=[]
for r,s in itertools.product(range(4),[18031,18079]):
 z=[np.load(R/f'{r}_{s}_{k}.npz') for k in range(5)]
 x=sum(i['gain'] for i in z)[:,hold];m=sum(i['mass'] for i in z)[hold]
 d.append([x[3],x[3]-x[-2],m])
x=np.array(d);m=x[:,2];rng=np.random.default_rng(450)
res=[]
for label,g in zip(['V4','LP22'],[x[:,0],x[:,1]]):
 gain=(g.sum(1)/m.sum(1)).mean()
 contrib=(g/m.sum(1)[:,None]).mean(0)
 ids=np.argsort(-contrib)
 p=(np.sum((rng.choice([-1,1],(100000,len(hold)))@contrib)>=gain-1e-12)+1)/100001
 for k in [0,1,3,5,10]:
  j=ids[k:]
  res.append([label,k,(g[:,j].sum(1)/m[:,j].sum(1)).mean(),(contrib>0).sum(),(contrib<0).sum(),p])
df=pd.DataFrame(res,columns=['baseline','drop_top','gain','improved','worse','signflip_one_sided'])
df.to_csv('fusion/local45/audit.csv',index=False);print(df.to_string(index=False))
