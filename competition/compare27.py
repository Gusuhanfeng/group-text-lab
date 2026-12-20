import numpy as np,pandas as pd
from pathlib import Path
d=Path('fusion/local27')
fs=sorted(d.glob('nat18*.npz'))
a=[dict(np.load(f)) for f in fs]
name=a[0]['cols'];n=len(name)
g=np.stack([z['scores'] for z in a]).reshape(2,5,5,6,3,n)
p=sum(z['parts'] for z in a).reshape(3,n,150)/300
assert name[1]=='v26' and len(a)==10
b=np.random.default_rng(100).multinomial(150,np.ones(150)/150,10000)
pairs=[]
for i,s in enumerate([0,.25,.55]):
 for j,k in enumerate(name):
  delta=g[...,i,j]-g[...,i,1]
  assert np.isclose(delta.mean(),(p[i,j]-p[i,1]).sum())
  lo,hi=np.quantile(b@(p[i,j]-p[i,1]),[.025,.975])
  pairs.append([s,k,delta[0].mean(),delta[1].mean(),delta.mean(),lo,hi,delta.mean((0,1,2)).min()])
df=pd.DataFrame(pairs,columns='style name dev check mean low high min_scene'.split())
df.to_csv(d/'vs26.csv',index=False)
print(df[df.name=='resid0.55'].to_string(index=False))
print('passes',df.query('low>0 and check>0 and dev>0 and min_scene>0').name.value_counts())
print('stable vs26',df.groupby('name').min(numeric_only=True).query('check>0 and dev>0').sort_values('check',ascending=False).head(4))
print('native .35 v26 vs family',df[df.name=='famexternal0.35'].to_string(index=False))
