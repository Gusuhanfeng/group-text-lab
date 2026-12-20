import numpy as np,pandas as pd,json,sys
from pathlib import Path
r=Path('fusion/local'+sys.argv[1])
grid=json.loads((r/'grid.json').read_text())
hold=np.load(r/'hold.npy')
dev=np.setdiff1d(np.arange(150),hold)
data=np.stack([sum(np.load(r/f'{seed}_{k}.npz')['mc'] for k in range(5)) for seed in [18031,18079]])
assert (data[:,:,1:]<=data[:,:,:1]).all()
def score(ids):
 a=data[:,:,:,ids,:].sum(3)
 assert (a[:,:,0]>0).all()
 return (a[:,:,1:]/a[:,:,:1]).mean(-1)
d=score(dev)
delta=d[:,:,2:]-d[:,:,1:2]
quality=delta.mean((0,1))-.4*delta.std((0,1))
order={k:max((j for j,g in enumerate(grid) if g[0]==k),key=lambda j:quality[j]) for k in ['cap','iter','style']}
pd.DataFrame([g+[quality[j],*delta[:,:,j].mean(0)] for j,g in enumerate(grid)],columns=['kind','a','b','selection','random','short','long','family','rare']).to_csv(r/'dev.csv',index=False)
(r/'selected.json').write_text(json.dumps([grid[j] for j in order.values()]))
v=score(hold)
bs=np.random.default_rng(683).multinomial(len(hold),np.ones(len(hold))/len(hold),4000)
def reweight(x):
 return (bs@x[:,:,hold,:].reshape(-1,len(hold),18)).reshape(2,5,len(bs),18)
den=reweight(data[:,:,0].astype(float))
print('proxy LP22 / V8',v[:,:,:2].mean((0,1)))
result=[]
for k,j in order.items():
 for ref in [0,1]:
  diff=v[:,:,j+2]-v[:,:,ref]
  ci=np.quantile((reweight((data[:,:,j+3]-data[:,:,ref+1]).astype(float))/den).mean((0,1,3)),[.025,.975])
  result.append([*grid[j],['LP22','V8'][ref],diff.mean(),*ci,*diff.mean(1),*diff.mean(0)])
df=pd.DataFrame(result,columns='method a b ref mean lo hi s1 s2 random short long family rare'.split())
print(df.round(5).to_string(index=False));df.to_csv(r/'review.csv',index=False)
