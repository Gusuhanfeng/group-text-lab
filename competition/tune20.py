import numpy as np,pandas as pd,torch,time
from pathlib import Path
from torch import nn
from torch.nn import functional as fn
torch.set_num_threads(4)
d=Path('fusion/spec20')
tr=pd.read_csv('data/train.csv')
y=pd.Categorical(tr.model).codes.astype(int)
g=tr.prompt_id.values
pairs=[(7,8),(9,10),(0,9),(0,10),(6,7),(12,13),(13,14),(11,16)]
with np.load(d/'norm.npz') as z:
 assert np.array_equal(tr.id,z['ids'])
 norm=torch.tensor(z['weight'])
U=torch.empty(len(y),10,1152);V=torch.empty(len(y),10,768)
seen=[]
for f in d.glob('layer*.npz'):
 with np.load(f) as z:
  U[z['ix']]=torch.tensor(z['u']);V[z['ix']]=torch.tensor(z['v']);seen.extend(z['ix'])
assert sorted(seen)==list(range(len(y)))
t=time.time()
class Expert(nn.Module):
 def __init__(self):
  super().__init__()
  self.A=nn.Linear(1152,8,bias=False)
  self.B=nn.Linear(8,768,bias=False)
  nn.init.zeros_(self.B.weight)
  self.H=nn.Linear(768,len(pairs))
 def forward(self,i):
  h=fn.layer_norm(V[i]+2*self.B(self.A(U[i])),(768,),norm,eps=1e-5).mean(1)
  return self.H((h-mu)/sd)
for seed in (18031,18079):
 for k in [f'{i}-{j}' for i in range(5) for j in range(3)]+list(map(str,range(5))):
  path=d/f'ft{seed}_{k}.npz'
  if path.exists():continue
  with np.load(f'fusion/nested18/{seed}/{k}.npz') as z:a,b=z['train'],z['ix']
  assert not set(g[a])&set(g[b])
  torch.manual_seed(seed+int(b[0]))
  a=a[np.isin(y[a],np.unique(pairs))]
  x=fn.layer_norm(V[a],(768,),norm,eps=1e-5).mean(1)
  mu=x.mean(0);sd=x.std(0).clamp_min(.06)
  target=torch.tensor(np.stack([(y==u).astype(float)-(y==v) for u,v in pairs],1)).float()
  net=Expert()
  opt=torch.optim.AdamW([dict(params=net.H.parameters(),lr=.002),dict(params=[*net.A.parameters(),*net.B.parameters()],lr=.001)])
  out={'ix':b}
  for epoch in range(1,5):
   for i in torch.tensor(a)[torch.randperm(len(a))].split(96):
    v=target[i];s=net(i)
    loss=(fn.softplus(-s*v)*v.abs()).sum()/v.abs().sum()
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
   if epoch in (1,2,4):
    with torch.no_grad():
     out[f'e{epoch}']=torch.cat([net(j) for j in torch.tensor(b).split(128)]).numpy()
     assert np.isfinite(out[f'e{epoch}']).all()
  assert net.B.weight.norm()>0
  np.savez(path,**out)
  print(seed,k,round(time.time()-t,2),float(net.B.weight.detach().norm()))
