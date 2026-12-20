from pairs24 import *
import torch
from torch import nn
from torch.nn import functional as fn
torch.set_num_threads(4)
d=Path('fusion/local24')
r=np.load(d/'pairs.npz');ab=r['ab'];train=r['train']
n=len(ab)
U=torch.empty(n*2,10,1152);V=torch.empty(n*2,10,768)
seen=[]
for f in d.glob('layer*.npz'):
 with np.load(f) as z:
  U[z['ix']]=torch.tensor(z['u']);V[z['ix']]=torch.tensor(z['v']);seen.extend(z['ix'])
assert sorted(seen)==list(range(2*n))
norm=torch.tensor(np.load(d/'norm.npz')['weight'])
pos={tuple(x):i for i,x in enumerate(ab)}
j,l,h=train.T
ids=np.array([pos[tuple(sorted(x))] for x in train[:,1:]])
sign=torch.tensor(np.where(l<h,1.,-1.)).float()
U=U.view(n,2,10,-1);V=V.view(n,2,10,-1)
def pool(x):
 t=fn.layer_norm(x,(768,),norm,eps=1e-5)
 return (t[:,0,:5].mean(1)-t[:,1,:5].mean(1))
X=pool(V)
for seed in (18031,18079):
 for k in [f'{i}-{j}' for i in range(5) for j in range(3)]+list(map(str,range(5))):
  with np.load(f'fusion/nested18/{seed}/{k}.npz') as z:a,b=z['train'],z['ix']
  assert not set(tr.prompt_id[a])&set(tr.prompt_id[b])
  r=np.flatnonzero(np.isin(l,a)&np.isin(h,a));i=ids[r]
  test=np.flatnonzero(np.isin(ab[:,0],b)&np.isin(ab[:,1],b))
  torch.manual_seed(seed+int(b[0]))
  sd=X[i].square().mean(0).sqrt().clamp_min(.05)
  head=nn.Linear(768,4,bias=False)
  adapt=nn.Sequential(nn.Linear(1152,4,bias=False),nn.Linear(4,768,bias=False))
  nn.init.zeros_(adapt[1].weight)
  opt=torch.optim.AdamW([{'params':head.parameters(),'lr':.004},{'params':adapt.parameters(),'lr':.002}])
  def score(ix):return head(pool(V[ix]+2*adapt(U[ix]))/sd)
  out={}
  for epoch in range(13):
   logits=head(X[i]/sd) if epoch<5 else score(i)
   loss=fn.softplus(-logits[torch.arange(len(i)),j[r]]*sign[r]).mean()
   opt.zero_grad();loss.backward();opt.step()
   if epoch in (4,8,12):
    with torch.no_grad():out[str(epoch)]=score(test).numpy()
  np.savez(d/f'expert{seed}_{k}.npz',ab=ab[test],**out)
 print(seed)
