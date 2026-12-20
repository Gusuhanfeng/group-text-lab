import sys
sys.path.insert(0,'weights/gpu24')
import torch,numpy as np,pandas as pd,time
from torch import nn
import torch.nn.functional as F
from pathlib import Path
torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
d=Path('fusion/local25');tr=pd.read_csv('data/train.csv')
x=torch.tensor(np.c_[np.load(d/'vec.npy')[:,::3],np.load(d/'stat.npy'),np.load('fusion/research19/styledistance.npz')['x']],dtype=torch.float,device='cuda')
y=torch.tensor(pd.Categorical(tr.model).codes.astype(int),device='cuda')
g=torch.tensor(pd.factorize(tr.prompt_id)[0],device='cuda')
class Flip(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x):return x.view_as(x)
 @staticmethod
 def backward(ctx,grad):return -grad
start=time.time()
for seed in [18031,18079]:
 for f in sorted(Path('fusion/nested18',str(seed)).glob('[0-4]*.npz')):
  with np.load(f) as z:a,b=z['train'],z['ix']
  assert not set(tr.prompt_id[a])&set(tr.prompt_id[b])
  X=((x-x[a].mean(0))/x[a].std(0).clamp_min(.0001)).clip(-4,4)
  out={}
  for task in ['plain','dis','con','both']:
   torch.manual_seed(seed+int(b[0]))
   net=nn.Sequential(nn.Dropout(.25),nn.Linear(X.size(1),192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.2),nn.Linear(192,96)).cuda()
   head=nn.Linear(96,18).cuda();adv=nn.Linear(96,150).cuda()
   opt=torch.optim.AdamW([*net.parameters(),*head.parameters(),*adv.parameters()],lr=.0015)
   for epoch in range(1,13):
    net.train()
    for ii in np.array_split(np.random.default_rng(seed+epoch).permutation(a),5):
     h=net(X[ii]);t=y[ii];p=g[ii]
     loss=F.cross_entropy(head(h),t)
     if task in ('dis','both'):loss=loss+.32*F.cross_entropy(adv(Flip.apply(h)),p)
     if task in ('con','both'):
      z=F.normalize(h);s=(z@z.T)/.15
      pos=(t[:,None]==t)&(p[:,None]!=p)
      hard=(p[:,None]==p)&(t[:,None]!=t)
      sim=(s+hard*2).fill_diagonal_(-1e4).log_softmax(1)
      loss=loss-.35*((pos*sim).sum(1)/pos.sum(1).clamp_min(1)).mean()
     opt.zero_grad();loss.backward();opt.step()
    if epoch in (4,8,12):
     net.eval()
     with torch.no_grad():out[task+str(epoch)]=head(net(X[b])).cpu().numpy()
  np.savez(d/f'net{seed}_{f.stem}.npz',ix=b,**out)
  print(seed,f.stem,time.time()-start)
