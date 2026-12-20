import torch,pandas as pd,numpy as np,time
from pathlib import Path
from torch import nn
torch.set_num_threads(3)
d=Path('fusion/test22')
tr=pd.read_csv('data/train.csv')
y=pd.Categorical(tr.model).codes.astype(int)
g=tr.prompt_id.values
q=np.load('qa/oof__q38r4__oof.npz')
Q=pd.DataFrame(q['lp'],index=q['ids'],columns=q['labels']).loc[tr.id,sorted(tr.model.unique())].values
tab=pd.read_csv('fusion/test22/oof.csv').set_index('id').loc[tr.id]
inp=[Q]+[tab[[k+s for s in sorted(tr.model.unique())]].values for k in ('LL_','S_')]
X=torch.tensor(np.hstack([(a-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),1e-5) for a in inp]),dtype=torch.float)
Y=torch.tensor(y)
class SetNet(nn.Module):
 def __init__(self):
  super().__init__()
  self.inp=nn.Linear(54,64)
  self.att=nn.TransformerEncoderLayer(64,4,128,dropout=.16,batch_first=True,norm_first=True)
  self.head=nn.Linear(64,18)
 def forward(self,x,mask):
  return self.head(self.att(self.inp(x),src_key_padding_mask=mask))
def pack(ix,grp):
 rows=[ix[grp==k] for k in np.unique(grp)]
 mat=np.full((len(rows),max(map(len,rows))),-1)
 for j,r in enumerate(rows):mat[j,:len(r)]=r
 return torch.tensor(mat)
t=time.time()
for seed in [18031,18079]:
 dest=d/str(seed);dest.mkdir(exist_ok=True)
 for f in sorted(Path(f'fusion/nested18/{seed}').glob('[0-4]*.npz')):
  key=f.stem
  if len(key)>3:continue
  with np.load(f) as z:a,b=z['train'],z['ix']
  assert not set(g[a])&set(g[b])
  train=pack(a,g[a]);torch.manual_seed(seed+int(b[0]))
  net=SetNet()
  opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
  tests=[]
  for h in Path(f'fusion/mix21/{seed}').glob(key+'_*.npz'):
   with np.load(h) as z:ix,grp=z['ix'],z['g']
   assert np.isin(ix,b).all()
   tests.append((h,ix,pack(ix,grp),{}))
  assert len(tests)==(7 if '-' in key else 19)
  for ep in range(1,21):
   net.train()
   for batch in train[torch.randperm(len(train))].split(24):
    mask=(batch<0)|(torch.rand(batch.shape)<torch.rand(len(batch),1)*.65)
    mask[:,0]=False
    z=net(X[batch],mask)
    loss=nn.functional.cross_entropy(z[~mask],Y[batch[~mask]],label_smoothing=.04)
    opt.zero_grad();loss.backward();opt.step()
   if ep in (5,10,20):
    net.eval()
    with torch.no_grad():
     for h,ix,m,o in tests:
      out=torch.zeros(len(y),18)
      out[m[m>=0]]=net(X[m],m<0)[m>=0]
      o[str(ep)]=out[ix].numpy()
      assert np.isfinite(o[str(ep)]).all()
  for h,ix,m,o in tests:np.savez(dest/h.name,ix=ix,**o)
  print(seed,key,time.time()-t)
