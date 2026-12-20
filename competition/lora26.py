import sys
sys.path.insert(0,'weights/gpu24')
import torch,numpy as np,pandas as pd,time,copy
from torch import nn
from transformers import AutoModel,AutoTokenizer
from pathlib import Path
torch.set_num_threads(3);torch.manual_seed(26)
d=Path('fusion/local26');base=Path('weights/all-MiniLM-L6-v2')
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
m=AutoModel.from_pretrained(base,local_files_only=True).cuda().requires_grad_(False)
class LR(nn.Module):
 def __init__(self,layer):
  super().__init__();self.layer=layer;self.a=nn.Linear(384,8,bias=False);self.b=nn.Linear(8,384,bias=False);nn.init.zeros_(self.b.weight)
 def forward(self,x):return self.layer(x)+2*self.b(self.a(x))
for layer in m.encoder.layer[-2:]:
 att=layer.attention.self
 att.query=LR(att.query);att.value=LR(att.value)
head=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,18)).cuda()
m.cuda().eval()
params=[p for p in m.parameters() if p.requires_grad]+list(head.parameters())
tr=pd.read_csv('data/train.csv');e=pd.read_csv(d/'large.csv',keep_default_na=False)
t=time.time()
def data(df):
 y=torch.tensor(pd.Categorical(df.model,categories=sorted(tr.model.unique())).codes.astype('int64'),device='cuda')
 b=tok(df.text.tolist(),padding='max_length',truncation=True,max_length=96,return_tensors='pt')
 return b.input_ids.cuda(),b.attention_mask.cuda(),y
def forward(batch,i):
 x,mask,y=batch;ms=mask[i]
 with torch.autocast('cuda',dtype=torch.bfloat16):
  h=m(input_ids=x[i],attention_mask=ms).last_hidden_state
  return head((h*ms[:,:,None]).sum(1)/ms.sum(1)[:,None]).float()
def train(batch,ids,opt,bs):
 w=1/torch.bincount(batch[-1][ids]).float()
 for ix in torch.split(ids[torch.randperm(len(ids),device='cuda')],bs):
  logits=forward(batch,ix);loss=nn.functional.cross_entropy(logits,batch[-1][ix],weight=w)
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
def snap():return [p.detach().clone() for p in params]
def restore(st):
 for p,x in zip(params,st):p.data.copy_(x)
batch=data(tr)
initial=snap()
if not (d/'stage1.pt').exists():
 opt=torch.optim.AdamW(params,lr=.0015)
 for i in range(0,len(e),8192):
  z=data(e.iloc[i:i+8192])
  train(z,torch.arange(len(z[0]),device='cuda'),opt,128)
  print(i,time.time()-t)
 torch.save(snap(),d/'stage1.pt')
stage=torch.load(d/'stage1.pt',weights_only=True)
for seed in [18031,18079]:
 for k in range(5):
  with np.load(f'fusion/nested18/{seed}/{k}.npz') as r:a,b=r['train'],r['ix']
  assert not set(tr.prompt_id[a])&set(tr.prompt_id[b])
  out={}
  for name,state,lr in [('cold',initial,.0015),('warm',stage,.0005)]:
   restore(state);opt=torch.optim.AdamW(params,lr=lr)
   for epoch in range(5):
    if epoch:train(batch,torch.tensor(a,device='cuda'),opt,96)
    if epoch in [0,2,4]:
     with torch.no_grad():out[name+str(epoch)]=torch.cat([forward(batch,ix) for ix in np.array_split(b,5)]).cpu().numpy()
   if name=='warm':torch.save(snap(),d/f'stage2_{seed}_{k}.pt')
  assert all(np.isfinite(h).all() for h in out.values())
  np.savez(d/f'lora{seed}_{k}.npz',ix=b,**out)
  print(seed,k,time.time()-t)
