from pathlib import Path
import torch,numpy as np,pandas as pd,time
from transformers import AutoTokenizer,AutoModelForMaskedLM
torch.set_num_threads(6)
tr=pd.read_csv('data/train.csv')
base=Path('weights/ModernBERT-base')
d=Path('fusion/mix21')
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
net=AutoModelForMaskedLM.from_pretrained(base,local_files_only=True,attn_implementation='eager',reference_compile=False).eval().float()
start=time.time()
ids=np.argsort(tr.text.str.len().values)
def pool(x):
 return torch.cat([x.mean(1),x.std(1),x.min(1).values,x.max(1).values,x[:,:6].mean(1)-x[:,6:].mean(1),x[:,::2].mean(1)-x[:,1::2].mean(1)],1)
rows=[]
with torch.inference_mode():
 for i in range(0,len(ids),16):
  ix=ids[i:i+16];f=d/f'm{i}.npy'
  if f.exists():rows.append(np.load(f));continue
  a=tok(tr.text.iloc[ix].tolist(),padding=True,truncation=True,max_length=96,return_tensors='pt')
  r=torch.arange(len(ix))[:,None]
  j=1+((a.attention_mask.sum(1)-3)[:,None]*torch.linspace(0,1,12)).round().long()
  gold=a.input_ids[r,j].clone()
  a.input_ids[r,j]=tok.mask_token_id
  h=net.model(**a).last_hidden_state[r,j]
  p=net.decoder(net.head(h)).log_softmax(-1)
  l=p.gather(-1,gold.unsqueeze(-1)).squeeze(-1)
  e=-(p.exp()*p).sum(-1)
  x=torch.stack([l,e,l+e,(p>l[:,:,None]).sum(-1).float().log1p(),p.amax(-1),l-p.amax(-1)],2)
  z=pool(x).numpy();assert np.isfinite(z).all()
  np.save(f,z);rows.append(z)
  if i%320==0:print(i,time.time()-start)
 np.savez(d/'finger.npz',x=np.vstack(rows)[np.argsort(ids)],ids=np.array(tr.id.tolist(),dtype='U'))
print('done',time.time()-start)
