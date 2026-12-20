from pathlib import Path
import torch,numpy as np,pandas as pd,time
from transformers import AutoTokenizer,AutoModel
torch.set_num_threads(7)
tr=pd.read_csv('data/train.csv')
base=Path('weights/ModernBERT-base')
d=Path('fusion/local24')
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
model=AutoModel.from_pretrained(base,local_files_only=True,attn_implementation='eager',reference_compile=False).eval().float()
z={}
def capture(k):
 def hook(m,x,v):z[k]=x[0]
 return hook
model.layers[-1].mlp.Wo.register_forward_hook(capture('u'))
model.final_norm.register_forward_hook(capture('v'))
texts=tr.text.tolist()
ab=np.load(d/'pairs.npz')['ab'];ab=np.stack([ab,ab[:,::-1]],1).reshape(-1,2);ids=np.arange(len(ab))
start=time.time()
with torch.no_grad():
 for i in range(0,len(ids),16):
  f=d/f'layer{i}.npz'
  if f.exists():continue
  ix=ids[i:i+16]
  a=tok([texts[j] for j in ab[ix,0]],[texts[j] for j in ab[ix,1]],padding=True,truncation=True,max_length=80,return_tensors='pt')
  h=model(**a).last_hidden_state
  assert torch.allclose(model.final_norm(z['v']),h)
  jj=((a.attention_mask.sum(1)-1)[:,None]*torch.linspace(0,1,10)).round().long()
  np.savez(f,ix=ix,**{k:x[torch.arange(len(ix))[:,None],jj].numpy() for k,x in z.items()})
  if i%320==0:print(i,time.time()-start)
 np.savez(d/'norm.npz',weight=model.final_norm.weight.numpy(),ids=np.array(tr.id.tolist(),dtype='U'))
print('done',time.time()-start)
