import sys
sys.path.insert(0,'weights/gpu24')
import torch,numpy as np,pandas as pd,time
from transformers import AutoModelForCausalLM,AutoTokenizer
from pathlib import Path
d=Path('fusion/local25');base=Path('weights/Qwen2.5-0.5B')
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
m=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.float16).eval().cuda()
tr=pd.read_csv('data/train.csv')
t=time.time()
texts=tok(tr.text.tolist(),add_special_tokens=False,truncation=True,max_length=384).input_ids
ids=np.argsort(list(map(len,texts)))
print(torch.cuda.get_device_name(),len(ids))
with torch.inference_mode():
 for i in range(0,len(ids),12):
  f=d/f'q{i}.npz'
  if f.exists():continue
  ix=ids[i:i+12];ln=np.array([len(texts[j]) for j in ix]);n=max(ln)
  x=torch.tensor([[tok.eos_token_id]+texts[j]+[0]*(n-len(texts[j])) for j in ix],device='cuda')
  r=m.model(x[:,:-1],output_hidden_states=True,use_cache=False)
  mask=torch.arange(n,device='cuda')[None,:]<torch.tensor(ln,device='cuda')[:,None]
  vec=[]
  for l in [4,12,20,24]:
   h=r.hidden_states[l].float()
   h=torch.nn.functional.normalize(h,dim=-1)*30
   for z in [h,torch.diff(h,dim=1,prepend=h[:,:1]).abs()]:
    vec.append(((z*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]).cpu().numpy())
  a=x[:,1:][mask];rows=[];inds=[]
  for h,y in zip(r.last_hidden_state[mask].split(384),a.split(384)):
   logits=m.lm_head(h).float()
   obs=logits.gather(1,y[:,None])
   top,k=logits.topk(12,1)
   norm=logits.logsumexp(1,keepdim=True)
   rows.append(torch.cat([obs-norm,top-norm],1).cpu().numpy())
   inds.append(k.int().cpu().numpy())
  np.savez(f,ix=ix,ln=ln,vec=np.hstack(vec),obs=a.int().cpu().numpy(),top=np.vstack(inds),lp=np.vstack(rows))
  if i%240==0:print(i,time.time()-t,torch.cuda.max_memory_allocated())
print('done',time.time()-t)
