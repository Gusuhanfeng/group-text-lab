from pathlib import Path
import torch,numpy as np,pandas as pd,sys,time,os
from transformers import AutoModel,AutoTokenizer,AutoModelForCausalLM
torch.set_num_threads(6)
root=Path('weights')
tr=pd.read_csv('data/train.csv')
dest=Path('fusion/research19');dest.mkdir(exist_ok=True,parents=True)
start=time.time()
mode=sys.argv[1]
out=dest/(mode+'.npz')
tok=AutoTokenizer.from_pretrained(root/mode,local_files_only=True)
if mode in ('styledistance','ModernBERT-base'):
 model=AutoModel.from_pretrained(root/mode,local_files_only=True,attn_implementation="eager",**({"reference_compile":False} if mode=="ModernBERT-base" else {})).eval().float()
else:
 from transformers import AutoConfig
 from safetensors.torch import load_file
 model=AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(root/mode,local_files_only=True)).eval()
 missing,extra=model.load_state_dict(load_file(root/mode/'verified.safetensors'),strict=False)
 assert set(missing)<={'lm_head.weight'}
 model.tie_weights()
 tok.pad_token=tok.eos_token
texts=tr.text.fillna('').tolist()
idx=np.argsort([len(t) for t in texts]);rows=[]
with torch.inference_mode():
 for j in range(0,len(idx),12):
  path=dest/(mode+'_part'+str(j)+'.npy')
  if path.exists():rows.append(np.load(path));continue
  t=tok([texts[i] for i in idx[j:j+12]],padding=True,truncation=True,max_length=160,return_tensors='pt')
  if mode in ('styledistance','ModernBERT-base'):
   h=model(**t).last_hidden_state
   m=t.attention_mask.unsqueeze(-1)
   z=((h*m).sum(1)/m.sum(1)).numpy()
  else:
   scores=model(t.input_ids[:,:-1],attention_mask=t.attention_mask[:,:-1],use_cache=False).logits
   gold=scores.gather(-1,t.input_ids[:,1:,None])
   rank=(scores>gold).sum(-1).numpy()
   loss=(torch.logsumexp(scores,dim=-1)-gold.squeeze(-1)).numpy()
   feats=[]
   for n,r,l in zip(t.attention_mask.sum(1).tolist(),rank,loss):
    n=n-1
    bins=np.digitize(r[:n],[1,3,10,30,100,300,1000,3000])
    a=np.log1p(r[:n]);f=[]
    for k in [1,2,3]:
     f.extend(np.bincount(bins[:-k]*9+bins[k:],minlength=81)/max(n-k,1))
    for u in [a,l[:n]]:
     f.extend(np.quantile(u,[.1,.25,.5,.75,.9]))
     for k in [1,2,3,5]:
      if n>k:f.extend([np.mean(np.abs(u[:-k]-u[k:])),np.mean((u[:-k]-u.mean())*(u[k:]-u.mean()))])
      else:f.extend([0,0])
    feats.append(f)
   z=np.array(feats)
  assert np.isfinite(z).all()
  np.save(path,z);rows.append(z)
  if j%300==0:print(mode,j,round(time.time()-start,2),flush=True)
 np.savez(out,ids=np.array(tr.id.tolist(),dtype="U"),x=np.vstack(rows)[np.argsort(idx)])
 print('done',mode,time.time()-start)
