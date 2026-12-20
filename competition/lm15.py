import torch,numpy as np,pandas as pd
from transformers import AutoTokenizer,AutoModelForCausalLM
torch.set_num_threads(6)
root='weights/distilgpt2'
tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
from transformers import AutoConfig
from safetensors.torch import load_file
model=AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(root,local_files_only=True)).eval()
missing,extra=model.load_state_dict(load_file(root+'/verified.safetensors'),strict=False)
assert set(missing)<= {'lm_head.weight'},missing
model.tie_weights()
tr=pd.read_csv('data/train.csv')
ids=tok(tr.text.fillna('').tolist(),truncation=True,max_length=96)['input_ids']
rows=[]
with torch.inference_mode():
 for j in range(0,len(ids),12):
  batch=ids[j:j+12]
  t=torch.tensor([[50256]+v+[50256]*(96-len(v)) for v in batch])
  out=model(t[:,:-1],output_hidden_states=True,use_cache=False)
  loss=torch.nn.functional.cross_entropy(out.logits.flatten(0,1),t[:,1:].flatten(),reduction='none').reshape(len(batch),96)
  for i,v in enumerate(batch):
   n=max(1,len(v))
   a=loss[i,:n].numpy()
   h=out.hidden_states[-1][i,:n]
   rows.append(np.r_[np.quantile(a,[0,.1,.25,.5,.75,.9,1]),a.mean(),a.std(),a[:8].mean(),a[-8:].mean(),np.abs(np.diff(a)).sum()/n,h.mean(0).numpy(),h.std(0,unbiased=False).numpy()])
  if j%480==0:print(j,flush=True)
assert len(rows)==len(tr) and np.isfinite(rows).all()
np.savez('fusion/distil15.npz',x=np.array(rows),ids=tr.id.to_numpy(dtype=str))
