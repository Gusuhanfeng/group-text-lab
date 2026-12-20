from kernels import *
import torch,sys,gc
from transformers import AutoTokenizer,AutoModel
import torch.nn.functional as F
torch.set_num_threads(6)
home=Path('weights')
@torch.inference_mode()
def embed(name):
 p=home/name
 tokenizer=AutoTokenizer.from_pretrained(p)
 m=AutoModel.from_pretrained(p,local_files_only=True).eval()
 order=np.argsort([len(x) for x in X])
 rows=[]
 for j in range(0,len(X),16):
  tok=tokenizer(X[order[j:j+16]].tolist(),padding=True,truncation=True,max_length=160,return_tensors='pt')
  z=m(**tok,output_hidden_states=True)
  mask=tok['attention_mask'].unsqueeze(-1)
  def pool(t):return (t*mask).sum(1)/mask.sum(1)
  h=z.last_hidden_state
  a=pool(h)
  rows.append(torch.cat([a,pool(z.hidden_states[len(z.hidden_states)//2]),(pool(h*h)-a*a).clamp_min(0).sqrt()],1).numpy())
  if j%320==0:print(name,j,flush=True)
 return np.vstack(rows)[np.argsort(order)]
def neural(z):
 z=normalize(StandardScaler().fit_transform(z).clip(-6,6))
 return (z@z.T).astype(float)
for name in sys.argv[1:]:
 try:
  dest=Path('qa')/(name+'.features.npy')
  if not dest.exists():np.save(dest,embed(name))
  z=np.load(dest)
  for mode,v in [('last',np.split(z,3,axis=1)[0]),('all',z)]:
   evaluate(neural(v),name+mode)
 except Exception:
  import traceback
  traceback.print_exc()
 gc.collect()
