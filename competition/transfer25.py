import sys
sys.path.insert(0,'weights/gpu24')
import torch,numpy as np,pandas as pd,time,zipfile,re,hashlib
from transformers import AutoModelForCausalLM,AutoTokenizer
from pathlib import Path
d=Path('fusion/local25');base=Path('weights/distilgpt2')
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
m=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.float16).eval().cuda()
tr=pd.read_csv('data/train.csv')
r=pd.read_csv(d/'retained.csv')
e=pd.read_csv(zipfile.ZipFile(d/'prvsiyan.zip').open('passages.csv'))
e=e.dropna(subset=['text']);e=e[e.text.map(lambda x:hashlib.sha256(re.sub(r'\W','',x.casefold()).encode()).hexdigest()).isin(r.sha)]
x=tok(tr.text.tolist(),truncation=True,max_length=64).input_ids
ln=torch.tensor(list(map(len,x)),device='cuda')
x=torch.tensor([a+[0]*(64-len(a)) for a in x],device='cuda')
h=np.zeros((len(x),18,3),np.float32)
t=time.time()
with torch.inference_mode():
 for j in [0,6,7,8,9,10]:
  label=sorted(tr.model.unique())[j]
  refs=e[e.model==label].sample(3,random_state=25)
  for l,ref in enumerate(refs.text):
   prefix=tok.encode(ref)[:56]+tok.encode('\n\n')
   for i in range(0,len(x),48):
    a=x[i:i+48];b=len(a)
    z=torch.cat([torch.tensor(prefix,device='cuda').expand(b,-1),a],1)
    scores=m(z[:,:-1],use_cache=False).logits[:,-64:].float()
    loss=torch.nn.functional.cross_entropy(scores.transpose(1,2),a,reduction='none')
    mask=torch.arange(64,device='cuda')[None,:]<ln[i:i+b,None]
    h[i:i+b,j,l]=(-(loss*mask).sum(1)/mask.sum(1)).cpu().numpy()
   print(j,l,time.time()-t)
  np.savez(d/'transfer.npz',h=h,ids=tr.id.to_numpy(dtype='U'))
