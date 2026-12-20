import sys
sys.path.insert(0,'weights/gpu24')
import torch,numpy as np,pandas as pd
from transformers import AutoModel,AutoTokenizer
from pathlib import Path
d=Path('fusion/local24')
base=Path('weights/ModernBERT-base')
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
m=AutoModel.from_pretrained(base,local_files_only=True,attn_implementation='eager',reference_compile=False).eval().float().cuda()
ab=np.load(d/'pairs.npz')['ab'];ab=np.stack([ab,ab[:,::-1]],1).reshape(-1,2)
texts=pd.read_csv('data/train.csv').text.tolist()
print(torch.cuda.get_device_name(),torch.__version__)
with torch.no_grad():
 for i in [0,320,1488]:
  z=np.load(d/f'layer{i}.npz');ix=z['ix']
  a=tok([texts[j] for j in ab[ix,0]],[texts[j] for j in ab[ix,1]],padding=True,truncation=True,max_length=80,return_tensors='pt')
  jj=((a.attention_mask.sum(1)-1)[:,None]*torch.linspace(0,1,10)).round().long()
  actual=m(**a.to('cuda')).last_hidden_state[torch.arange(len(ix))[:,None],jj]
  expect=m.final_norm(torch.tensor(z['v'],device='cuda'))
  print(i,(actual-expect).abs().max().item())
  torch.testing.assert_close(actual,expect,rtol=.001,atol=.001)
