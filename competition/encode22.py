import torch,time,numpy as np,pandas as pd,sys
from pathlib import Path
from transformers import AutoTokenizer,AutoModel
torch.set_num_threads(6)
d=Path('fusion/test22')
name=sys.argv[1]
base=Path('envs')
modelpath=next((base/'hf-cache/hub/models--BAAI--bge-large-zh-v1.5/snapshots').glob('79e77*')) if name=='bge' else base/'ntllm/Qwen3-Embedding-0.6B'
tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True)
model=AutoModel.from_pretrained(modelpath,local_files_only=True,attn_implementation='sdpa').eval().float()
model=torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8,inplace=True)
tr=pd.read_csv('data/train.csv')
rows=[];start=time.time()
with torch.inference_mode():
 for i in range(0,len(tr),32):
  f=d/f'{name}{i}.npy'
  if f.exists():rows.append(np.load(f));continue
  a=tok(tr.text.iloc[i:i+32].tolist(),padding=True,truncation=True,max_length=48,return_tensors='pt')
  h=model(**a).last_hidden_state
  m=a.attention_mask
  z=torch.cat([h[:,0] if name=='bge' else h[torch.arange(len(m)),m.sum(1)-1],(h*m[:,:,None]).sum(1)/m.sum(1,keepdim=True)],1).numpy()
  assert np.isfinite(z).all()
  rows.append(z);np.save(f,z)
  if i%320==0:print(i,time.time()-start)
 np.savez(d/(name+'.npz'),ids=np.array(tr.id.tolist(),dtype='U'),x=np.vstack(rows))
 print('done',time.time()-start)
