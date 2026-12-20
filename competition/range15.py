from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests,hashlib,time
root=Path('weights/distilgpt2')
repo='distilbert/distilgpt2'
meta=requests.get('https://huggingface.co/api/models/'+repo+'?blobs=true',timeout=20).json()
f=next(x for x in meta['siblings'] if x['rfilename']=='model.safetensors')
n=f['size']
def one(start):
 end=min(n,start+4194304)-1
 for i in range(6):
  try:
   r=requests.get('https://huggingface.co/'+repo+'/resolve/main/model.safetensors?chunk='+str(start)+'&n='+str(i),headers={'Range':f'bytes={start}-{end}'},timeout=22)
   if r.status_code==206 and len(r.content)==end-start+1:return r.content
  except requests.RequestException:pass
 raise RuntimeError(start)
data=b''.join(ThreadPoolExecutor(8).map(one,range(0,n,4194304)))
assert hashlib.sha256(data).hexdigest()==f['lfs']['sha256']
(root/'verified.safetensors').write_bytes(data)
print('verified',len(data))
