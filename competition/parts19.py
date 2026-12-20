import requests,time,hashlib,concurrent.futures as cf
from pathlib import Path
p=Path('weights/ModernBERT-base')
d=requests.get('https://huggingface.co/api/models/answerdotai/ModernBERT-base?blobs=true',timeout=30).json()
s=next(x for x in d['siblings'] if x['rfilename']=='model.safetensors')
url='https://huggingface.co/answerdotai/ModernBERT-base/resolve/'+d['sha']+'/model.safetensors'
def part(i):
 a=i*4194304;b=min(s['size'],a+4194304)-1
 f=p/f'part{i}'
 if f.exists() and f.stat().st_size==b-a+1:return
 for j in range(4):
  try:
   r=requests.get(url+'?download=true&t='+str(time.time_ns())+str(i),headers={'Range':f'bytes={a}-{b}'},timeout=35,stream=True)
   if r.status_code!=206:print(r.status_code,flush=True);r.close();continue
   assert len(r.content)==b-a+1
   f.write_bytes(r.content);print(i,flush=True);return
  except Exception as e:print(type(e).__name__,flush=True)
 raise RuntimeError(i)
n=(s['size']+4194303)//4194304
part(0)
with cf.ThreadPoolExecutor(12) as pool:list(pool.map(part,range(n)))
buf=b''.join((p/f'part{i}').read_bytes() for i in range(n))
assert hashlib.sha256(buf).hexdigest()==s['lfs']['sha256']
(p/'model.safetensors').write_bytes(buf)
print(d['sha'])
