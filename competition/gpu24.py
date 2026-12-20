import requests,hashlib,zipfile,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
d=Path("weights/gpu24");d.mkdir(exist_ok=True)
url="https://download-r2.pytorch.org/whl/cu126/torch-2.8.0%2Bcu126-cp312-cp312-win_amd64.whl"
n=2915418348;step=8388608;t=time.time()
def fetch(i):
 f=d/str(i);end=min(i+step,n)-1
 if f.exists() and f.stat().st_size==end-i+1:return f
 for k in range(3):
  try:
   r=requests.get(url,headers={'Range':f'bytes={i}-{end}'},timeout=18,stream=True)
   assert r.headers.get('Content-Range')==f'bytes {i}-{end}/{n}',r.headers.get('Content-Range')
   buf=r.content;assert len(buf)==end-i+1
   f.write_bytes(buf);return f
  except Exception:
   if k==2:raise
with ThreadPoolExecutor(12) as pool:
 files=[]
 for j,f in enumerate(pool.map(fetch,range(0,n,step))):
  files.append(f)
  if j%25==0:print(j,time.time()-t)
h=hashlib.sha256();p=d/'torch.zip'
with p.open('wb') as w:
 for f in files:
  buf=f.read_bytes();w.write(buf);h.update(buf)
assert h.hexdigest()=='f6c79eac0018f9d131479ee1b7a68edb030619a316bfbc69275043aa4f338e4c'
with zipfile.ZipFile(p) as z:z.extractall(d)
for f in files:f.unlink()
p.unlink()
print('done',time.time()-t)
