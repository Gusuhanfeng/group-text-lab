from pathlib import Path
import requests,hashlib,time,sys
from concurrent.futures import ThreadPoolExecutor
name=sys.argv[1]
url='https://huggingface.co/'+name
d=requests.get('https://huggingface.co/api/models/'+name+'?blobs=true',timeout=30).json()
assert d['cardData']['license'] in ['mit','apache-2.0','bsd-3-clause']
p=Path('weights')/name.split('/')[-1]
p.mkdir(exist_ok=True)
def fetch(s):
 f=s['rfilename']
 if f not in ['1_Pooling/config.json','config.json','merges.txt','vocab.json','tokenizer.json','special_tokens_map.json','tokenizer_config.json','sentence_bert_config.json','README.md']:return
 dest=p/f;dest.parent.mkdir(exist_ok=True)
 def ok(a):
  if not a.exists() or a.stat().st_size!=s['size']:return False
  buf=a.read_bytes()
  return hashlib.sha256(buf).hexdigest()==s['lfs']['sha256'] if 'lfs' in s else hashlib.sha1(b'blob '+str(len(buf)).encode()+b'\0'+buf).hexdigest()==s['blobId']
 for j in range(3):
  if ok(dest):return
  try:
   tmp=dest.with_suffix('.partial')
   with requests.get('https://modelscope.cn/models/Qwen/Qwen3-Embedding-0.6B/resolve/master/'+f+'?download=true&t='+str(time.time()),stream=True,timeout=75) as r:
    if r.status_code!=200:raise RuntimeError(r.status_code)
    with tmp.open('wb') as o:
     for chunk in r.iter_content(1024*512):o.write(chunk)
   assert ok(tmp)
   tmp.replace(dest);print('checked',f,flush=True);return
  except Exception as exc:print(f,type(exc).__name__,flush=True)
 raise RuntimeError(f)
with ThreadPoolExecutor(5) as pool:list(pool.map(fetch,d['siblings']))
print(d['sha'])


import concurrent.futures as cf
s=next(x for x in d['siblings'] if x['rfilename']=='model.safetensors')
url='https://modelscope.cn/models/Qwen/Qwen3-Embedding-0.6B/resolve/master/model.safetensors'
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
assert name=='Qwen/Qwen3-Embedding-0.6B'
part(0)
with cf.ThreadPoolExecutor(12) as pool:list(pool.map(part,range(n)))
buf=b''.join((p/f'part{i}').read_bytes() for i in range(n))
assert hashlib.sha256(buf).hexdigest()==s['lfs']['sha256']
(p/'model.safetensors').write_bytes(buf)
print(d['sha'])
