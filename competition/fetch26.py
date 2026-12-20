import requests,zipfile,pathlib,concurrent.futures
p=pathlib.Path('fusion/local26')
u='https://www.kaggle.com/api/v1/datasets/download/crtproduction/name-that-llm-open-pool'
r=requests.get(u,headers={'Range':'bytes=0-99'},stream=True,timeout=15);url=r.url;n=int(r.headers['Content-Range'].split('/')[-1]);r.close()
step=2**21
def part(i):
 j=min(i+step,n)-1;f=p/f'block{i}'
 if f.exists() and f.stat().st_size==j-i+1:return f
 for k in range(5):
  try:
   a=requests.get(url,headers={'Range':f'bytes={i}-{j}'},timeout=20)
   assert a.status_code==206 and a.headers['Content-Range']==f'bytes {i}-{j}/{n}' and len(a.content)==j-i+1
   f.write_bytes(a.content);return f
  except Exception:pass
 raise RuntimeError(i)
with concurrent.futures.ThreadPoolExecutor(12) as pool:files=list(pool.map(part,range(0,n,step)))
with (p/'pool.zip').open('wb') as w:
 for f in files:w.write(f.read_bytes())
z=zipfile.ZipFile(p/'pool.zip');print([(f.filename,f.file_size) for f in z.infolist()][:16]);assert z.testzip() is None
for f in files:f.unlink()
