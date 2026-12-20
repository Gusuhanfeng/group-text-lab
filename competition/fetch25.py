from pathlib import Path
import requests,zipfile,concurrent.futures
d=Path('fusion/local25')
def get(k):
 f=d/(k.split('/')[0]+'.zip')
 if not f.exists():
  r=requests.get('https://www.kaggle.com/api/v1/datasets/download/'+k,timeout=60)
  if r.content[:2]!=b'PK':print(k,r.status_code,r.headers.get('content-type'));return
  f.write_bytes(r.content)
 print(k,zipfile.ZipFile(f).namelist()[:12])
with concurrent.futures.ThreadPoolExecutor(4) as p:list(p.map(get,['willrice/name-that-llm-openrouter-harvest','seyitkaangunes/ntl-extra-api-passages','prvsiyan/prvsiyans-extended-name-that-llm-dataset','alisheryusufov/name-that-llm-13k-api-responses-with-provenance']))
