import requests,zipfile,io
from pathlib import Path
d=Path('fusion/local29')
r=requests.get('https://www.kaggle.com/api/v1/datasets/download/lumibee/ntl-prefixb-full-115',timeout=25)
print(r.status_code,len(r.content));z=zipfile.ZipFile(io.BytesIO(r.content))
for key,size in [('flash_features.csv',650736),('glm53_features.csv',649722),('paired_token_features.parquet',1434524),('spec.json',2555)]:
 data=z.read(key);assert len(data)==size;(d/key).write_bytes(data)
