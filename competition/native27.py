import requests,io,numpy as np
from pathlib import Path
d=Path('fusion/local27')
url='https://www.kaggle.com/api/v1/datasets/download/lightningv08/ntl-olmo2-native24-final-inference-assets/ntl-native-q8-multidepth-fivefold-0679%2Foof_reference.npz?datasetVersionNumber=34'
with requests.get(url,stream=True,timeout=15) as r:
 print(r.status_code,r.headers.get('Content-Length'),r.headers.get('Content-Type'))
 data=next(r.iter_content(620000))
 if len(data)==587711:
  print(np.load(io.BytesIO(data),allow_pickle=False).files)
  (d/'native.npz').write_bytes(data)
