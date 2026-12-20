import json,time,os
from pathlib import Path
from datetime import datetime
import numpy as np,pandas as pd,psutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from calibrated40 import calibrated40
threadpool_limits(4)
out=Path('fusion/local44')
out.mkdir(exist_ok=True)
tr=pd.read_csv('data/train.csv')
coef,bias=json.loads(Path('fusion/local43/parameters.json').read_text())
data=np.load('fusion/test22/qwen.npz')
assert np.array_equal(data['ids'],tr.id)
rng=np.random.default_rng(440)
vec=normalize(data['x'][:,:1024]).astype('f')
records=[]
for n in [512,2699,5400,10800]:
 if datetime.now()>=datetime(2026,12,20,7,40):break
 idx=np.arange(n)%len(tr)
 tf=TfidfVectorizer(sublinear_tf=True,stop_words='english').fit_transform(tr.text.iloc[idx])
 e=np.zeros((n,4096),'f')
 e[:,:1024]=vec[idx]
 z=rng.normal(size=(n,18))*2
 base=z-rng.uniform(size=z.shape)
 p=psutil.Process()
 mem=p.memory_info().rss
 start=time.perf_counter()
 y=calibrated40(z,e,tf,base,coef,bias)
 duration=time.perf_counter()-start
 peak=p.memory_info().peak_wset
 assert np.isfinite(y).all()
 if n<=2699:
  y2=calibrated40(z,e,tf,base,coef,bias,block=64)
  assert np.allclose(y,y2,atol=.0001)
 records.append([n,duration,mem/2**20,peak/2**20])
 pd.DataFrame(records,columns=['synthetic_rows','seconds','initial_MiB','process_peak_MiB']).to_csv(out/'bench.csv',index=False)
 print(records[-1],flush=True)
