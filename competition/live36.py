import numpy as np,pickle,pandas as pd
from pathlib import Path
T=Path('fusion/local36/live')
tr=pd.read_csv('data/train.csv');g=pd.factorize(tr.prompt_id)[0];y=pd.factorize(tr.model,sort=True)[0]
hold=np.random.default_rng(35123).permutation(150)[:50]
bs=np.random.default_rng(360).multinomial(50,np.ones(50)/50,10000)
for seed in [18031,18079]:
 r=[]
 for f in T.glob(f'result{seed}*.pkl'):
  with f.open('rb') as a:r.extend(pickle.load(a))
 assert len(r)==120
 ix,w,p=[np.concatenate(u,axis=-1) for u in zip(*r)]
 m=np.bincount(g[ix],w)[hold]
 for i in [0,1]:
  v=np.bincount(g[ix],w*((p[2]==y[ix]).astype(float)-(p[i]==y[ix])))[hold]
  print(seed,['LP22','V3'][i],v.sum()/m.sum(),np.quantile((bs@v)/(bs@m),[.025,.975]))
