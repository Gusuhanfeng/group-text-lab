from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score
import os
os.chdir(Path(__file__).resolve().parent)
root=Path('fusion/nested18')
y=pd.factorize(pd.read_csv('data/train.csv').model,sort=True)[0]
records=[]
for seed in (18031,18079):
 f=root/str(seed)
 for kind in ('avg','swap'):
  for path in f.glob(kind+'_*.npz'):
   _,fold,rep,scene=path.stem.split('_')
   with np.load(path) as data,np.load(f/f'outer_{fold}_{rep}_{scene}.npz') as reference:
    ix=data['ix']
    assert np.array_equal(ix,reference['ix'])
    p,v=(data['ref'],data['pred']) if kind=='swap' else data['pred']
    assert np.array_equal(p,reference['pred'][0])
    gt=y[ix]
    records.append([seed,kind,int(fold),scene,int(rep),balanced_accuracy_score(gt,v)-balanced_accuracy_score(gt,p)])
df=pd.DataFrame(records,columns=['seed','kind','fold','scene','rep','gain'])
assert len(df)==380
summary=df.groupby(['seed','kind','fold','scene']).gain.mean().unstack()
for (seed,kind),d in summary.groupby(level=[0,1]):
 assert np.allclose(pd.read_csv(root/str(seed)/(kind+'.csv'),index_col=0)[d.columns].values,d.values,atol=1e-10)
print(summary.mean(axis=1).groupby(level=[0,1]).mean())
summary.to_csv(root/'additional.csv')
