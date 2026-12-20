from pathlib import Path
import numpy as np,pandas as pd
tr=pd.read_csv('data/train.csv')
labels=pd.factorize(tr.model,sort=True)[0]
parts=[]
for tag in ['screen','repeat']:
 root=Path('fusion/v21_'+tag)
 d=pd.read_csv(root/'metrics.csv')
 assert len(d)==490 and not d.duplicated(['seed','fold','rate','model']).any()
 for (seed,f,rate),g in d.groupby(['seed','fold','rate']):
  with np.load(root/f'{seed}_{f}_{rate}.npz') as dat:
   y=dat['y'];assert np.array_equal(y,labels[dat['ix']])
   w=1/np.bincount(y)[y]/18
   assert np.allclose(w.sum(),1)
   for r in g.itertuples():
    baseline=dat['baseline'];pred=dat[r.model]
    assert np.isclose(w@(pred==y),r.score) and np.isclose(w@(baseline==y),r.base)
    assert ((pred==y)&(baseline!=y)).sum()==r.fixed
    assert ((pred!=y)&(baseline==y)).sum()==r.lost
 d['part']=tag
 parts.append(d)
df=pd.concat(parts)
summary=df.groupby(['model','part']).delta.mean().unstack().join(df.groupby('model')[['fixed','lost','changes']].sum())
print(summary)
print(df.groupby(['model','rate']).delta.mean().unstack().round(5).to_string())
summary.to_csv('fusion/v21_summary.csv')
df.groupby(['model','rate']).delta.mean().unstack().to_csv('fusion/v21_scenarios.csv')
