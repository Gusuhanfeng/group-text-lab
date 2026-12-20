from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import balanced_accuracy_score
import os
os.chdir(Path(__file__).resolve().parent)
root=Path('fusion/nested18')
tr=pd.read_csv('data/train.csv')
g=tr.prompt_id.to_numpy()
y=pd.factorize(tr.model,sort=True)[0]
models=['base','gemini','cluster','independent','combined','ari_choice']
frames=[];errors=[]
for seed in [18031,18079]:
 f=root/str(seed)
 df=pd.read_csv(f/'outer.csv')
 assert len(df)==95 and not df.duplicated(['fold','scene','rep']).any()
 allix=[]
 for i in range(5):
  with np.load(f/f'{i}.npz') as z:
   test=z['ix'];train=z['train'];allix.extend(test)
   assert not set(g[train])&set(g[test])
  inner=[]
  for j in range(3):
   with np.load(f/f'{i}-{j}.npz') as z:
    inner.extend(z['ix'])
    assert set(z['ix'])|set(z['train'])==set(train) and not set(g[z['ix']])&set(g[z['train']])
  assert sorted(inner)==sorted(train)
  assert len(pd.read_csv(f/f'inner{i}.csv'))==1665
 assert sorted(allix)==list(range(len(y)))
 for r in df.itertuples():
  with np.load(f/f'outer_{r.fold}_{r.rep}_{r.scene}.npz') as z:
   ix=z['ix'];p=z['pred'];gt=y[ix]
  with np.load(f/f'{r.fold}.npz') as z:assert set(ix)<=set(z['ix'])
  assert len(ix)==len(set(ix)) and len(set(gt))==18 and p.shape==(6,len(ix))
  for k,m in enumerate(models):
   assert abs(balanced_accuracy_score(gt,p[k])-getattr(r,m))<1e-10
   ok=p[k]==gt;ref=p[0]==gt
   errors.append([seed,r.fold,r.scene,r.rep,m,sum(ok&~ref),sum(ref&~ok),sum(p[k]!=p[0])])
 frames.append(df)
a=pd.concat(frames)
d=a.groupby(['seed','fold','scene']).mean(numeric_only=True)
z=d[models].sub(d.base,axis=0)
fold=z.groupby(level=[0,1]).mean()
out=fold.groupby(level=0).mean().T
out['mean']=fold.mean();out['worst']=z.groupby(level=2).mean().min()
out['wins']=(fold>1e-10).sum()
out['losses']=(fold< -1e-10).sum()
print(out.round(6).to_string())
print(d[['base','ari0','ariC','ariBest']].mean())
print(z.groupby(level=2).mean().round(5).to_string())
out.to_csv(root/'summary.csv');fold.to_csv(root/'byfold.csv');z.groupby(level=2).mean().to_csv(root/'scenes.csv')
pd.DataFrame(errors,columns=['seed','fold','scene','rep','model','fixed','lost','changes']).to_csv(root/'changes.csv',index=False)
print('independent checks passed',len(errors))
