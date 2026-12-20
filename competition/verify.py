from strict import *
import pandas as pd
def paired(seed):
 data=np.load('qa/strict%d.npz'%seed)
 assert all(np.isfinite(data[k]).all() and data[k].shape==(N,18) for k in data)
 fold=np.zeros(N,int)
 for i,(a,b) in enumerate(folds(seed)):fold[b]=i
 out=pd.DataFrame({'id':tr.id,'prompt':G,'fold':fold,'model':tr.model})
 for k in data:out[k]=enc.inverse_transform(data[k].argmax(1))
 out.to_csv('qa/predictions%d.csv'%seed,index=False)
 if not seed:
  assert np.array_equal(pd.read_csv('validation.csv').prediction.to_numpy(),out.base.to_numpy())
 wins=((out.adjust==out.model).astype(float)-(out.base==out.model).astype(float)).groupby(G).mean()
 rng=np.random.default_rng(395)
 print('paired prompt bootstrap',seed,np.quantile(rng.choice(wins.values,size=(4000,150)).mean(1),[.025,.975]))
 print('fold improvements:',[round(ba(y[b],data['adjust'][b].argmax(1))-ba(y[b],data['base'][b].argmax(1)),4) for a,b in folds(seed)])
 print('classes improved:',((out.adjust==out.model).groupby(out.model).mean()>(out.base==out.model).groupby(out.model).mean()).sum())
 print('mean recall shift under random downsampling of 9 classes')
 stats=[]
 for i in range(100):
  sel=np.zeros(N,bool)
  thin=rng.choice(18,9,replace=False)
  sel=(~np.isin(y,thin)) | (rng.random(N)<.4)
  pred=np.zeros_like(Y)
  for f in range(5):
   idx=sel & (fold==f)
   pred[idx]=calibrate(norm(data['blend'][idx])*1.8)
  stats.append([ba(y[sel],m[sel].argmax(1)) for m in [data['base'],data['blend'],pred]])
 print(np.mean(stats,axis=0))
for seed in [0,2026]:paired(seed)
