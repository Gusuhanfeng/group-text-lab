from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
from kernels import *
d=np.load('qa/oof__q38r4__oof.npz',allow_pickle=False)
q=pd.DataFrame(d['lp'],index=d['ids'],columns=d['labels']).loc[tr.id,enc.classes_].values
rows=[]
for seed in (0,2026):
 p=np.load('qa/replay%d.npz'%seed)
 assert np.allclose(q,p['Qwen'])
 for name in ('Qwen','blend0.5','dp0.5_t0.65'):
  pr=p[name].argmax(1)
  rows.append((seed,name,ba(y,pr)))
  if name.startswith('dp'):
   c=pd.crosstab(tr.model,enc.inverse_transform(pr)).reindex(index=enc.classes_,columns=enc.classes_,fill_value=0)
   a=c.values+c.values.T
   print(seed,sorted([(a[i,j],str(enc.classes_[i]),str(enc.classes_[j])) for i,j in zip(*np.triu_indices(18,1))],reverse=True)[:4])
res=pd.DataFrame(rows,columns=['seed','method','BA'])
print(res)
res.to_csv('fusion/local_score/public_oof.csv',index=False)
