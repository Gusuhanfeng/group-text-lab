import pandas as pd
from pathlib import Path
out=[]
for n in ['family','generative','presence','stress','gated']:
 d=pd.read_csv('fusion/'+n+'15.csv')
 assert not d.duplicated(['seed','fold','rate','model']).any() and not d.isna().any().any()
 assert (d.groupby('model').size()==dict(stress=50,gated=70).get(n,40)).all()
 d['wins']=d.delta>1e-10
 d['losses']=d.delta< -1e-10
 d['experiment']=n
 out.append(d)
df=pd.concat(out)
agg={'delta':'mean','wins':'sum','losses':'sum','corrected':'sum','lost':'sum'}
r=df.groupby(['experiment','model']).agg(agg)
print(r)
r.to_csv('fusion/compare15_summary.csv')
print(out[-1].groupby('rate')[['delta','weight','cv']].mean())
