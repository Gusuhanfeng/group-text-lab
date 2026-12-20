from pathlib import Path
import pandas as pd
for n in ['independent','replicate','residual','balanced15']:
 d=pd.read_csv('fusion/'+n+'.csv')
 assert not d.isna().any().any()
 if n=='independent':d=d[d.pos=='before'].rename(columns={'gain':'corrected','loss':'lost'})
 assert not d.duplicated(['seed','fold','rate','model']).any()
 d['win']=d.delta>1e-10
 out=d.groupby('model').agg({'delta':'mean','win':'sum','corrected':'sum','lost':'sum'})
 out.join(d.groupby(['model','rate']).delta.mean().unstack()).to_csv('fusion/'+n+'_summary.csv')
 if n=='balanced15':print(out)
