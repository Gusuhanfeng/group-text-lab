import pandas as pd,numpy as np
from pathlib import Path
d=pd.read_csv('fusion/replicate.csv')
assert len(d)==240 and not d.isna().any().any() and not d.duplicated(['seed','fold','rate','model']).any()
d['win']=d.delta>1e-10
print(d.groupby('model').agg({'delta':'mean','win':'sum','corrected':'sum','lost':'sum'}))
print(d[d.model=='extra_roberta'].groupby('rate').agg({'delta':'mean','win':'sum','corrected':'sum','lost':'sum'}))
print(d[(d.model=='roberta')&(d.rate==.15)].delta.to_list())
