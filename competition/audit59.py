import pandas as pd
from pathlib import Path
root=Path('fusion/local58')
d=pd.concat([pd.read_csv(root/f) for f in ['paired.csv','density.csv']])
d[['scenario','variant']]=d.source.str.split('_',expand=True)
assert len(d)==162 and not d.duplicated(['source','sample','reference']).any() and not d.isna().any().any()
d.to_csv(root/'all_scenarios.csv',index=False)
r=d.groupby(['sample','variant','reference']).agg(positive=('gain',lambda a:(a>0).sum()),both_seeds=('min_seed',lambda a:(a>0).sum()),positive_lower=('low',lambda a:(a>0).sum()),worst=('gain','min'),best=('gain','max'))
print(r.round(5))
r.to_csv(root/'robustness.csv')
