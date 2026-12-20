import numpy as np,pandas as pd,json,pickle
from pathlib import Path
T=Path('fusion/local35')
g=json.loads((T/'grid.json').read_text())
print(g['dynamic'][11])
for folder in [T,T/'repeat']:
 if not (folder/'verify.npz').exists():continue
 d=np.load(folder/'verify.npz');m=d['mass'][:,d['hold']];a=d['gain'][:,:,d['hold']]
 v=(a/m.sum(1)[:,None,None]).mean(0)
 print(folder,v.sum(1),v.max(1),v.sum(1)-v.max(1))
s=pd.read_csv(T/'screen.csv')
for i in [0,1,2]:
 sub=s[s.name.str.startswith('special')&s.name.str.endswith(str(i)+']')]
 print(sub.nlargest(1,'criterion'))
