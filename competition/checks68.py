from pathlib import Path
import json
import numpy as np
from adaptive71 import adaptive71
z=np.eye(6);h=z+2;labels=['claude-a','claude-b','claude-c','claude-d','kimi-x','gemini-x']
a=adaptive71(z,h,labels,[1,1,1,2,2,1],3,.25)
assert np.allclose(a[:3],h[:3]+.5) and np.array_equal(a[3:],h[3:])
assert np.array_equal(adaptive71(z,h,labels,np.arange(6),3,.25),h)
for f in ['grid68','grid69','grid70','grid71','grid72']:
 s=Path(f+'.py').read_text('utf-8-sig')
 assert '—' in s and '’‘“”' in s
 compile(s,f,'exec')
for f in ['V9','V10','V11']:
 n=json.loads(Path('fusion/local68/'+f+'.ipynb').read_text('utf8'))
 s=''.join(n['cells'][48]['source'])
 print(f,[l for l in s.splitlines() if 'h=blend68' in l],len(n['cells']))
 assert not n['metadata']['kaggle']['isInternetEnabled']
