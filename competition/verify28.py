from pathlib import Path
import numpy as np,pandas as pd,ast,json
d=Path('fusion/local28')
data=[dict(np.load(f)) for f in sorted(d.glob('fresh*.npz'))]
assert len(data)==10
a=np.stack([u['scores'] for u in data]);g=a-a[:,:,:1]
p=sum(t['parts'] for t in data)/120
assert np.allclose(p.sum(1),g.mean((0,1)))
bs=np.random.default_rng(28).multinomial(150,np.ones(150)/150,10000)@p.T
r=pd.DataFrame(dict(name=np.tile(data[0]['names'],2),atlas=np.repeat([.44,.32],7),mean=g.mean((0,1)),first=g[:5].mean((0,1)),second=g[5:].mean((0,1)),low=np.quantile(bs,.025,0),high=np.quantile(bs,.975,0)))
print(a[:,:,0].mean(),r.round(6).to_string(index=False))
r.to_csv(d/'confirmation.csv',index=False)
n=json.loads((d/'NTL_Paysis_28.ipynb').read_text('utf8'))
orig=json.loads((d/'paysis_v1.ipynb').read_text('utf8'))
assert [c['source'] for c in n['cells'][:-1]]==[c['source'] for c in orig['cells']]
assert n['metadata']['kaggle']['dataSources']==orig['metadata']['kaggle']['dataSources']
ast.parse(''.join(n['cells'][-1]['source']))
train=pd.read_csv('data/train.csv',dtype={'id':str})
demo=pd.read_csv('data/test.csv',dtype={'id':str})
sample=pd.concat([demo,train.groupby('model',group_keys=False).sample(n=5,random_state=28)])
assert sample.id.is_unique and len(sample)==93
print('checked',len(sample),len(n['cells']))
