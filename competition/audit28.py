from pathlib import Path
import numpy as np,pandas as pd
d=Path('fusion/local28')
z=[dict(np.load(f)) for f in sorted(d.glob('score*.npz'))]
assert len(z)==10 and all(np.array_equal(t['cols'],z[0]['cols']) and np.array_equal(t['scene'],z[0]['scene']) for t in z)
n=len(z[0]['cols'])
a=np.stack([t['scores'] for t in z]);base=a[:,:,2*n,None];delta=a-base
print('base',base.mean())
p=sum(t['parts'] for t in z)/300
assert np.allclose(p.sum(1),delta.mean((0,1)))
bs=np.random.default_rng(28).multinomial(150,np.ones(150)/150,5000)@p.T
sc=z[0]['scene']
r=pd.DataFrame(dict(name=np.tile(z[0]['cols'],5),atlas=np.repeat([.32,.40,.44,.48,.56],n),dev=delta[:5].mean((0,1)),check=delta[5:].mean((0,1)),mean=p.sum(1),wins=(delta.mean(1)>1e-10).sum(0),low=np.quantile(bs,.025,0),high=np.quantile(bs,.975,0)))
r[['fixed','lost']]=sum(t['stats'] for t in z)
for s in np.unique(sc):r[s]=delta[:,sc==s].mean((0,1))
r['worst']=r[np.unique(sc)].min(axis=1)
r.to_csv(d/'sweep.csv',index=False)
for prefix in ['archiveLP','archiveprob','nativeLP','nativeprob','archivefamily','nativefamily','all','likelihood','base']:
 x=r[r.name.str.startswith(prefix)];print(x.sort_values('dev',ascending=False).iloc[0][['name','atlas','dev','check','low','worst']].to_list())
print(r.query('atlas==.44').sort_values('dev',ascending=False).head(3).round(5).to_string(index=False))
