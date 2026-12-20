from pathlib import Path
import pandas as pd,numpy as np
D=Path('fusion/local27')
files=sorted(D.glob('nat18*.npz'));assert len(files)==10
data=[dict(np.load(f)) for f in files];cols=data[0]['cols'];n=len(cols)
a=np.stack([z['scores'] for z in data]).reshape(10,5,6,3,n)
assert np.isfinite(a).all()
g=a-a[...,:1];parts=sum(z['parts'] for z in data)/300
assert np.allclose(g.mean((0,1,2)).ravel(),parts.sum(1))
bs=np.random.default_rng(27).multinomial(150,np.ones(150)/150,5000)@parts.T
s=pd.DataFrame(dict(style=np.repeat([0,.25,.55],n),name=np.tile(cols,3),base=np.repeat(a[...,0].mean((0,1,2)),n),dev=g[:5].mean((0,1,2)).ravel(),check=g[5:].mean((0,1,2)).ravel(),gain=parts.sum(1),low=np.quantile(bs,.025,0),high=np.quantile(bs,.975,0),wins=(g.mean((1,2))>1e-10).sum(0).ravel(),worst=g.mean((0,1)).min(0).ravel()))
s[['fixed','lost','changes']]=sum(z['hits'] for z in data)
s.to_csv(D/'native_results.csv',index=False)
print(s[s.name.isin(['v26','famwide0.35','famexternal0.35','famlora0.22'])].round(5).to_string(index=False))
print(s.groupby('name')[['dev','check','gain','low','worst']].mean().sort_values('dev',ascending=False).round(5).head(5))
