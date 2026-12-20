from pathlib import Path
import numpy as np,pandas as pd
D=Path('fusion/local29')
z=[dict(np.load(f)) for f in sorted(D.glob('fresh*.npz'))]
assert len(z)==10 and all(np.array_equal(t['cols'],z[0]['cols']) and np.array_equal(t['scene'],z[0]['scene']) for t in z)
a=np.stack([t['scores'] for t in z]);g=a-a[:,:,:1];p=sum(t['parts'] for t in z)/240
assert np.allclose(g.mean((0,1)),p.sum(1))
bs=np.random.default_rng(29).multinomial(150,np.ones(150)/150,5000)@p.T
n=z[0]['cols'];wt=z[0]['atlas']
r=pd.DataFrame(dict(head=np.tile(n,len(wt)),atlas=np.repeat(wt,len(n)),dev=g[:5].mean((0,1)),check=g[5:].mean((0,1)),gain=p.sum(1),low=np.quantile(bs,.025,0),high=np.quantile(bs,.975,0),wins=(g.mean(1)>1e-9).sum(0)))
sc=z[0]['scene']
for s in np.unique(sc):r[s]=g[:,sc==s].mean((0,1))
r['worst']=r[np.unique(sc)].min(axis=1)
print(a[:,:,0].mean())
r.to_csv(D/'confirm.csv',index=False)
print(r.query("head in ['base','old_0.7','noPB'] and atlas in [.44,.32]").iloc[:,:8].round(6).to_string(index=False))
for x in [r,r[r.atlas==.44],r[r['head']=='base'],r[r['head'].str.startswith(('prefix','joint','compact'))]]:
 print(x.sort_values('dev',ascending=False).iloc[:1,:8].round(6).to_string(index=False))
print(r.query("head=='coverage0.25' and atlas in [.2,.32,.44]").round(6).to_string(index=False))
print('pass' ,len(r.query('low>0 and worst>0 and check>0')))
