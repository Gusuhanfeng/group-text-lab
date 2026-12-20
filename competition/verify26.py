from kernels import *
d=Path('fusion/local25')
rows=[];parts=0;fixed=0;lost=0;skip=0
for f in sorted(Path('fusion/local26').glob('confirm*/new_*.npz')):
 seed,fold,rep,scene=f.stem[10:].split('_')
 with np.load(f) as z:ix,ref,pred,cols,count=[z[k] for k in ['ix','ref','pred','cols','count']]
 with np.load(d/f.name[4:]) as z:assert np.array_equal(z['ref'],ref) and np.array_equal(z['ix'],ix)
 t=y[ix];w=1/(18*np.bincount(t)[t]);assert np.isclose(w.sum(),1)
 gains=((pred==t).astype(float)-(ref==t))*w
 fixed+=(gains>0).sum(1);lost+=(gains<0).sum(1);skip+=count>.02*len(t)
 parts+=np.stack([np.bincount(pd.factorize(G)[0][ix],weights=a,minlength=150) for a in gains])/300
 rows.append(dict(seed=seed,fold=fold,rep=rep,scene=scene,ref=w@(ref==t),**dict(zip(cols,gains.sum(1)))))
a=pd.DataFrame(rows);assert len(a)==300 and not a.duplicated(['seed','fold','rep','scene']).any()
a.to_csv(Path('fusion/local26')/'newdraws.csv',index=False)
b=a.groupby(['seed','fold'])[cols].mean()
assert np.allclose(b.mean(),parts.sum(1))
bs=np.random.default_rng(25).multinomial(150,np.ones(150)/150,10000)@parts.T
s=pd.DataFrame(dict(gain=b.mean(),wins=(b>1e-10).sum(),fixed=fixed,lost=lost,skip=skip,low=np.quantile(bs,.025,0),high=np.quantile(bs,.975,0)))
s.to_csv(Path('fusion/local26')/'newaudit.csv')
print(a.ref.mean(),s.to_string(),a.groupby('seed')[cols].mean().to_string())
