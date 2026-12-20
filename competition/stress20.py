from kernels import *
d=Path('fusion/spec20')
s=pd.read_csv(d/'bag_scores.csv')
for key in ['best_100_35','mined_20_60']:
 j=list(s.columns[4:]).index(key)
 tab=pd.read_csv(d/'bag_pairs.csv',index_col=0)
 print(key,s.groupby('seed')[key].mean().to_dict(),s.groupby('scene')[key].mean().round(6).to_dict(),tab[key].round(6).tolist())
 delta=np.zeros(150)
 for p in d.glob('bag18*/check*.npz'):
  with np.load(p) as z:
   ix=z['ix'];t=y[ix]
   w=1/(18*np.bincount(t)[t]*70*(1 if p.stem.endswith('full') else 3))
   delta+=np.bincount(pd.factorize(G)[0][ix],weights=w*((z['pred'][j]==t).astype(float)-(z['ref']==t)),minlength=150)
 assert np.isclose(delta.sum(),s[key].mean())
 print('positive negative trim3',sum(delta>1e-10),sum(delta< -1e-10),np.sort(delta)[:-3].sum())
 pd.DataFrame(dict(prompt=pd.unique(G),gain=delta)).to_csv(d/(key+'.csv'),index=False)
