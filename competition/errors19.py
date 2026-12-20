from kernels import *
d=Path('fusion/research19')
rows=[]
for seed in (18031,18079):
 for f in (Path('fusion/nested18')/str(seed)).glob('outer_*_*_*.npz'):
  _,fold,rep,scene=f.stem.split('_')
  with np.load(f) as r:
   ix=r['ix'];t=y[ix];pred=r['pred'][0]
  w=1/(18*np.bincount(t)[t]*70*(1 if scene=='full' else 3))
  for i in np.flatnonzero(pred!=t):
   a,b=sorted([enc.classes_[t[i]],enc.classes_[pred[i]]])
   rows.append([a,b,w[i],G[ix[i]]])
a=pd.DataFrame(rows,columns=['a','b','loss','prompt'])
assert np.isclose(a.loss.sum(),1-.7442816413889574)
p=a.groupby(['a','b']).agg(loss=('loss','sum'),prompts=('prompt','nunique')).sort_values('loss',ascending=False)
print(p.head(8).to_string())
p.to_csv(d/'confusions.csv')
