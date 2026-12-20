from prep21 import *
d=Path('fusion/local25')
ext=dict(load(d/'ext.npz'))
stack=np.stack([norm(ext[k+'all']) for k in ['word','char','shape']])
signals={'base':np.zeros_like(stack[0]),'w35':.35*stack.mean(0),'w60':.60*stack.mean(0),'w90':.90*stack.mean(0),'w120':1.2*stack.mean(0),'word60':.6*stack[0],'pool60':.2*sum(norm(ext[k+'both']) for k in ['word','char','shape'])}
out=d/('grid'+str(seed));out.mkdir(exist_ok=True)
def one(key):
 a,b=foldlist18[key]
 with load(F/f'{key}.npz') as z:
  assert np.array_equal(z['ix'],b)
  raw=.65*(q[b]+.5*z['atlas']+.25*z['deb'])
 loc=np.full(N,-1);loc[b]=np.arange(len(b));rows=[]
 for f in sorted(root21.glob(key+'_*.npz')):
  with load(f) as z:ix,g,p=z['ix'],z['g'],z['p']
  with load(Path('fusion/v23')/f'{seed}_{f.name}') as z:
   assert np.array_equal(ix,z['ix'])
   ref=z['ans'] if z['ok'] else z['ref']
  ib=loc[ix];assert (ib>=0).all()
  u=p.argmax(1);preds=[]
  groups=[np.flatnonzero(g==h) for h in np.unique(g)]
  for k,signal in signals.items():
   score=raw[ib]+signal[ix]
   h=log_softmax(score,axis=1)
   for m in groups:
    if 2<=len(m)<=18:h[m]=np.log(post(score[m]).clip(1e-25))
   if k=='base':assert np.allclose(p,h)
   pred=h.argmax(1);pred[u!=ref]=ref[u!=ref];preds.append(pred)
  t=y[ix];w=1/(18*np.bincount(t)[t])
  rows.append([f.stem.split('_')[-1],*((np.array(preds)==t).astype(float)-(ref==t))@w])
  np.savez(out/('check_'+f.name),ix=ix,ref=ref,pred=preds)
 return pd.DataFrame(rows,columns=['scene']+list(signals)).groupby('scene').mean().assign(fold=int(key))
with ThreadPoolExecutor(5) as pool:pd.concat(pool.map(one,map(str,range(5)))).to_csv(out/'outer.csv')
