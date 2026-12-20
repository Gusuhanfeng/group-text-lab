from prep21 import *
d=Path('fusion/local25')
ext=dict(load(d/'ext.npz'))
stack=np.stack([norm(ext[k+'all']) for k in ['word','char','shape']])

from ot24 import correct
d=Path('fusion/local26')
old=stack.mean(0)
big=np.mean([norm(v) for v in dict(load(d/'largepred.npz')).values()],0)
assert len(load(d/'largepred.npz').files)==3
mix=(old+big)/2
signals={'old35':.35*old,'wide35':.35*big,'wide60':.60*big,'mix35':.35*mix,'mix60':.60*mix}
for k in ['cold4','warm0','warm2','warm4']:
 arr=np.zeros_like(q)
 for j in range(5):
  with load(d/f'lora{seed}_{j}.npz') as r:
   assert np.array_equal(r['ix'],foldlist18[str(j)][1])
   arr[r['ix']]=r[k]
 print(k,ba(y,arr.argmax(1)))
 signals[k]=.35*mix+.12*norm(arr)
labels=[]
for k in signals:labels.extend([k,k+'OT',k+'Delta'])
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
   ot=correct(score,g,h,pred,(u!=ref))
   preds.append(ot)
   if k=='old35':
    base2=log_softmax(p,axis=1)
    for m in groups:
     if 2<=len(m)<=18:base2[m]=np.log(post(p[m]).clip(1e-25))
   more=p+signal[ix];delta=log_softmax(more,axis=1)
   for m in groups:
    if 2<=len(m)<=18:delta[m]=np.log(post(more[m]).clip(1e-25))
   r=(p+delta-base2).argmax(1);r[u!=ref]=ref[u!=ref];preds.append(r)
  t=y[ix];w=1/(18*np.bincount(t)[t])
  rows.append([f.stem.split('_')[-1],*((np.array(preds)==t).astype(float)-(ref==t))@w])
  np.savez(out/('check_'+f.name),ix=ix,ref=ref,pred=preds)
 return pd.DataFrame(rows,columns=['scene']+labels).groupby('scene').mean().assign(fold=int(key))
with ThreadPoolExecutor(5) as pool:pd.concat(pool.map(one,map(str,range(5)))).to_csv(out/'outer.csv')
