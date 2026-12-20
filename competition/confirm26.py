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

signals={'old15':old*.15,'old35':old*.35,'old60':old*.6,'mix35':mix*.35}
out=d/('confirm'+str(seed));out.mkdir(exist_ok=True)
def one(key):
 a,b=foldlist18[key]
 for f in Path('fusion/local25').glob(f'stress{seed}_{key}_*.npz'):
  with load(f) as z:ix,g,p,ref=z['ix'],z['g'],z['p'],z['ref']
  assert np.isin(ix,b).all()
  u=p.argmax(1);preds=[]
  groups=[np.flatnonzero(g==h) for h in np.unique(g)]
  def grouped(s):
   h=log_softmax(s,axis=1)
   for m in groups:
    if 2<=len(m)<=18:h[m]=np.log(post(s[m]).clip(1e-25))
   return h
  h0=grouped(p)
  for k,signal in signals.items():
   h=p+grouped(p+signal[ix])-h0
   r=h.argmax(1);r[u!=ref]=ref[u!=ref];preds.append(r)
  np.savez(out/('new_'+f.name),ix=ix,ref=ref,pred=preds,cols=list(signals),count=np.zeros(len(preds)))
with ThreadPoolExecutor(3) as pool:list(pool.map(one,map(str,range(5))))
