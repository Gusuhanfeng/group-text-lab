from prep21 import *
d=Path('fusion/local25')
ext=dict(load(d/'ext.npz'))
ext=np.mean([norm(ext[k+'all']) for k in ['word','char','shape']],0)
def one(key):
 a,b=foldlist18[key]
 with load(F/f'{key}.npz') as z:
  assert np.array_equal(z['ix'],b)
  raw=.65*(q[b]+.5*z['atlas']+.25*z['deb'])
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 with load(d/f'tok{seed}_{key}.npz') as z:tok=norm(z['tok12.0_0.35'])
 for f in d.glob(f'stress{seed}_{key}_*.npz'):
  with load(f) as z:ix,g,ref,p,ot=[z[k] for k in ['ix','g','ref','p','pred']]
  ib=loc[ix];assert (ib>=0).all()
  u=p.argmax(1);out={};changes=[]
  groups=[np.flatnonzero(g==h) for h in np.unique(g)]
  for k,signal in [('ext15',.15*ext[ix]),('ext35',.35*ext[ix]),('exttok',.2*ext[ix]+.06*tok[ib])]:
   score=raw[ib]+signal
   h=log_softmax(score,axis=1)
   for m in groups:
    if 2<=len(m)<=18:h[m]=np.log(post(score[m]).clip(1e-25))
   pred=h.argmax(1);pred[u!=ref]=ref[u!=ref]
   out[k]=pred
   margin=h[np.arange(len(ix)),pred]-h[np.arange(len(ix)),ref]
   keep=np.argsort(-margin)[:int(.02*len(ix))]
   r=ref.copy();r[keep]=pred[keep]
   out[k+'cap']=r
   r2=r.copy();r2[ot!=ref]=ot[ot!=ref]
   out[k+'ot']=r2
  out['ot']=ot
  np.savez(d/('early_'+f.name),ix=ix,ref=ref,pred=np.stack(list(out.values())),cols=list(out),count=np.zeros(len(out)))
with ThreadPoolExecutor(4) as pool:list(pool.map(one,map(str,range(5))))
