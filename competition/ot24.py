import numpy as np
from scipy.special import softmax
def correct(raw,g,p,ref,locked):
 n=len(ref)
 if raw.shape!=p.shape or p.shape!=(n,18) or not np.isfinite(raw).all() or not np.isfinite(p).all():raise ValueError('invalid scores')
 out=ref.copy()
 for l in np.unique(g):
  m=np.flatnonzero(g==l)
  if not 2<=len(m)<=14:continue
  z=np.ones((18,18))
  z[:len(m)]=softmax(.6*raw[m],1)
  for _ in range(25):
   z/=z.sum(1,keepdims=True);z/=z.sum(0,keepdims=True)
  h=np.log(z[:len(m)].clip(1e-25))/.6-raw[m]
  u,v=np.argsort(-p[m],axis=1)[:,:2].T
  j=np.arange(len(m));gap=p[m,u]-p[m,v]
  ok=(~locked[m])&(gap<.75)&(ref[m]==u)&(.4*(h[j,v]-h[j,u])>gap)
  out[m[ok]]=v[ok]
 assert np.array_equal(out[locked],ref[locked])
 return out if (out!=ref).sum()<=.02*n else ref.copy()
