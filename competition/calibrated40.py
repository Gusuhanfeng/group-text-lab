import numpy as np
from scipy.special import softmax,expit

def calibrated40(z,emb,tf,baseline,coef,bias,block=128,odds=1.0):
    z=np.asarray(z,dtype=float)
    assert z.shape==baseline.shape==(len(emb),18) and tf.shape[0]==len(z)
    assert np.isfinite(z).all() and odds>0 and block>0
    out=z.copy()
    p=softmax(z/.9,axis=1)
    for i in range(0,len(z),block):
        cs=emb[i:i+block]@emb.T
        u,v=np.where(cs>.45)
        ok=(i+u)!=v
        u,v=u[ok],v[ok]
        if not len(u):continue
        a=cs[u,v].astype(float)
        b=(tf[i:i+block]@tf.T).toarray()[u,v].astype(float)
        logit=bias+np.log(odds)+coef[0]*a+coef[1]*b+coef[2]*a*b+coef[3]*a*a+coef[4]*np.sqrt(np.maximum(b,0))
        trust=expit(logit)
        total=np.zeros((len(cs),18))
        for j in range(0,len(u),32768):
            sl=slice(j,j+32768)
            np.add.at(total,u[sl],np.log1p(-(trust[sl,None]*p[v[sl]]).clip(0,.9999)))
        out[i:i+block]+=.65*np.maximum(total*1.7,-6)
    out+=.35*(baseline-z)
    assert np.isfinite(out).all()
    return out
