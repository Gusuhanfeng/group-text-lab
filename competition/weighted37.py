import numpy as np
from scipy.special import softmax

def weighted37(z,g,emb,tf,baseline,block=256):
    z=np.asarray(z,dtype=float)
    assert emb.shape[0]==len(g)==len(z)==tf.shape[0] and np.isfinite(emb).all()
    out=baseline.copy()
    term=np.log1p(-softmax(z/1.2,axis=1).clip(0,.9999))
    idx,count=np.unique(g,return_inverse=True,return_counts=True)[1:]
    eligible=(softmax(z,axis=1).max(1)<=.65)&(count[idx]<=18)
    for part in range(0,len(z),block):
        ids=np.flatnonzero(eligible[part:part+block])+part
        if not len(ids):continue
        sim=emb[ids]@emb.T
        lex=(tf[ids]@tf.T).toarray()
        same=g[ids,None]==g[None,:]
        near=(sim>.74)&(lex>.12)&~same
        same[np.arange(len(ids)),ids]=False
        weight=np.clip((sim-.50)/.24,0,1)*(same+near*np.clip(lex/.22,0,1))
        out[ids]=z[ids]+1.8*np.maximum(-4.,.65*(weight@term)+.35*(same@term))
    assert np.isfinite(out).all()
    return out
