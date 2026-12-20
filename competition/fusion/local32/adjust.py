import numpy as np
from scipy.special import softmax
def adjust(logits, clusters):
    z = np.asarray(logits,dtype=float)
    groups = np.asarray(clusters)
    if z.ndim != 2 or z.shape[1]!=18 or groups.shape!=(len(z),) or not np.isfinite(z).all():
        raise ValueError("expected finite N x 18 scores and N cluster IDs")
    out = z.copy()
    if not len(z): return out
    _,idx,count=np.unique(groups,return_inverse=True,return_counts=True)
    terms=np.log1p(-np.minimum(softmax(z,axis=1),.9999))
    sums=np.zeros((len(count),18))
    np.add.at(sums,idx,terms)
    valid=(count[idx]>1)&(count[idx]<=18)
    out[valid]+=np.maximum(sums[idx[valid]]-terms[valid],-4.)
    return out
if __name__=='__main__':
    z=np.random.default_rng(32).normal(size=(43,18))
    g=np.repeat(np.arange(5),[1,2,3,18,19])
    m=np.eye(5)[g];p=np.log1p(-softmax(z,1).clip(0,.9999))
    assert np.allclose(adjust(z,g),z+np.maximum((m@(m.T@p)-p)*(m.sum(0)[g]<=18)[:,None],-4))
    assert adjust(z[:0],g[:0]).shape==(0,18)
    try:adjust(z,g[:2])
    except ValueError:pass
    else:raise AssertionError()
    print("OK")
