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

def correct33(frame,labels,z,current,locked,cache,allow):
    with np.load(cache,allow_pickle=False) as d:
        assert d["ids"].tolist()==frame.id.tolist() and frame.id.is_unique
        g=d["groups"]
    h=adjust(z,g)
    protected=np.array([x.startswith(("glm-","gpt-","kimi-")) for x in labels])
    first=z.argmax(1);new=h.argmax(1)
    use=~locked & (first==current) & ~protected[first] & ~protected[new]
    for i in np.flatnonzero(use & (first!=new)):
        if not allow(labels[new[i]],frame.text.iloc[i]):use[i]=False
    result=np.where(use[:,None],h,z)
    pred=np.where(use,new,current)
    assert np.array_equal(pred[locked],current[locked]) and np.isfinite(result).all()
    print("JOINT33",len(g),len(np.unique(g)),int(use.sum()),int((pred!=current).sum()),flush=True)
    return result,pred
