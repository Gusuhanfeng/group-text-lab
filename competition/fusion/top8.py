import numpy as np
from scipy.special import softmax

def sparse(top,ll,k=18):
    assert top.shape==ll.shape and np.isfinite(ll).all()
    x=np.zeros((len(ll),k))
    np.put_along_axis(x,top,ll-ll.mean(1,keepdims=True),axis=1)
    return x

def apply_head(x,h):
    return (x-np.array(h[0]))/np.array(h[1])@np.array(h[2]).T+np.array(h[3])

def variants(z,x,h,names):
    v=apply_head(x,h['main'])
    margin=-np.diff(np.sort(-z,axis=1)[:,:2],axis=1)
    weight=.5*np.clip(1.25+margin/3,.2,1.)
    gem=[i for i,s in enumerate(names) if s in ('gemini-3.7-flash','gemini-3.8-flash')]
    delta=np.zeros_like(z)
    eligible=np.isin(np.argsort(-z,axis=1)[:,:2],gem).all(1)
    vote=apply_head(x,h['gem']).ravel().clip(-3,3)*eligible
    delta[:,gem[1]]=.2*vote
    delta[:,gem[0]]=-.2*vote
    return dict(base=z,fixed=z+.5*v,adaptive=z+weight*v,gemini=z+delta,joint=z+weight*v+delta)
