import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

def calibrate(ll,y):
    if not np.isfinite(ll).all(): raise ValueError('invalid calibration')
    k=ll.shape[1]
    scale=np.zeros((k,k)); offset=scale.copy()
    for i in range(k):
        for j in range(i):
            m=(y==i)|(y==j)
            x=ll[m,i]-ll[m,j]
            sd=max(x.std(),1e-6)
            clf=LogisticRegression(C=.2,class_weight='balanced').fit((x/sd)[:,None],y[m]==i)
            scale[i,j]=scale[j,i]=max(0,clf.coef_[0,0]/sd)
            offset[i,j]=clf.intercept_[0]; offset[j,i]=-offset[i,j]
    return scale,offset

def review(z,groups,names,current,post):
    n,k=z.shape
    if not np.isfinite(z).all() or len(groups)!=n or k!=18:raise ValueError('scores')
    raw=z.argmax(1)
    fixed=(raw!=current)|np.array([s.startswith(('glm-','gpt-')) for s in names])[current]
    base=softmax(z,axis=1)
    prob=base.copy()
    for g in np.unique(groups):
        ids=np.flatnonzero(groups==g)
        if 6<=len(ids)<=18:
            p=post(np.maximum(z[ids]-z[ids].max(1,keepdims=True),-30)*.65)
            prob[ids]=.5*base[ids]+.5*p
    adjusted=np.log(prob.clip(1e-15))
    fixed |= np.array([s.startswith(('glm-','gpt-')) for s in names])[adjusted.argmax(1)]
    adjusted[fixed]=z[fixed]
    return adjusted,fixed

def pairs(z,fixed,names,groups=None):
    top=np.argsort(-z,axis=1)[:,:2]
    gap=-np.diff(np.take_along_axis(z,top,axis=1),axis=1).ravel()
    avoid=np.array([s.startswith(('glm-','gpt-')) for s in names])[top].any(1)
    if groups is not None:
        _,ix,n=np.unique(groups,return_inverse=True,return_counts=True)
        avoid |= n[ix]>=15
    r=np.where((gap<1)&~fixed&~avoid)[0]
    return r[np.argsort(gap[r])],top

def choose(z,current,fixed,r,top,ll,params):
    output=np.where(fixed,current,z.argmax(1))
    if len(r):
        if ll.shape!=(len(r),2) or not np.isfinite(ll).all():raise ValueError('LL')
        a,b=top[r].T
        w,c=params
        vote=np.clip(w[b,a]*(ll[:,1]-ll[:,0])+c[b,a],-3,3)
        output[r]=np.where(.3*vote>z[r,a]-z[r,b],b,a)
    return output
