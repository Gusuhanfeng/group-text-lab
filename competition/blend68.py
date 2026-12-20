import numpy as np
def blend68(z,base,strong,labels,lengths,kind,a,b):
    top=np.asarray(labels)[np.argmax(z,1)]
    if kind=='V9':
        return z+a*(base-z)
    if kind=='V10':
        w=np.where(np.char.startswith(top.astype(str),'gemini-'),a,np.where(np.char.startswith(top.astype(str),'claude-'),b,1.))
    elif kind=='V11':
        lo,hi=np.quantile(lengths,[.2,.8])
        w=a+(b-a)*np.clip((np.asarray(lengths)-lo)/max(1,hi-lo),0,1)
    else: raise ValueError(kind)
    return z+w[:,None]*(strong-z)
