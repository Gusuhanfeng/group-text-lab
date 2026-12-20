import numpy as np
def adaptive71(z,strong,labels,g,threshold,amount):
    _,inv,cnt=np.unique(g,return_inverse=True,return_counts=True)
    eligible=np.char.startswith(np.asarray(labels,dtype=str)[z.argmax(1)],'claude-')
    active=eligible & (cnt[inv]>=threshold)
    return np.where(active[:,None],strong+amount*(strong-z),strong)
