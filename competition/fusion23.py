import numpy as np
from scipy.special import softmax
def adjust(z,g,deb,dp):
    if z.shape!=deb.shape or z.shape!=(len(g),18) or not np.isfinite(z).all() or not np.isfinite(deb).all(): raise ValueError('scores')
    freq=softmax(z,axis=1).mean(0)
    odds=np.clip(.87*freq/np.quantile(freq,.85),.05,.93)
    inc=.55*np.log(odds/(1-odds))
    active=freq.std()/freq.mean()>.25
    dep=(deb-deb.mean(1,keepdims=True))/deb.std(1,keepdims=True).clip(1e-7)
    shift=np.zeros_like(z,dtype=float)
    cal=z.astype(float).copy()
    for group in np.unique(g):
        m=np.flatnonzero(g==group)
        if 2<=len(m)<=14:
            shift[m]=(dep[m]-dep[m].sum(0))/(len(m)-1)
        if active and 3<=len(m)<18:
            # Keep the original posterior. Transfer only the change from the prior.
            h=z[m]
            cal[m]+=np.log(dp(h+inc).clip(1e-15))-np.log(dp(h).clip(1e-15))-.55*np.log((freq*18).clip(1e-12))
    if not np.isfinite(cal).all(): raise ValueError('prior')
    return cal,shift,bool(active)

def revise(z,g,deb,rows,pairs,gap,votes,current,ref,locked,dp):
    cal,shift,active=adjust(z,g,deb,dp)
    a,b=pairs.T
    if len(np.unique(rows))!=len(rows) or locked[rows].any() or not np.array_equal(current[rows],a):raise ValueError('protected')
    if not np.allclose(z[rows,a]-z[rows,b],gap):raise ValueError('margin mismatch')
    if not np.isfinite(votes).all():raise ValueError('votes')
    newgap=cal[rows,a]-cal[rows,b]
    same=np.all(np.sort(np.argsort(-cal[rows],axis=1)[:,:2],axis=1)==np.sort(pairs,axis=1),axis=1)
    weight=.44-.14*np.clip((abs(newgap)-.25)/1.25,0,1)
    preserved=ref[rows]==np.where(.44*votes>gap,b,a)
    replace=weight*votes>newgap
    rescue=(~replace)&(newgap>=0)&(newgap<.4)&(.2*(shift[rows,b]-shift[rows,a])>newgap)
    ok=same&preserved
    ans=ref.copy()
    ans[rows[ok]]=np.where(replace|rescue,b,a)[ok]
    if not np.array_equal(ans[locked],ref[locked]):raise ValueError('locked')
    return ans,dict(prior=active,eligible=int(ok.sum()),changed=int((ref!=ans).sum()),rescues=int((rescue&ok).sum()))

def finalize(output,frame,labels,logits,current,locked,keep_kimi,captured,validate):
    from pathlib import Path
    import os
    from prompt_dp import distinct_marginals
    z=__import__('duel_apply').fuse_pair(frame,labels,logits,current,locked,keep_kimi)
    with np.load('/kaggle/temp/fusion23.npz',allow_pickle=False) as data:
        if data['ids'].tolist()!=frame.id.tolist():raise ValueError('id mismatch')
        names=data['labels'].tolist()
        if sorted(names)!=sorted(labels):raise ValueError('label mismatch')
        deb=data['deb'][:,[names.index(s) for s in labels]]
        g=data['groups']
    baseline=validate(output)
    ref=np.array([labels.index(s) for s in baseline.model])
    rows,pairs,gap,_,_,votes=captured
    ans,stats=revise(z,g,deb,rows,pairs,gap,votes,current,ref,locked,distinct_marginals)
    if stats['changed']>len(frame)*.02:raise ValueError('change cap')
    if stats['changed']:
        trial=baseline.copy()
        trial['model']=np.asarray(labels)[ans]
        tmp=Path(output).with_name('.fusion23.parquet')
        trial.to_parquet(tmp,index=False)
        check=validate(tmp)
        if check.id.tolist()!=frame.id.tolist() or check.model.tolist()!=trial.model.tolist():raise ValueError('roundtrip')
        os.replace(tmp,output)
    return stats
