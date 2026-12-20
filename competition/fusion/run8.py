import os,time,sys,subprocess,json,tempfile
import numpy as np,pandas as pd
from scipy.special import softmax
from top8 import sparse,variants
from dp_fusion import post
from pathlib import Path

def fuse(z,current,groups,idx,ll,heads,mode):
    names=heads['names']
    top=np.argsort(-z,axis=1)[:,:8]
    x=sparse(top[idx],ll)
    fused=z.copy()
    fused[idx]=variants(z[idx],x,heads['heads'],names)[mode]
    p=softmax(fused,axis=1)
    for g in np.unique(groups):
        j=np.flatnonzero(groups==g)
        if 2<=len(j)<=18:
            p[j]=.5*p[j]+.5*post((fused[j]-fused[j].max(1,keepdims=True)).clip(-30)*.65)
    pred=p.argmax(1)
    protected=np.array([s.startswith(('glm-','gpt-')) for s in names])
    freeze=(current!=z.argmax(1))|protected[current]|protected[pred]|~np.isin(np.arange(len(current)),idx)
    pred[freeze]=current[freeze]
    return pred

def run8(base,frame,z,current,groups,heads,stop,preview,mode):
    start=time.time()
    with tempfile.TemporaryDirectory(dir='/kaggle/temp') as root:
        jobs=[]
        order=np.argsort(-z,axis=1)
        gap=z[np.arange(len(z)),order[:,0]]-z[np.arange(len(z)),order[:,1]]
        for gpu in range(2):
            idx=gap.argsort()[gpu::2]
            src=root+'/in%d.npz'%gpu
            dest=root+'/out%d.npz'%gpu
            np.savez(src,idx=idx,top=order[idx,:8],names=np.array(heads['names']),texts=frame.text.fillna('').to_numpy(dtype=str)[idx])
            jobs.append((subprocess.Popen([sys.executable,'reader8.py',str(base),src,dest,str(stop-50)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')),dest))
        results=[]
        try:
            for proc,dest in jobs:
                assert proc.wait(timeout=max(1,stop-time.time()))==0
                with np.load(dest,allow_pickle=False) as d:results.append((d['idx'],d['ll']))
        finally:
            for proc,_ in jobs:
                if proc.poll() is None:proc.kill();proc.wait()
        idx=np.concatenate([v[0] for v in results])
        ll=np.vstack([v[1] for v in results])
        assert len(np.unique(idx))==len(idx) and ll.shape==(len(idx),8)
        if preview:assert len(idx)==len(frame) and np.std(ll,axis=1).min()>0
        if not len(idx):return current
        pred=fuse(z,current,groups,idx,ll,heads,mode)
        print('TOP8_RESULT',mode,len(idx),len(z),int((current!=pred).sum()),'wall',round(time.time()-start,2),flush=True)
        return pred
