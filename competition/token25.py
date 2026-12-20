from kernels import *
from scipy.sparse import csr_matrix
d=Path('fusion/local25');vec=np.empty((N,7168),np.float32)
obs=[];top=[];lp=[];ids=[];pos=[]
for f in sorted(d.glob('q*.npz')):
 with np.load(f) as z:
  vec[z['ix']]=z['vec'];obs.append(z['obs']);top.append(z['top']);lp.append(z['lp'])
  ids.extend(np.repeat(z['ix'],z['ln']));pos.extend(np.concatenate([np.arange(n)/n for n in z['ln']]))
obs=np.concatenate(obs);top=np.vstack(top);lp=np.vstack(lp);ids=np.array(ids);pos=np.array(pos)
assert len(set(ids))==N and np.isfinite(vec).all() and np.isfinite(lp).all()
print(len(obs))
np.save(d/'vec.npy',vec)
probs=np.exp(lp[:,1:]);row=np.arange(len(ids))
def mat(i,t,x):return csr_matrix((x,(i,t)),shape=(N,152064),dtype='f')
O=mat(ids,obs,np.ones(len(ids)));E=mat(np.repeat(ids,12),top.ravel(),probs.ravel())
u=np.c_[lp[:,0],lp[:,1],lp[:,0]-lp[:,1],(top[:,0]==obs),probs.sum(1),-(probs*lp[:,1:]).sum(1)]
stat=[]
for i in range(N):
 m=ids==i;v=u[m];r=pos[m]
 stat.append(np.concatenate([np.r_[p.mean(0),p.std(0),np.percentile(p,[10,50,90],axis=0).ravel()] for p in [v,v[r<.25],v[(r>=.25)&(r<.75)],v[r>=.75]]]))
np.save(d/'stat.npy',np.array(stat))
for seed in [18031,18079]:
 for f in Path('fusion/nested18',str(seed)).glob('[0-4]*.npz'):
  with np.load(f) as z:a,b=z['train'],z['ix']
  mask=np.isin(ids,b);ix=ids[mask];out={}
  # Source-conditioned exponential tilt of a frozen next-token distribution.
  cnt=O[a].T@Y[a];exp=E[a].T@Y[a]
  for smooth in [1.,12.]:
   bias=np.log((cnt+smooth)/(exp+smooth));bias-=bias.mean(1,keepdims=True)
   bias=bias.clip(-1.8,1.8).astype('f')
   A=bias[obs[mask]]
   den=np.ones_like(A)
   for k in range(12):den+=probs[mask,k,None]*np.expm1(bias[top[mask,k]])
   score=A-np.log(den.clip(.01))
   for clip in [.35,1.8]:
    h=np.stack([np.bincount(ix,weights=s.clip(-clip,clip),minlength=N)[b] for s in score.T],1)
    out[f'tok{smooth}_{clip}']=h/np.sqrt(np.bincount(ix,minlength=N)[b,None])
  np.savez(d/f'tok{seed}_{f.stem}.npz',ix=b,**out)
 print(seed)
