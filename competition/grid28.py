from fit28 import *
def run(job):
 seed,k=job
 with load(D/f'heads{seed}_{k}.npz') as z:h=dict(z);b=h.pop('ix')
 with load(A/f'fold{seed}_{k}.npz') as z:assert np.array_equal(b,z['b']);v=z['votes'];svc=z['svc']
 loc=np.full(N,-1);loc[b]=np.arange(len(b));sc=[];out=[];parts=[];stats=[]
 for f in sorted(Path('fusion/local25').glob(f'stress{seed}_{k}_*.npz')):
  with load(f) as z:ix,p=z['ix'],z['p']
  t=y[ix];w=1/(18*np.bincount(t)[t]);m=loc[ix];assert min(m)>=0
  j=np.arange(len(ix));base=.6*(p+.25*svc[m])+.4*native[ix]
  variants={'base':base}
  for label,c in [('archive',q[ix]),('native',native[ix])]:
   for alpha in [.015,.0325,.05,.08,.12,.18]:
    variants[label+'LP'+str(alpha)]=(1-alpha)*base+alpha*c
    variants[label+'prob'+str(alpha)]=np.log((1-alpha)*softmax(base,1)+alpha*softmax(c,1))
    variants[label+'family'+str(alpha)]=preserve(base,np.clip(alpha*(centered(c)-centered(p)),-.34657,.34657))
  for name,H in h.items():
   d=H[m]-base
   for ids in fs:d[:,ids]-=d[:,ids].mean(1,keepdims=True)
   for alpha in [.05,.1,.18,.3,.5,.7]:
    e=preserve(base,np.clip(alpha*d,-.5,.5))
    variants[name+'family'+str(alpha)]=e
    a,c=np.argsort(-base,axis=1)[:,:2].T
    mask=(fam[a]==fam[c])&(base[j,a]-base[j,c]<.8)&~skip[a]
    variants[name+'close'+str(alpha)]=np.where(mask[:,None],e,base)
  z=np.stack(list(variants.values()));P=softmax(z,2);target=.65*P.mean(1)+.35*(np.bincount(y)+1)/(N+18)
  # Column scaling in log space, constant row offsets do not affect margins.
  u=np.ones_like(target)
  for it in range(100):
   Q=P*u[:,None];Q/=Q.sum(2,keepdims=True);cur=Q.mean(1)
   if np.max(abs(cur-target))<1e-7:break
   u*=target/cur
  z+=.30*np.log(u[:,None]);i=np.arange(len(z))[:,None];a=z.argmax(2);gap=z[i,j,a];z[i,j,a]=-np.inf;c=z.argmax(2);gap-=z[i,j,c]
  vv=v[m,a,c];vv[(gap>=1.75)|skip[a]|skip[c]]=0
  r=np.where(gap[None]<np.array([.32,.40,.44,.48,.56])[:,None,None]*vv,c,a).reshape(-1,len(t))
  acc=r==t;diff=acc.astype(np.int8)-acc[2*len(variants)]
  out.append(acc@w);sc.append(f.stem.split('_')[-1])
  stats.append(np.stack([(diff>0).sum(1),(diff<0).sum(1)],1))
  codes=pd.factorize(G)[0][ix];uni,inv=np.unique(codes,return_inverse=True)
  p0=np.zeros((len(r),150));p0[:,uni]=(diff*w)@np.eye(len(uni))[inv];parts.append(p0)
 assert len(out)==30
 np.savez(D/f'score{seed}_{k}',cols=list(variants),scores=out,scene=sc,parts=np.sum(parts,0),stats=np.sum(stats,0))
 log(seed,k,len(variants)*5)
with ThreadPoolExecutor(4) as pool:list(pool.map(run,jobs))
