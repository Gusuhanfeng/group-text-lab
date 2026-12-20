from rapid17 import *
from scipy.special import softmax,logsumexp
D=Path('fusion/local27')
labels=np.array([n.split('-')[0] for n in names])
families=[np.where(labels==h)[0] for h in np.unique(labels)]
lock=np.array([n.startswith(('glm-','gpt-','kimi-')) for n in names])
native=load(D/'native.npz')['plain']
assert native.shape==(N,18) and ba(y,native.argmax(1))>.62
wide=np.mean([norm(a) for a in dict(load('fusion/local26/largepred.npz')).values()],0)
def run(job):
 seed,k=job
 with load(D/f'fold{seed}_{k}.npz') as z:b,v,svc=z['b'],z['votes'],z['svc']
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 warm=norm(load(f'fusion/local26/lora{seed}_{k}.npz')['warm4'])
 res=[];allparts=[];hits=[]
 for f in sorted(Path('fusion/local25').glob(f'stress{seed}_{k}_*.npz')):
  with load(f) as z:ix,p=z['ix'],z['p']
  j=np.arange(len(ix));m=loc[ix];d=load(D/(f.stem+'.npy'))
  t=y[ix];w=1/(18*np.bincount(t)[t]);assert np.isclose(w.sum(),1)
  def decide(z):
   P=softmax(z,axis=2);target=.65*P.mean(1)+.35*(np.bincount(y)+1)/(N+18)
   Q=P.copy()
   for it in range(100):
    Q*= (target/Q.mean(1))[:,None,:];Q/=Q.sum(2,keepdims=True)
    if it%5==4 and np.max(abs(target-Q.mean(1)))<1e-7:break
   z=.7*np.log(P+1e-12)+.3*np.log(Q+1e-12)
   i=np.arange(len(z))[:,None];a=z.argmax(2);best=z[i,j,a];z[i,j,a]=-np.inf;c=z.argmax(2);gap=best-z[i,j,c]
   vv=v[m,a,c];vv[(gap>=1.75)|lock[a]|lock[c]]=0
   return np.where(gap<.44*vv,c,a)
  variants={'base':p,'v26':p+d}
  for h,s in [('external',d/.35),('wide',wide[ix]),('lora',warm[m]),('resid',d/.35-.45*svc[m]),('native',native[ix]-p)]:
   for wt in [.1,.22,.35,.55]:
    z=p+wt*s
    if wt!=.35 or h!='external':variants[f'{h}{wt}']=z
    e=z.copy()
    for a in families:e[:,a]+=(logsumexp(p[:,a],1)-logsumexp(z[:,a],1))[:,None]
    assert np.allclose(np.exp(e).sum(1),1,atol=1e-5)
    variants[f'fam{h}{wt}']=e
  rows=[];parts=[];stat=[]
  for style in [0.,.25,.55]:
   z=.6*(np.stack(list(variants.values()))+style*svc[m])+.4*native[ix]
   h=decide(z);acc=h==t;diff=acc.astype(float)-acc[0];rows.extend(acc@w)
   parts.extend([np.bincount(pd.factorize(G)[0][ix],weights=row*w,minlength=150) for row in diff])
   stat.extend(np.stack([(diff>0).sum(1),(diff<0).sum(1),(h!=h[0]).sum(1)],1))
  res.append(rows);allparts.append(parts);hits.append(stat)
 np.savez(D/f'nat{seed}_{k}',scores=res,parts=np.sum(allparts,0),hits=np.sum(hits,0),cols=list(variants))
 log(seed,k)
with ThreadPoolExecutor(4) as pool:list(pool.map(run,itertools.product([18031,18079],range(5))))
