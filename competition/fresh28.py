from fit28 import *
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
sem=load('fusion/nested18/semantic.npy')
def matched(z):
 lo,hi=.001,1000.
 for _ in range(29):
  t=(lo*hi)**.5
  lp=log_softmax(z*t,axis=1)
  H=-(np.exp(lp)*lp).sum(1).mean()
  if H>.9:lo=t
  else:hi=t
 assert abs(H-.9)<1e-5
 return center(z)*t
def run(job):
 seed,k=job
 with load(D/f'heads{seed}_{k}.npz') as z:b=z['ix'];special=z['likelihood0.001']
 with load(A/f'fold{seed}_{k}.npz') as z:assert np.array_equal(b,z['b']);votes=z['votes'];svc=z['svc']
 with load(f'fusion/nested18/{seed}/{k}.npz') as z:assert np.array_equal(b,z['ix']);raw=.65*(q[b]+.5*z['atlas']+.25*z['deb'])
 rng=np.random.default_rng(seed*37+k);rows=[];ab=[];parts=[]
 for rep in range(12):
  rates=rng.uniform(.25,1,18) if rep%2 else np.full(18,.55)
  m=np.concatenate([rng.choice(np.where(y[b]==i)[0],round(29*rates[i]),replace=False) for i in range(18)])
  rng.shuffle(m);ix=b[m];t=y[ix];w=1/(18*np.bincount(t)[t])
  T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
  dist=1-.55*(T@T.T).toarray()-.45*sem[np.ix_(ix,ix)]
  g=fcluster(linkage(squareform(dist.clip(0,2),checks=False),method='average'),.72,criterion='distance')
  p=log_softmax(raw[m],1)
  for u in np.unique(g):
   sel=np.where(g==u)[0]
   if 2<=len(sel)<=18:p[sel]=np.log(post(raw[m][sel]).clip(1e-20))
  z=.6*(p+.25*svc[m])+.4*native[ix]
  alt=matched(q[ix]);bonus=.05*(matched(native[ix])-alt)
  delta=special[m]-z
  for a in fs:delta[:,a]-=delta[:,a].mean(1,keepdims=True)
  B=preserve(z,np.clip(.7*delta,-.5,.5))
  orig=np.argsort(-z,1)[:,:2];j=np.arange(len(ix))
  vals={'base':z,'entropy':preserve(z,bonus.clip(-.34657359,.34657359)),'special':B}
  for f in ['glm','gemini','claude','gpt']:
   ok=(fam[orig[:,0]]==f)&(fam[orig[:,1]]==f)
   vals[f]=np.where(ok[:,None],B,z)
  Z=np.stack(list(vals.values()));P=softmax(Z,2);target=.65*P.mean(1)+.35*(np.bincount(y)+1)/(N+18)
  Q=P.copy()
  for _ in range(100):
   Q*=(target/Q.mean(1))[:,None,:];Q/=Q.sum(2,keepdims=True)
   if abs(Q.mean(1)-target).max()<1e-7:break
  Z=.7*np.log(P+1e-12)+.3*np.log(Q+1e-12);i=np.arange(len(Z))[:,None]
  a=Z.argmax(2);gap=Z[i,j,a];Z[i,j,a]=-np.inf;c=Z.argmax(2);gap-=Z[i,j,c]
  vv=votes[m,a,c];vv[(gap>=1.75)|skip[a]|skip[c]]=0
  r=np.concatenate([np.where(gap<wt*vv,c,a) for wt in [.44,.32]])
  acc=r==t;diff=acc.astype(float)-acc[0]
  parts.append(np.stack([np.bincount(pd.factorize(G)[0][ix],weights=u*w,minlength=150) for u in diff]))
  rows.append(acc@w)
  ab.append(pd.DataFrame(dict(id=ix,rep=rep,truth=t,base=r[0],special=r[2],entropy=r[1])))
 pd.concat(ab).to_csv(D/f'pair{seed}_{k}.csv',index=False)
 np.savez(D/f'fresh{seed}_{k}',scores=rows,parts=np.sum(parts,0),names=list(vals))
 log(seed,k)
with ThreadPoolExecutor(4) as pool:list(pool.map(run,jobs))
