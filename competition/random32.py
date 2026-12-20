from fit28 import *
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
sem=load('fusion/nested18/semantic.npy')

O=Path('fusion/local29')
def scale(z,goal):
 a,b=.01,100
 for _ in range(24):
  c=(a*b)**.5;u=log_softmax(z*c,1)
  if -(np.exp(u)*u).sum(1).mean()>goal:a=c
  else:b=c
 return c
def run(job):
 seed,k=job
 with load(O/f'pb{seed}_{k}.npz') as z:heads=dict(z)
 b=heads.pop('ix');lp=heads.pop('lp')
 with load(A/f'fold{seed}_{k}.npz') as z:assert np.array_equal(b,z['b']);votes=z['votes'];svc=z['svc']
 with load(D/f'heads{seed}_{k}.npz') as z:old=z['likelihood0.001'];heads['old']=old[:,10]-old[:,9]
 loc=np.full(N,-1);loc[b]=np.arange(len(b));rows=[];parts=[];sc=[]
 with load(f'fusion/nested18/{seed}/{k}.npz') as z:
  assert np.array_equal(b,z['ix'])
  train=z["train"];assert not set(G[train])&set(G[b])
  raw=.65*(q[b]+.5*z['atlas']+.25*z['deb'])
 rng=np.random.default_rng(seed*4711+k)
 for rep in range(24):
  size=[.42,.55,.65,.75,.35,.38,.45,.50][rep%8]
  m=rng.choice(len(b),round(len(b)*size),replace=False)
  assert len(np.unique(y[b[m]]))==18
  rng.shuffle(m);ix=b[m];t=y[ix];w=1/(18*np.bincount(t)[t])
  T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
  dist=1-.55*(T@T.T).toarray()-.45*sem[np.ix_(ix,ix)]
  g=fcluster(linkage(squareform(dist.clip(0,2),checks=False),method='average'),.72,criterion='distance')
  p=log_softmax(raw[m],1)
  for u in np.unique(g):
   sel=np.where(g==u)[0]
   if 2<=len(sel)<=18:p[sel]=np.log(post(raw[m][sel]).clip(1e-20))
  j=np.arange(len(ix));z=.6*(p+.25*svc[m])+.4*native[ix]
  P=softmax(z,1);target=.65*P.mean(0)+.35*(np.bincount(y[train])+1)/(len(train)+18)
  Q=P.copy()
  for _ in range(100):
   Q*=target/Q.mean(0);Q/=Q.sum(1,keepdims=True)
   if abs(Q.mean(0)-target).max()<1e-7:break
  z=.7*np.log(P+1e-12)+.3*np.log(Q+1e-12)
  rank=np.argsort(np.argsort(-softmax(z,1)[:,9:11].sum(1)))/len(t)
  gl=lp[m];other=np.delete(gl,[9,10],axis=1)
  odds=np.zeros_like(gl);odds[:,9:11]=gl[:,9:11]-logsumexp(other,1)[:,None]+np.log(16)
  full=1.5*gl/scale(z,.56923044);marg=1.2*odds/scale(z,.90)
  def mix(alpha,coverage=.40):
   h=(alpha+.1*np.clip((rank-.3)/.1,0,1))[:,None]
   return z+(rank<coverage)[:,None]*((1-h)*full+h*marg)

  mass=softmax(z,1)[:,9:11].sum(1).mean()
  for mode,cov in enumerate([.40,np.clip(.25+2*(mass-1/9),.15,.50)]):
   base=mix(.55,cov)
   groups=np.eye(g.max()+1)[g]
   size=groups.sum(0)[g]
   for temp in [1.]:
    prob=softmax(base/temp,1)
    pressure=np.log1p(-prob.clip(0,.9999))
    adj=(groups@(groups.T@pressure)-pressure)*(size<=18)[:,None]
    for strength in [0,1.]:

     z1=base+strength*np.maximum(adj,-4.)
     cid=mode*20000+(0 if not strength else round(temp*10)*1000+round(strength*100))
     a,c=np.argsort(-z1,axis=1)[:,:2].T
     gap=z1[j,a]-z1[j,c]
     valid=(gap<1.75)&~skip[a]&~skip[c]
     rows.append(np.column_stack([ix,w,a,c,gap,votes[m,a,c]*valid,valid,np.full(len(ix),rep),np.full(len(ix),cid)]))
 np.save(Path('fusion/local32/random')/f'rows{seed}_{k}.npy',np.concatenate(rows))
 log(seed,k)
T=Path('fusion/local32/random')
with ThreadPoolExecutor(4) as pool:list(pool.map(run,jobs))
