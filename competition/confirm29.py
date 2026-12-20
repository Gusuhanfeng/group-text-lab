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
  raw=.65*(q[b]+.5*z['atlas']+.25*z['deb'])
 rng=np.random.default_rng(seed*83+k)
 for rep in range(24):
  scene=['even','uneven','few_glm','many_glm'][rep%4]
  rates=rng.uniform(.18,1,18)
  if scene=='even':rates[:]=.55
  if scene=='few_glm':rates[9:11]=.15
  if scene=='many_glm':rates[9:11]=1.
  m=np.concatenate([rng.choice(np.where(y[b]==i)[0],round(29*rates[i]),replace=False) for i in range(18)])
  rng.shuffle(m);ix=b[m];t=y[ix];w=1/(18*np.bincount(t)[t])
  T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
  dist=1-.55*(T@T.T).toarray()-.45*sem[np.ix_(ix,ix)]
  g=fcluster(linkage(squareform(dist.clip(0,2),checks=False),method='average'),.72,criterion='distance')
  p=log_softmax(raw[m],1)
  for u in np.unique(g):
   sel=np.where(g==u)[0]
   if 2<=len(sel)<=18:p[sel]=np.log(post(raw[m][sel]).clip(1e-20))
  j=np.arange(len(ix));z=.6*(p+.25*svc[m])+.4*native[ix]
  P=softmax(z,1);target=.65*P.mean(0)+.35*(np.bincount(y)+1)/(N+18)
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
  base=mix(.55);variants={'base':base,'noPB':z}
  for cov in [.20,.25,.30,.35]:
   variants['coverage'+str(cov)]=mix(.55,cov)
  for alpha in [.45,.65]:
   variants['alpha'+str(alpha)]=mix(alpha)
  ab=np.sort(np.argsort(-base,1)[:,:2],1);eligible=(ab[:,0]==9)&(ab[:,1]==10)
  for key in ['old','prefix0.01']:
   h=heads[key]
   for wt in [.25,.7]:
    x=base.copy();u=base[:,9:11];gap=u[:,1]-u[:,0]
    move=np.clip(wt*(h[m]-gap),-1,1)*eligible
    y2=u+np.c_[-move/2,move/2];x[:,9:11]=y2+(logsumexp(u,1)-logsumexp(y2,1))[:,None]
    variants[key+'_'+str(wt)]=x
  Z=np.stack(list(variants.values()));i=np.arange(len(Z))[:,None]
  a=Z.argmax(2);gap=Z[i,j,a];Z[i,j,a]=-np.inf;c=Z.argmax(2);gap-=Z[i,j,c]
  vote=votes[m,a,c];vote[(gap>=1.75)|skip[a]|skip[c]]=0
  weights=[.44,.20,.24,.28,.30,.32,.34,.36,.38,.40,.42,.46,.50,.55]
  r=np.concatenate([np.where(gap<wt*vote,c,a) for wt in weights])
  acc=r==t;diff=acc.astype(float)-acc[0]
  rows.append(acc@w);sc.append(scene)
  codes=pd.factorize(G)[0][ix];uni,inv=np.unique(codes,return_inverse=True)
  p0=np.zeros((len(r),150));p0[:,uni]=(diff*w)@np.eye(len(uni))[inv];parts.append(p0)
 np.savez(O/f'fresh{seed}_{k}',scores=rows,parts=np.sum(parts,0),scene=sc,cols=list(variants),atlas=weights)
 log(seed,k,len(r))
with ThreadPoolExecutor(4) as pool:list(pool.map(run,jobs))
