from fit28 import *
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
sem=load('fusion/nested18/semantic.npy')

O=Path('fusion/local29')
emb=load('fusion/test22/qwen.npz')
assert np.array_equal(emb['ids'],tr.id)
v=normalize(emb['x'][:,:1024]);sq=v@v.T
allowed=np.ones((N,18),bool)
for i,line in enumerate(X[:N]):
 for j,name in enumerate(names):
  if ' — ' in line and name not in ('claude-opus-4-6','claude-opus-5','glm-5.3','glm-5.3-flash'):allowed[i,j]=False
  if '—' in line and name.startswith('gemini-'):allowed[i,j]=False
  if set('’‘“”')&set(line) and name.startswith(('glm-','claude-')):allowed[i,j]=False
def scale(z,goal):
 a,b=.01,100
 for _ in range(24):
  c=(a*b)**.5;u=log_softmax(z*c,1)
  if -(np.exp(u)*u).sum(1).mean()>goal:a=c
  else:b=c
 return c
from overnight40 import *
R=Path('fusion/local66')
import json
R.mkdir(exist_ok=True)
coef,bias=json.loads(Path('fusion/local43/parameters.json').read_text())
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
odds47=['V6']
def regroup(cos,threshold):
 tree=linkage(squareform(np.clip(1-cos,0,2),checks=False),method='average')
 n=len(cos)
 clusters={i:[i] for i in range(n)}
 g=np.arange(n)
 for j,(a,b,dist,size) in enumerate(tree):
  if dist>1-threshold:break
  if size<=18:
   idx=clusters[int(a)]+clusters[int(b)]
   clusters[n+j]=idx
   g[idx]=n+j
 assert np.unique(g,return_counts=True)[1].max()<=18
 return g
modes=['sparse','medium','dense','mixed','single']
variants=[str(x)+'p'+str(p) for x in [100,40] for p in [0,10,25,50,75,90,95,99]]
counts=[s+'_'+v for s in modes for v in variants]
families=np.unique(fam)
lens64=np.array([min(len(r.ids),512)+1 for r in Tokenizer.from_file("qa/qwen3token.json").encode_batch(X[:N].tolist(),add_special_tokens=False)])
def run(job):
 seed,k=job
 dest=R/f'{seed}_{k}.npz'
 if dest.exists():return
 hpair=heads(seed,k)
 from overnight43 import calibrate
 classifier=calibrate(seed,k,sq)[0]
 coef,bias=classifier.coef_[0],classifier.intercept_[0]
 view=0
 with load(O/f'pb{seed}_{k}.npz') as z:hd=dict(z)
 b=hd.pop('ix');lp=hd.pop('lp')
 with load(A/f'fold{seed}_{k}.npz') as z:assert np.array_equal(b,z['b']);votes=z['votes'];svc=z['svc']
 with load(D/f'heads{seed}_{k}.npz') as z:old=z['likelihood0.001'];hd['old']=old[:,10]-old[:,9]
 loc=np.full(N,-1);loc[b]=np.arange(len(b));rows=[];parts=[];sc=[]
 with load(f'fusion/nested18/{seed}/{k}.npz') as z:
  assert np.array_equal(b,z['ix'])
  train=z["train"];assert not set(G[train])&set(G[b])
  atlas=z['atlas'];deb=z['deb']

 rng=np.random.default_rng(666*seed+k)
 gain=np.zeros((len(counts),1+len(odds47),150))
 mass=np.zeros((len(counts),150))
 audit=np.zeros((len(counts),len(odds47)+1,len(families),4))
 refs={}
 grid=[(0,0,0),(0,0,.44),(1,.65,.44),(1,0,.44)]
 stats=np.zeros((len(counts),len(grid),150,18),dtype=np.int32)
 den=np.zeros((len(counts),150,18),dtype=np.int32)
 lower,upper=np.quantile([len(X[i]) for i in train],[.2,.55])
 assert upper>lower
 for mi,mode in enumerate(modes):
  count="full"
  rng=np.random.default_rng(666*seed+k)
  raw=.65*(q[b]+(.5*atlas if count not in ('no_atlas','q_only') else 0)+(.25*deb if count not in ('no_deb','q_only') else 0))
  for rep in range(16):

   topics=np.unique(G[b])
   sizes={'sparse':rng.integers(1,5,len(topics)),'medium':rng.integers(5,10,len(topics)),'dense':rng.integers(11,18,len(topics)),'mixed':rng.choice([1,2,15,17],len(topics)),'single':np.ones(len(topics),dtype=int)}[mode]
   picks=[]
   for u,size in zip(topics,sizes):
    ix0=np.where(G[b]==u)[0]
    lens=np.log1p([len(X[r]) for r in b[ix0]])
    score=(lens-lens.mean())/(lens.std()+1e-5)
    wt=np.ones(len(ix0))
    if mode in ('short','long'):wt=np.exp((1 if mode=='long' else -1)*score)
    if mode=='family':wt=np.where(fam[y[b[ix0]]]==rng.choice(families),5.,1.)
    if mode=='rarity':wt=np.where(np.isin(fam[y[b[ix0]]],['gemini','claude']),.25,1.)
    picks.append(rng.choice(ix0,size,replace=False,p=wt/wt.sum()))
   m=np.concatenate(picks)
   rng.shuffle(m);ix=b[m];t=y[ix]
   cnt=np.bincount(t,minlength=18)
   w=1/(np.count_nonzero(cnt)*cnt[t])
   assert len(ix)==len(np.unique(ix))
   T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
   cos=sq[np.ix_(ix,ix)]; sim=(T@T.T).toarray(); dist=1-[cos,sim,sim][view]
   g=regroup(cos,.70)
   p=log_softmax(raw[m],1)
   for u in np.unique(g):
    sel=np.where(g==u)[0]
    if 2<=len(sel)<=18:p[sel]=np.log(post(raw[m][sel]).clip(1e-20))
   j=np.arange(len(ix));z0=p+(.25*svc[m] if count not in ('no_svc','q_only') else 0)
   z=z0 if count in ('no_native','q_only') else .6*z0+.4*native[ix]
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


   order=np.argsort(rank)
   cut=int(.2*len(t))
   tail=order[cut:]
   mass62=softmax(.6*z[tail],1)[:,9:11].sum(1)
   order[cut:]=tail[np.argsort(-mass62,kind="stable")]
   vvotes=votes[m]
   valid=allowed[ix]
   same=g[:,None]==g
   groupmask=(same & ~np.eye(len(ix),dtype=bool))*(same.sum(1)<=18)[:,None]
   u,v=np.where((cos>.45)&~np.eye(len(ix),dtype=bool))
   x=features(cos[u,v],sim[u,v],mc[ix[u],ix[v]])[:,:5]
   logits=x@coef+bias
   T=np.zeros_like(cos,dtype=float)
   T[u,v]=expit(logits)

   for vi,count in enumerate(variants):
    slot=mi*len(variants)+vi
    selection_order=order.copy()
    mask=np.zeros(len(t),bool)
    budget,power=map(int,count.split('p'))
    lengths=lens64[ix].astype(float)
    cap=int(.4*len(t))
    limit=lengths[selection_order[:cap]].sum()*budget/100
    prefix=int(.08*len(t))
    tail=selection_order[prefix:cap].copy()
    val=softmax(.6*z[tail],1)[:,9:11].sum(1)/(lengths[tail]**(0.6))
    if budget==40:selection_order[prefix:cap]=tail[np.argsort(-val,kind="stable")]
    select=selection_order[:cap][np.cumsum(lengths[selection_order[:cap]])<=limit]
    assert lengths[select].sum()<=limit
    mask[select]=True
    B=np.where(mask[:,None],mix(.55,1.),z)
    basic=np.maximum(-4.,groupmask@np.log1p(-softmax(B,1).clip(0,.9999)))
    ii=np.arange(len(ix));top=B.argmax(1);lock=skip[top]|(fam[z.argmax(1)]=='glm')
    prob=softmax(B/.9,1)
    total=np.zeros_like(B)
    np.add.at(total,u,np.log1p(-(T[u,v,None]*prob[v]).clip(0,.9999)))
    total=np.maximum(total*1.7,-6)
    Z=np.stack([B+f*((1-r)*basic+r*total) for f,r,_ in grid])
    Z[2,T.max(1)<power/100]=B[T.max(1)<power/100]
    np.add.at(den[slot],(group[ix],t),1)
    a=Z.argmax(2)
    Z=np.where((lock|skip[a]|((top!=a)&~valid[ii,a]))[:,:,None],B,Z)
    a,c=np.argsort(-Z,axis=-1)[:,:,:2].transpose(2,0,1)
    rr=np.arange(len(Z))[:,None];gap=Z[rr,ii,a]-Z[rr,ii,c]
    ok=valid[ii,c]&(gap<1.75)&~skip[a]&~skip[c]
    vote64=vvotes[ii,a,c]*ok
    use=ok&(fam[a]==fam[c])&(a<9)&(abs(gap-.44*vote64)<=.35)

    h=hpair[ix,a,c,0]
    p=np.where(gap<np.array(grid)[:,2,None]*np.where(use,h,vote64),c,a)

    for j,ok in enumerate(p==t):np.add.at(stats[slot,j],(group[ix[ok]],t[ok]),1)
  print(seed,k,mode,flush=True)
 np.savez(dest,stats=stats,den=den,grid=grid,hold=hold,counts=counts)
if __name__=='__main__':
 with ThreadPoolExecutor(5) as pool:list(pool.map(run,jobs))
