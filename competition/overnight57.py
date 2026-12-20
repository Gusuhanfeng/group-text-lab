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
R=Path('fusion/local57')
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
modes=['random','short','long','family','rarity']
variants=['full','rank080','lengthgate']
counts=[s+'_'+v for s in modes for v in variants]
families=np.unique(fam)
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

 rng=np.random.default_rng(578*seed+k)
 gain=np.zeros((len(counts),1+len(odds47),150))
 mass=np.zeros((len(counts),150))
 audit=np.zeros((len(counts),len(odds47)+1,len(families),4))
 refs={}
 mc57=np.zeros((len(counts),4,150,18),dtype=np.int32)
 lower,upper=np.quantile([len(X[i]) for i in train],[.2,.55])
 assert upper>lower
 for slot,label in enumerate(counts):
  mode,count=label.split('_')
  rng=np.random.default_rng(578*seed+k)
  raw=.65*(q[b]+(.5*atlas if count not in ('no_atlas','q_only') else 0)+(.25*deb if count not in ('no_deb','q_only') else 0))
  for rep in range(18):
   if datetime.now()>=deadline:return
   topics=np.unique(G[b])
   sizes=rng.integers(3,11,len(topics))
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


   normal=mix(.55)
   B=normal
   alt=z+.8*(mix(.35+.45*np.clip(rank/.4,0,1))-z)
   nb=(cos>.45)&~np.eye(len(ix),dtype=bool)
   r0,c0=np.where(nb)
   rel=expit(features(cos[r0,c0],sim[r0,c0],mc[ix[r0],ix[c0]])[:,:5]@coef+bias)
   density=np.bincount(r0,weights=rel,minlength=len(ix))
   gate={'lengthgate':np.clip((np.array([len(X[i]) for i in ix])-lower)/(upper-lower),0,1),'full':np.zeros_like(density),'rank080':np.ones_like(density),'localgate':np.clip((density-1)/5,0,1),'batchgate':np.full_like(density,np.clip((density.mean()-2)/4,0,1)),'hardgate':(density>=3).astype(float)}[count]
   B=normal+gate[:,None]*(alt-normal)
   assert np.allclose(B[rank>=.40],z[rank>=.40])
   vvotes=votes[m]
   valid=allowed[ix]
   same=g[:,None]==g
   mask=(same & ~np.eye(len(ix),dtype=bool))*(same.sum(1)<=18)[:,None]
   basic=np.maximum(-4.,mask@np.log1p(-softmax(B,1).clip(0,.9999)))
   ii=np.arange(len(ix));top=B.argmax(1);lock=skip[top]|(fam[z.argmax(1)]=='glm')
   u,v=np.where((cos>.45)&~np.eye(len(ix),dtype=bool))
   x=features(cos[u,v],sim[u,v],mc[ix[u],ix[v]])[:,:5]
   logits=x@coef+bias
   prob=softmax(B/.9,1)
   T=np.zeros_like(cos,dtype=float)
   T[u,v]=expit(logits)
   Z=[B+basic,B]
   def add(weight):
    a,b=np.where(weight>0)
    total=np.zeros_like(B)
    for start in range(0,len(a),32768):
     l,r=a[start:start+32768],b[start:start+32768]
     np.add.at(total,l,np.log1p(-(weight[l,r,None]*prob[r]).clip(0,.9999)))
    Z.append(B+.65*np.maximum(total*1.7,-6)+.35*basic)
   add(T)
   Z=np.stack(Z);a=Z.argmax(2)
   Z=np.where((lock|skip[a]|((top!=a)&~valid[ii,a]))[:,:,None],B,Z)
   a,c=np.argsort(-Z,axis=-1)[:,:,:2].transpose(2,0,1)
   rr=np.arange(len(Z))[:,None];gap=Z[rr,ii,a]-Z[rr,ii,c]
   ok=valid[ii,c]&(gap<1.75)&~skip[a]&~skip[c]
   v=vvotes[ii,a,c]*ok
   use=ok&(fam[a]==fam[c])&(a<9)&(abs(gap-.44*v)<=.35)

   h=hpair[ix,a,c,0]
   p=np.where(gap<.44*np.where(use,h,v),c,a)
   if count in ("no_pair","q_only"):p=a
   if count=="full":refs[rep]=(ix.copy(),p.copy())
   ix0,ref=refs[rep]
   assert np.array_equal(ix0,ix)
   p=np.stack([ref[0],ref[1],p[2]])
   for ind,mask57 in enumerate([np.ones(len(t),bool),*(p==t)]):
    np.add.at(mc57[slot,ind],(group[ix[mask57]],t[mask57]),1)
   test=np.isin(group[ix],hold)
   for cat,mask0 in enumerate([fam[t]==family for family in families]):
    use0=test&mask0
    for i,pr in enumerate(p[1:]):
     audit[slot,i,cat]+=[use0.sum(),(use0&(pr!=p[0])).sum(),(use0&(pr==t)&(p[0]!=t)).sum(),(use0&(pr!=t)&(p[0]==t)).sum()]
   dif=((p[1:]==t).astype(float)-(p[0]==t))*w
   gain[slot]+=np.stack([np.bincount(group[ix],v,minlength=150) for v in dif])
   mass[slot]+=np.bincount(group[ix],w,minlength=150)
  print(seed,k,label,flush=True)
 np.savez(dest,gain=gain,mass=mass,audit=audit,mc57=mc57)
if __name__=='__main__':
 with ThreadPoolExecutor(5) as pool:list(pool.map(run,jobs))
 if datetime.now()>=deadline:raise SystemExit
 a=[];b=[];aud=[]
 for seed in [18031,18079]:
  data=[np.load(R/f'{seed}_{k}.npz') for k in range(5)]
  aud.append(sum(z['audit'] for z in data))
  a.append(sum(z['gain'] for z in data));b.append(sum(z['mass'] for z in data))
 a=np.stack(a);b=np.stack(b)
 dev=np.setdiff1d(np.arange(150),hold)
 hist=[]
 for setname,ids in [('dev',dev),('review',hold)]:
  for j,label in enumerate(counts):
   for si,seed in enumerate([18031,18079]):
    den=b[si,j,ids].sum()
    val=a[si,j,1,ids].sum()
    hist.append([setname,label,seed,val/den,(val-a[si,j,0,ids].sum())/den,(val-a[si,j-j%len(variants),1,ids].sum())/den])
 pd.DataFrame(hist,columns=['sample','config','seed','vsV4','vsLP22','vsFoldV6']).to_csv(R/'split.csv',index=False)
 a=a[...,hold];b=b[...,hold]
 for j in range(len(counts)):assert np.allclose(b[:,j],b[:,j-j%len(variants)])
 bs=np.random.default_rng(47).multinomial(50,np.ones(50)/50,10000)
 results=[];byseed=[]
 for j,count in enumerate(counts):
  m=b[:,j]
  for i,name in enumerate(odds47,1):
   x=a[:,j,i]
   for s,seed in enumerate([18031,18079]):
    byseed.append([count,seed,*[d[s].sum()/m[s].sum() for d in [x,x-a[:,j,0],x-a[:,j-j%len(variants),1]]]])
   def calc(g):
    return [(g.sum(1)/m.sum(1)).mean(),*np.quantile(((g@bs.T)/(m@bs.T)).mean(0),[.025,.975])]
   results.append([count,name,*calc(x),*calc(x-a[:,j,0]),*calc(x-a[:,j-j%len(variants),1])])
 df=pd.DataFrame(results,columns=['answers','rule','vsV4','lo','hi','vsLP22','lpLo','lpHi','vsV6','v6Lo','v6Hi'])
 pd.DataFrame(byseed,columns=['source','seed','vsV4','vsLP22','vsV6']).to_csv(R/'byseed.csv',index=False)
 stats=np.sum(aud,0)
 pd.DataFrame([[s,r,c,*stats[i,j,k]] for i,s in enumerate(counts) for j,r in enumerate(['LP22']+odds47) for k,c in enumerate(families)],columns=['batch','rule','family','rows','changed','fixed','lost']).to_csv(R/'audit.csv',index=False)
 df.rename(columns={"answers":"source"}).to_csv(R/"summary.csv",index=False)
 print(df.to_string(index=False))



if __name__=='__main__':
 data=np.stack([sum(np.load(R/f'{seed}_{k}.npz')['mc57'] for k in range(5)) for seed in [18031,18079]])
 records=[]
 for subset,ids in [('review',hold),('dev',dev)]:
  for j,label in enumerate(counts):
   sub=data[:,j][:,:,ids,:];base=data[:,j-j%len(variants)][:,:,ids,:]
   assert np.array_equal(sub[:,:3],base[:,:3])
   den=sub[:,0].sum(1)
   assert np.all(den>0)
   for ref,z57 in [('V4',sub[:,1]),('LP22',sub[:,2]),('foldV6',base[:,3])]:
    delta=sub[:,3]-z57
    perseed=(delta.sum(1)/den).mean(1)
    records.append([subset,label,ref,*perseed,perseed.mean(),(delta.sum((1,2))/den.sum(1)).mean()])
 df57=pd.DataFrame(records,columns=['subset','source','ref','seed1','seed2','macro','micro'])
 df57.to_csv(R/'global.csv',index=False)
 print(df57.query("subset=='review'").pivot(index='source',columns='ref',values='macro'))
