from overnight40 import *
R=Path('fusion/local41')
odds=[.03,.1,.3,1.,3.]
def run(job):
 seed,r,nt=job
 dest=R/f'{seed}_{r}_{nt}.npz'
 if dest.exists():return
 rng=np.random.default_rng(seed*423+r*41+nt)
 data=[]
 for k in range(5):
  with open(f'fusion/local38/b{r}/{seed}_{k}_0.pkl','rb') as f:data.append(pickle.load(f))
 hs=[heads(seed,k) for k in range(5)]
 models=[calibrate(seed,k)[0] for k in range(5)]
 mass=np.zeros(150);gain=np.zeros((6,150))
 for rep in range(48):
  if datetime.now()>=deadline:return
  ids=rng.choice(hold,nt,replace=False)
  ix,B,z,allowed,votes,fold=[np.concatenate(x) for x in zip(*[(d['ix'],d['base'],d['z'],d['allowed'],d['votes'],np.full(len(d['ix']),k)) for k,rows in enumerate(data) for d in [rows[rep%24]]])]
  pick=np.isin(group[ix],ids)
  ix,B,z,allowed,votes,fold=[x[pick] for x in (ix,B,z,allowed,votes,fold)]
  assert len(np.unique(ix))==len(ix)
  t=y[ix];w=1/(np.count_nonzero(np.bincount(t))*np.bincount(t)[t])
  cos=qc[np.ix_(ix,ix)];tf=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix]);sim=(tf@tf.T).toarray()
  same=np.zeros_like(cos,dtype=bool)
  for k in range(5):
   d=data[k][rep%24];g=d['g'][np.isin(group[d['ix']],ids)]
   same[np.ix_(fold==k,fold==k)]=g[:,None]==g
  mask=(same & ~np.eye(len(ix),dtype=bool))*(same.sum(1)<=18)[:,None]
  basic=np.maximum(-4.,mask@np.log1p(-softmax(B,1).clip(0,.9999)))
  ii=np.arange(len(ix));top=B.argmax(1);lock=skip[top]|(fam[z.argmax(1)]=='glm')
  u,v=np.where((cos>.45)&~np.eye(len(ix),dtype=bool))
  x=features(cos[u,v],sim[u,v],mc[ix[u],ix[v]])[:,:5]
  logits=np.zeros(len(u))
  for k in np.unique(fold[u]):
   sel=fold[u]==k;logits[sel]=models[k].decision_function(x[sel])
  Z=[B+basic,B]
  for o in odds:
   trust=expit(logits+np.log(o))[:,None]
   msg=np.log1p(-(trust*softmax(B/.9,1)[v]).clip(0,.9999))
   total=np.zeros_like(B);np.add.at(total,u,msg)
   Z.append(B+.65*np.maximum(total*1.7,-6)+.35*basic)
  Z=np.stack(Z);a=Z.argmax(2)
  Z=np.where((lock|skip[a]|((top!=a)&~allowed[ii,a]))[:,:,None],B,Z)
  a,c=np.argsort(-Z,axis=-1)[:,:,:2].transpose(2,0,1)
  rr=np.arange(len(Z))[:,None];gap=Z[rr,ii,a]-Z[rr,ii,c]
  ok=allowed[ii,c]&(gap<1.75)&~skip[a]&~skip[c]
  v=votes[ii,a,c]*ok
  use=ok&(fam[a]==fam[c])&(a<9)&(abs(gap-.44*v)<=.35)
  h=np.zeros_like(v)
  for k in range(5):
   sel=fold==k;h[:,sel]=hs[k][ix[sel],a[:,sel],c[:,sel],0]
  p=np.where(gap<.44*np.where(use,h,v),c,a)
  dif=((p[1:]==t).astype(float)-(p[0]==t))*w
  gain+=np.stack([np.bincount(group[ix],v,minlength=150) for v in dif])
  mass+=np.bincount(group[ix],w,minlength=150)
 np.savez(dest,gain=gain,mass=mass)
 print(dest,flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(5) as pool:list(pool.map(run,itertools.product([18031,18079],range(4),[10,25,50])))
 results=[]
 for nt in [10,25,50]:
  data=[np.load(R/f'{s}_{r}_{nt}.npz') for s,r in itertools.product([18031,18079],range(4))]
  m=np.stack([d['mass'][hold] for d in data]);a=np.stack([d['gain'][:,hold] for d in data])
  bs=np.random.default_rng(41).multinomial(50,np.full(50,.02),10000)
  for i,o in enumerate(odds,1):
   x=a[:,i];d=x.sum(1)/m.sum(1)
   results.append([nt,o,d.mean(),d.min(),*np.quantile(((x@bs.T)/(m@bs.T)).mean(0),[.025,.975]),((x-a[:,0]).sum(1)/m.sum(1)).mean()])
 df=pd.DataFrame(results,columns=['topics','odds','vsV4','worst','lo','hi','vsLP22'])
 df.to_csv(R/'summary.csv',index=False);print(df)
