from overnight40 import *
R=Path('fusion/local46')
import json
R.mkdir(exist_ok=True)
coef,bias=json.loads(Path('fusion/local43/parameters.json').read_text())
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
odds=['V6','mutual8','mutual12','mutual17','mass12','weightRank','relative','guarded']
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
def run(job):
 seed,r,nt=job
 dest=R/f'{seed}_{r}_{nt}.npz'
 if dest.exists():return
 rng=np.random.default_rng(seed*423+r*41+nt)
 data=[]
 for k in range(5):
  with open(f'fusion/local38/b{r}/{seed}_{k}_0.pkl','rb') as f:data.append(pickle.load(f))
 hs=[heads(seed,k) for k in range(5)]

 mass=np.zeros(150);gain=np.zeros((1+len(odds),150))
 for rep in range(24):
  if datetime.now()>=deadline:return
  ids=np.r_[hold,rng.choice(np.setdiff1d(np.arange(150),hold),nt-50,replace=False)]
  ix,B,z,allowed,votes,fold=[np.concatenate(x) for x in zip(*[(d['ix'],d['base'],d['z'],d['allowed'],d['votes'],np.full(len(d['ix']),k)) for k,rows in enumerate(data) for d in [rows[rep%24]]])]
  pick=np.isin(group[ix],ids)
  ix,B,z,allowed,votes,fold=[x[pick] for x in (ix,B,z,allowed,votes,fold)]
  assert len(np.unique(ix))==len(ix)
  t=y[ix];evalrow=np.isin(group[ix],hold)
  cnt=np.bincount(t[evalrow],minlength=18)
  w=evalrow/(np.count_nonzero(cnt)*cnt[t].clip(1))
  cos=qc[np.ix_(ix,ix)];tf=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix]);sim=(tf@tf.T).toarray()
  g=regroup(cos,[.70,.70,.74,.66][r])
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
  def topk(k):
   return T>=np.partition(T,-k,axis=1)[:,[-k]]
  for k in [8,12,17]:
   mutual=topk(k)
   add(T*mutual*mutual.T)
  add(T/np.maximum(1,T.sum(1,keepdims=True)/12))
  m=topk(12)
  add(T*(.25+.75*m*m.T))
  floor=np.maximum(.02,np.max(T,axis=1,keepdims=True)*.15)
  add(T*(T>=floor)*(T>=floor.T))
  add(T*((m&m.T)|same))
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
 with ThreadPoolExecutor(3) as pool:list(pool.map(run,itertools.product([18031,18079],range(4),[50,150])))
 if datetime.now()>=deadline:raise SystemExit
 results=[]
 for nt in [50,150]:
  data=[np.load(R/f'{s}_{r}_{nt}.npz') for s,r in itertools.product([18031,18079],range(4))]
  m=np.stack([d['mass'][hold] for d in data]);a=np.stack([d['gain'][:,hold] for d in data])
  bs=np.random.default_rng(41).multinomial(50,np.full(50,.02),10000)
  for i,o in enumerate(odds,1):
   x=a[:,i];d=x.sum(1)/m.sum(1)
   delta=x-a[:,1]
   interval=np.quantile(((delta@bs.T)/(m@bs.T)).mean(0),[.025,.975])
   results.append([nt,o,(delta.sum(1)/m.sum(1)).mean(),*interval,d.mean(),d.min(),*np.quantile(((x@bs.T)/(m@bs.T)).mean(0),[.025,.975]),((x-a[:,0]).sum(1)/m.sum(1)).mean()])
 df=pd.DataFrame(results,columns=['topics','rule','vsV6','deltaLo','deltaHi','vsV4','worst','lo','hi','vsLP22'])
 df.to_csv(R/'summary.csv',index=False);print(df)
