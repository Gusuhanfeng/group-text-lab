import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from search35 import *
from datetime import datetime
R=Path('fusion/local43')
deadline=datetime(2026,12,20,7,45)

from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from threadpoolctl import threadpool_limits
threadpool_limits(1)
mini=normalize(load('qa/all-MiniLM-L6-v2.features.npy')[:N,:384])
mc=mini@mini.T
qe=normalize(load('fusion/test22/qwen.npz')['x'][:,:1024])
qc=qe@qe.T
grid=list(itertools.product([0,1],[.1,1.,5.],[.9,1.2,1.6],[.8,1.2,1.7,2.3],[0,.35,.7]))
def features(a,b,c):
 return np.column_stack((a,b,a*b,a*a,np.sqrt(np.maximum(b,0)),c,c*a,c*b))
bge=load('fusion/test22/bge.npz')
assert np.array_equal(bge['ids'],tr.id)
ev=normalize(bge['x'][:,:1024])
bc=ev@ev.T
grid=list(itertools.product(['fixed'],['qwen','bge','minilm'],[.03,.1,.3,1.,3.]))
def calibrate(seed,k,qc):
 with load(f'fusion/nested18/{seed}/{k}.npz') as data:trn,valid=data['train'],data['ix']
 trn=trn[~np.isin(group[trn],hold)]
 assert not set(group[trn])&set(group[valid])
 rg=np.random.default_rng(seed+k);parts=[]
 for it in range(6):
  ids=rg.choice(trn,260,replace=False)
  tf=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ids])
  a,b=np.triu_indices(len(ids),1)
  u,v=ids[a],ids[b]
  sel=qc[u,v]>.45
  u,v=u[sel],v[sel]
  parts.append((features(qc[u,v],(tf@tf.T).toarray()[a[sel],b[sel]],mc[u,v]),group[u]==group[v]))
 x,t=map(np.concatenate,zip(*parts))
 return [LogisticRegression(C=3,max_iter=300).fit(x[:,:j],t) for j in [5]]
def worker(job):
 seed,k=job;h=heads(seed,k);models=[calibrate(seed,k,qc)[0]]
 import json
 co,bi=json.loads((R/'parameters.json').read_text())
 models[0].coef_[0]=co;models[0].intercept_[0]=bi
 for r in range(4):
  dest=R/f'{r}_{seed}_{k}.npz'
  if dest.exists():continue
  src=Path(f'fusion/local38/b{r}/{seed}_{k}_0.pkl')
  with src.open('rb') as f:rows=pickle.load(f)
  with src.with_name('result'+src.name).open('rb') as f:ref=pickle.load(f)
  gains=np.zeros((len(grid)+2,150));mass=np.zeros(150)
  for d,prev in zip(rows,ref,strict=True):
   if datetime.now()>=deadline:return
   ix,w,g,B,z,delta,agree,cos,sim,allowed,votes=d.values()
   assert np.array_equal(ix,prev[0])
   ii=np.arange(len(ix));top=B.argmax(1);lock=skip[top]|(fam[z.argmax(1)]=='glm')
   same=g[:,None]==g
   mask=(same & ~np.eye(len(ix),dtype=bool))*(same.sum(1)<=18)[:,None]
   basic=np.maximum(-4.,mask@np.log1p(-softmax(B,1).clip(0,.9999)))
   def predict(Z):
    t=Z.argmax(2)
    Z=np.where((lock|skip[t]|((top!=t)&~allowed[ii,t]))[:,:,None],B,Z)
    a,c=np.argsort(-Z,axis=-1)[:,:,:2].transpose(2,0,1)
    rr=np.arange(len(Z))[:,None];gap=Z[rr,ii,a]-Z[rr,ii,c]
    ok=allowed[ii,c]&(gap<1.75)&~skip[a]&~skip[c]
    v=votes[ii,a,c]*ok
    use=ok&(fam[a]==fam[c])&(a<9)&(abs(gap-.44*v)<=.35)
    return np.where(gap<.44*np.where(use,h[ix,a,c,0],v),c,a)
   base=prev[2][1];assert np.array_equal(predict(np.array([B+basic]))[0],base)
   def score(pred):
    dif=((pred==y[ix]).astype(float)-(base==y[ix]))*w
    return np.stack([np.bincount(group[ix],v,minlength=150) for v in dif])
   gains[-2:]+=score(prev[2][[0,19 if r<2 else 3]])
   mass+=np.bincount(group[ix],w,minlength=150)

   preds=[]
   for model in models:
    for view in (qc,bc,mc):
     sim2=view[np.ix_(ix,ix)]
     u,v=np.where((sim2>.45)&~np.eye(len(ix),dtype=bool))
     x=features(sim2[u,v],sim[u,v],mc[ix[u],ix[v]])[:,:5]
     logits=x@model.coef_[0]+model.intercept_[0]
     for odds in [.03,.1,.3,1.,3.]:
      trust=expit(logits+np.log(odds))[:,None]
      msg=np.log1p(-(trust*softmax(B/.9,1)[v]).clip(0,.9999))
      total=np.zeros_like(B);np.add.at(total,u,msg)
      preds.append(B+.65*np.maximum(total*1.7,-6)+.35*basic)
   gains[:-2]+=score(predict(np.stack(preds)))
  assert np.isclose(mass.sum(),24)
  np.savez(dest,mass=mass,gain=gains)
  print(datetime.now(),dest,flush=True)
def report():
 dev=np.setdiff1d(np.arange(150),hold)
 a=[];b=[]
 for r,s in itertools.product(range(4),[18031,18079]):
  data=[np.load(R/f'{r}_{s}_{k}.npz') for k in range(5)]
  a.append(sum(x['gain'] for x in data));b.append(sum(x['mass'] for x in data))
 a,b=np.stack(a),np.stack(b)
 d=a[:2,:-2,dev].sum(2)/b[:2,dev].sum(1)[:,None]
 i=3
 boot=np.random.default_rng(3900).multinomial(50,np.ones(50)/50,20000)
 out=[]
 for name,idx in [(str(q),j) for j,q in enumerate(grid)]+[('LP22',-2),('tuned38',-1)]:
  x=a[:,idx,hold];den=b[:,hold]
  scores=x.sum(1)/den.sum(1)
  ci=np.quantile(((x@boot.T)/(den@boot.T)).mean(0),[.025,.975])
  out.append([name,*scores,scores.mean(),*ci])
 df=pd.DataFrame(out,columns=['vsV4',*list('ABCDEFGH'),'mean','lo','hi'])
 df.to_csv(R/'summary.csv',index=False)
 pd.DataFrame(dict(config=list(map(str,grid)),a=d[0],b=d[1])).to_csv(R/'dev.csv')
 (R/'selected.txt').write_text(str((i,grid[i])))
 print(i,grid[i],df.to_string(index=False))
if __name__=='__main__':
 print('start',datetime.now(),len(grid),flush=True)
 with ThreadPoolExecutor(4) as pool:list(pool.map(worker,jobs))
 if datetime.now()<deadline:report()
