import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from search35 import *
from datetime import datetime
R=Path('fusion/local39')
deadline=datetime(2026,12,20,7,45)
grid=list(itertools.product([.62,.68,.72,.76],[0,.06,.13],[.85,1.2,1.5],[.65,1.,1.5,2.],[1,2,4],[0,.5,1.]))
def worker(job):
 seed,k=job;h=heads(seed,k)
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
   for m,(cut,lcut) in enumerate(itertools.product([.62,.68,.72,.76],[0,.06,.13])):
    graph=(mask|((cos>cut)&(sim>lcut)&~same))
    u,v=np.where(graph)
    rev=np.argsort(v*len(ix)+u)
    assert np.array_equal(u[rev],v)
    trust=np.clip((cos[u,v]-.50)/.24,0,1)*np.where(same[u,v],1,np.clip(sim[u,v]/.22,0,1))
    trust=trust[:,None]
    for j,temp in enumerate([.85,1.2,1.5]):
     for l,scale in enumerate([.65,1.,1.5,2.]):
      msg=np.zeros((len(u),18));total=np.zeros_like(B);Z=[]
      for step in range(1,5):
       prob=softmax(B[v]/temp+total[v]-msg[rev],1)
       new=np.log1p(-(trust*prob).clip(0,.9999))*scale
       msg=new if step==1 else .65*new+.35*msg
       total=np.zeros_like(B);np.add.at(total,u,msg)
       if step in (1,2,4):
        for mix in [0,.5,1.]:
         Z.append(B+(1-mix)*np.maximum(total,-6)+mix*basic)
      offset=((m*3+j)*4+l)*9
      gains[offset:offset+9]+=score(predict(np.stack(Z)))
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
 i=int(np.argmax(d.mean(0)+.75*d.min(0)))
 boot=np.random.default_rng(3900).multinomial(50,np.ones(50)/50,20000)
 out=[]
 for name,idx in [('candidate',i),('LP22',-2),('tuned38',-1)]:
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
 with ThreadPoolExecutor(6) as pool:list(pool.map(worker,jobs))
 if datetime.now()<deadline:report()
