from overnight40 import *
from calibrated40 import calibrated40
import json
root=Path('fusion/local44')
coef,bias=json.loads(Path('fusion/local43/parameters.json').read_text())
grid=list(itertools.product([-.12,-.06,0,.06,.12],[.65,1.,1.5],[1.,.1]))
def run(job):
 seed,k=job
 h=heads(seed,k)
 for r in range(4):
  dest=root/f'shift{r}_{seed}_{k}.npz'
  if dest.exists():continue
  folder=Path(f'fusion/local38/b{r}')
  with (folder/f'{seed}_{k}_0.pkl').open('rb') as f:rows=pickle.load(f)
  with (folder/f'result{seed}_{k}_0.pkl').open('rb') as f:refs=pickle.load(f)
  gains=np.zeros((len(grid)+1,150));mass=np.zeros(150)
  for d,ref in zip(rows,refs,strict=True):
   if datetime.now()>=deadline:return
   ix,w,g,B,z,delta,agree,cos,sim,allowed,votes=d.values()
   ii=np.arange(len(ix));top=B.argmax(1);lock=skip[top]|(fam[z.argmax(1)]=='glm')
   same=g[:,None]==g
   mask=(same & ~np.eye(len(ix),dtype=bool))*(same.sum(1)<=18)[:,None]
   basic=np.maximum(-4.,mask@np.log1p(-softmax(B,1).clip(0,.9999)))
   zz=[B,B+basic]
   for shift in [-.12,-.06,0,.06,.12]:
    cs=(cos+shift).clip(-1,1)
    u,v=np.where((cs>.45)&~np.eye(len(ix),dtype=bool))
    logits=features(cs[u,v],sim[u,v],mc[ix[u],ix[v]])[:,:5]@coef+bias
    for temp in [.65,1.,1.5]:
     p=softmax(B/(.9*temp),1)[v]
     for o in [1.,.1]:
      msg=np.log1p(-(expit(logits+np.log(o))[:,None]*p).clip(0,.9999))
      total=np.zeros_like(B);np.add.at(total,u,msg)
      zz.append(B+.65*np.maximum(total*1.7,-6)+.35*basic)
   Z=np.stack(zz);t=Z.argmax(2)
   Z=np.where((lock|skip[t]|((top!=t)&~allowed[ii,t]))[:,:,None],B,Z)
   a,c=np.argsort(-Z,axis=-1)[:,:,:2].transpose(2,0,1)
   rr=np.arange(len(Z))[:,None];gap=Z[rr,ii,a]-Z[rr,ii,c]
   ok=allowed[ii,c]&(gap<1.75)&~skip[a]&~skip[c]
   v=votes[ii,a,c]*ok
   use=ok&(fam[a]==fam[c])&(a<9)&(abs(gap-.44*v)<=.35)
   pred=np.where(gap<.44*np.where(use,h[ix,a,c,0],v),c,a)
   assert np.array_equal(pred[:2],ref[2][:2])
   diff=((pred==y[ix]).astype(float)-(pred[1]==y[ix]))*w
   gains+=np.stack([np.bincount(group[ix],v,minlength=150) for v in np.delete(diff,1,0)])
   mass+=np.bincount(group[ix],w,minlength=150)
  np.savez(dest,gain=gains,mass=mass)
  print(dest,flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(5) as pool:list(pool.map(run,jobs))
 if datetime.now()>=deadline:raise SystemExit
 a=[];b=[]
 for r,s in itertools.product(range(4),[18031,18079]):
  data=[np.load(root/f'shift{r}_{s}_{k}.npz') for k in range(5)]
  a.append(sum(x['gain'] for x in data));b.append(sum(x['mass'] for x in data))
 a=np.stack(a)[:,:,hold];b=np.stack(b)[:,hold]
 boot=np.random.default_rng(44).multinomial(50,np.ones(50)/50,10000)
 out=[]
 for i,config in enumerate(grid,1):
  x=a[:,i];scores=x.sum(1)/b.sum(1)
  ci=np.quantile(((x@boot.T)/(b@boot.T)).mean(0),[.025,.975])
  out.append([*config,scores.mean(),scores.min(),*ci,((x-a[:,0]).sum(1)/b.sum(1)).mean()])
 df=pd.DataFrame(out,columns=['shift','temp','odds','vsV4','min','lo','hi','vsLP22'])
 assert np.isclose(df.iloc[grid.index((0,1.,1.))].vsV4,.004265827631422733)
 df.to_csv(root/'shift.csv',index=False)
 print(df.to_string(index=False))
