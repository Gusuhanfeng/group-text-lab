from fit28 import *
import pickle
from tokenizers import Tokenizer
T=Path('fusion/local35/repeat')
n=np.array([min(len(r.ids)+1,384) for r in Tokenizer.from_file('qa/qwen3token.json').encode_batch(X[:N].tolist(),add_special_tokens=False)])
group=pd.factorize(G)[0]
hold=np.random.default_rng(35123).permutation(150)[:50]
def heads(seed,k):
 with load(f'fusion/nested18/{seed}/{k}.npz') as z:train,b=z['train'],z['ix']
 h=np.zeros((N,18,18,4),dtype='f')
 for i,j in itertools.combinations(range(11),2):
  if fam[i]!=fam[j]:continue
  x=np.c_[(ll[:,j]-ll[:,i])*np.sqrt(n),ll[:,[i,j]].mean(1),np.log(n)]
  for m in range(4):
   t=train if not m else train[~np.isin(group[train],hold)]
   l,r=[t[y[t]==u] for u in (i,j)]
   _,a,c=np.intersect1d(G[l],G[r],return_indices=True)
   v=[x,x,np.c_[x,ss[:,j]-ss[:,i],S[:,i]+S[:,j]],np.c_[x,L,S]][m]
   u,w=v[l[a]],v[r[c]]
   cov=.25*(np.cov(u.T)+np.cov(w.T)+np.cov((u-w).T))
   coef=np.linalg.solve(.55*cov+.45*np.diag(cov.diagonal())+np.eye(v.shape[1])*1e-10,(w-u).mean(0))
   h[b,i,j,m]=np.clip((v[b]-(w+u).mean(0)/2)@coef,-8,8)
   h[b,j,i,m]=-h[b,i,j,m]
 return h
J=[(1.,1.,0,0)]+[v for v in itertools.product([.65,.85,1.,1.3],[.5,.85,1.,1.4],[0,.5,1.],[0,.6]) if v!=(1.,1.,0,0)]
DYN=list(itertools.product([-.2,-.1,-.05,.05,.1,.2],[.3,.7,1.5,3.],[0,1,2]))
SP=list(itertools.product([1,2,3],[.12,.28,.48,.75],[.25,.6,1.2,2.],[0,1,2,3]))
def run(job):
 seed,k=job;h=heads(seed,k)
 for view in range(3):
  with open(T/f'{seed}_{k}_{view}.pkl','rb') as f:rows=pickle.load(f)
  out=[]
  for d in rows:
   ix,w,g,B,z,delta,agree,cos,sim,allowed,votes=d.values()
   gr=np.eye(g.max()+1)[g];sz=gr.sum(0)[g]
   ii=np.arange(len(ix));top=B.argmax(1)
   lock=skip[top]|(fam[z.argmax(1)]=='glm')
   mask=(gr@gr.T-np.eye(len(ix)))*(sz<=18)[:,None]
   trust=np.clip((cos-.52)/.25,0,1)*np.clip((sim-.08)/.24,0,1)
   valid=~skip
   def decide(Z):
    a,c=np.argsort(-Z,axis=-1)[:,:,:2].transpose(2,0,1)
    rr=np.arange(len(Z))[:,None];gap=Z[rr,ii,a]-Z[rr,ii,c]
    ok=allowed[ii,c]&(gap<1.75)&valid[a]&valid[c]
    v=votes[ii,a,c]*ok
    same=ok&(fam[a]==fam[c])&(a<9)&(abs(gap-.44*v)<=.35)
    pred=np.where(gap<.44*np.where(same,h[ix,a,c,0],v),c,a)
    return pred,(a[0],c[0],gap[0],v[0],ok[0])
   adj=[]
   for temp in [.65,.85,1.,1.3]:
    pr=np.log1p(-softmax(B/temp,1).clip(0,.9999))
    for gate in [0,.5,1.]:
     adj.append((mask*(1-gate+gate*trust))@pr)
   Z=[]
   for temp,wt,gate,power in J:
    p=adj[[.65,.85,1.,1.3].index(temp)*3+[0,.5,1.].index(gate)]
    Z.append(B+wt*np.maximum(p,-4.)/np.maximum(1,sz[:,None]/4)**power)
   Z=np.stack(Z);t=Z.argmax(2)
   Z=np.where((lock|skip[t]|((top!=t)&~allowed[ii,t]))[:,:,None],B,Z)
   joint,(a,c,gap,v,ok)=decide(Z)
   # Adaptive reweighting of native vs retrieval scores on ambiguous examples
   Z0=Z[0];diff=np.clip(delta-delta.mean(1,keepdims=True),-5,5)
   weights=np.stack([wt*np.exp(-gap/cut)*[np.ones_like(gap),~agree,agree][gate] for wt,cut,gate in DYN])
   Z=Z0+weights[:,:,None]*diff
   t=Z.argmax(2)
   Z=np.where((lock|skip[t]|~allowed[ii,t])[:,:,None],Z0,Z)
   dyn,_=decide(Z)
   ids=(fam[a]==fam[c])&allowed[ii,c]&(a<=10)&(ok|(a>=9))
   sp=[]
   for m,wt,cut,scope in SP:
    use=ids&(gap<cut)&[a<5,(a>=5)&(a<9),a>=9,a<=10][scope]
    sp.append(np.where(use,np.where(gap<wt*h[ix,a,c,m],c,a),joint[0]))
   pred=np.vstack([joint,dyn,sp])
   assert ((pred>=0)&(pred<18)).all()
   out.append((ix,w,pred.astype('uint8')))
  with open(T/f'pred{seed}_{k}_{view}.pkl','wb') as f:pickle.dump(out,f)
  log(seed,k,view)
if __name__=='__main__':
 (T/'grid.json').write_text(json.dumps(dict(joint=J,dynamic=DYN,special=SP)))
 with ThreadPoolExecutor(6) as pool:list(pool.map(run,jobs))
