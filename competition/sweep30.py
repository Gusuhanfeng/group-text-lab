from fit28 import *
from tokenizers import Tokenizer
T=Path('fusion/local30')
n=np.array([min(len(r.ids)+1,384) for r in Tokenizer.from_file('qa/qwen3token.json').encode_batch(X[:N].tolist(),add_special_tokens=False)])
group=pd.factorize(G)[0]
def build(seed):
 out=[]
 for k in range(5):
  r=load(T/f'rows{seed}_{k}.npy')
  ix,a,c=r[:,[0,2,3]].astype(int).T
  valid=(r[:,6]>0)&(fam[a]==fam[c])&np.isin(fam[a],['gemini','claude'])
  with load(f'fusion/nested18/{seed}/{k}.npz') as z:train=z['train']
  assert not set(G[train])&set(G[ix])
  H=np.zeros((len(ix),27))
  for i,j in itertools.combinations(range(18),2):
   sel=valid&(np.minimum(a,c)==i)&(np.maximum(a,c)==j)
   if not sel.any():continue
   l,h=[train[y[train]==u] for u in [i,j]]
   _,li,hi=np.intersect1d(G[l],G[h],return_indices=True)
   l,h=l[li],h[hi]
   assert len(l)>=110
   x=np.c_[(ll[:,j]-ll[:,i])*np.sqrt(n),ll[:,[i,j]].mean(1),np.log(n),ss[:,j]-ss[:,i],q[:,j]-q[:,i],native[:,j]-native[:,i]]
   for d,(width,pair,shrink) in enumerate(itertools.product([3,4,6],[.5,0,.9],[.45,.1,.85])):
    v=x[:,:width];u,w=v[l],v[h]
    cov=(1-pair)*(np.cov(u.T)+np.cov(w.T))/2+pair*np.cov((u-w).T)/2
    coef=np.linalg.solve((1-shrink)*cov+shrink*np.diag(cov.diagonal())+np.eye(width)*1e-10,(w-u).mean(0))
    H[sel,d]=np.clip((v[ix[sel]]-(w+u).mean(0)/2)@coef,-8,8)*np.sign(c[sel]-a[sel])
  out.append(np.c_[r,valid,H])
 return np.concatenate(out)
def evaluate(seed,params=None):
 data=build(seed);results=[];pieces={}
 for cov in [.4,.25,.32]:
  r=data[data[:,8]==cov]
  ix,a,c=r[:,[0,2,3]].astype(int).T
  gap,v=r[:,4:6].T
  same=r[:,9]>0
  scene=r[:,7].astype(int)%4
  w=r[:,1]/240
  if cov==.4:
   ref=np.where(gap<.44*np.where(same&(abs(gap-.44*v)<=.35),r[:,10],v),c,a)
   baseline=(ref==y[ix]).astype(float)
   log(seed,'ref',baseline@w)
  assert np.allclose(w.sum(),1)
  if cov==.4:initial=ix.copy()
  assert np.array_equal(initial,ix)
  mask=(v!=0)|same
  code=group[ix]*4+scene
  basepart=np.bincount(code,weights=w*((a==y[ix])*1.-baseline),minlength=600)
  weight=w[mask]*((c[mask]==y[ix[mask]])*1.-(a[mask]==y[ix[mask]]))
  for wt in [.44,.16,.20,.24,.28,.32,.36,.40,.50]:
   margin=gap[mask]-wt*v[mask]
   for cut in [.35,.15,.6,1.,2.]:
    close=same[mask]&(abs(margin)<=cut)
    fixed=basepart+np.bincount(code[mask],weights=weight*((margin<0)&~close),minlength=600)
    for d in range(27):
     key=f'{cov}_{wt}_{cut}_{d}'
     if params is not None and key not in params:continue
     gain=(fixed+np.bincount(code[mask][close],weights=weight[close]*(wt*r[mask,10+d][close]>gap[mask][close]),minlength=600)).reshape(150,4)
     pieces[key]=gain.sum(1)
     results.append([key,gain.sum(),*gain.sum(0)*4])
 df=pd.DataFrame(results,columns=['key','gain','even','uneven','few','many']).set_index('key')
 assert abs(df.loc['0.4_0.44_0.35_0','gain'])<1e-9
 df.to_csv(T/f'sweep{seed}.csv')
 np.savez(T/f'parts{seed}',**pieces)
 return df,pieces
d,p=evaluate(18031)
keys=list(dict.fromkeys([d.gain.idxmax(),d.iloc[:,1:].min(1).idxmax(),'0.4_0.44_0.35_0','0.25_0.2_0.35_0']+[d[d.index.str.endswith('_'+str(i))].gain.idxmax() for i in [0,9,18]]))
(T/'frozen.json').write_text(json.dumps(keys))
e,b=evaluate(18079,keys)
rng=np.random.default_rng(130)
boots=rng.multinomial(150,np.ones(150)/150,10000)
e['screen']=d.gain
e['lo'],e['hi']=np.quantile(boots@np.array([b[key] for key in e.index]).T,[.025,.975],axis=0)
e.to_csv(T/'check.csv');print(e.to_string())
