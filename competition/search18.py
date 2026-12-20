from fit18 import *
import fit18 as ft
from scipy.special import expit
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import squareform
ft.init()
scenes=['full','half','sparse','rare','family','vary','block']
def batch(key,rep):
 with load(F/f'{key}.npz') as f:data=dict(f)
 b=data['ix'];r=np.random.default_rng(seed+rep*8191+b[0])
 assert not set(G[b])&set(G[data['train']])
 for scene in scenes:
  if scene=='full' and rep:continue
  prob={'full':1.,'half':.55,'sparse':.3,'rare':r.permutation([1.]*9+[.2]*9),'family':np.repeat(r.permutation([.3,.5,.6,.75,.9,1]),[5,4,2,5,1,1]),'vary':r.permutation(np.linspace(.3,1,18)),'block':1.}[scene]
  group=pd.factorize(G[b])[0]
  if scene=='block':keep=r.permutation(group.max()+1)[group]%2==r.permutation(18)[y[b]]%2
  else:
   keep=np.ones(len(b),bool)
   for c in range(18):
    j=np.flatnonzero(y[b]==c)
    keep[r.permutation(j)[max(1,round(len(j)*np.broadcast_to(prob,18)[c])):]]=False
  ix=b[keep]
  z={k:v[keep] for k,v in data.items() if k not in ('related','train')}
  z['related']=data['related'][np.ix_(keep,keep)]
  z['scene']=scene;z['rep']=rep;z['key']=key
  yield z
def predict(t):
 z,selected=t
 ix=z['ix'];n=len(ix);gt=y[ix]
 w=1/(18*np.bincount(gt)[gt]);assert np.isclose(w.sum(),1)
 T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
 sim0=.55*(T@T.T).toarray()+.45*ft.kernels['semantic'][np.ix_(ix,ix)]
 learned=expit(z['related']-2)
 raw=.65*(q[ix]+.5*z['atlas']+.25*z['deb'])
 cache={}
 yy=pd.factorize(G[ix])[0]
 def ari(g):
  def count(ids):
   v=np.bincount(ids)
   return (v@(v-1))/2
  s1,s2=count(g),count(yy)
  exp=s1*s2/(n*(n-1)/2)
  return (count(yy*(g.max()+1)+g)-exp)/(.5*(s1+s2)-exp)
 def exact(g):
  p=log_softmax(raw,axis=1)
  for h in np.unique(g):
   j=np.flatnonzero(g==h)
   if 2<=len(j)<=18:
    k=tuple(j)
    if k not in cache:cache[k]=np.log(post(raw[j]).clip(1e-25))
    p[j]=cache[k]
  return p
 def lab(sim,method='average'):
  return linkage(squareform(np.clip(1-sim,0,2),checks=False),method=method)
 tree=lab(sim0)
 g0=fcluster(tree,.72,criterion='distance')
 p=exact(g0)
 ref=p.argmax(1)
 scores={'base':w@(gt==ref)}
 aris={'base':adjusted_rand_score(G[ix],g0)}
 chosen={'base':ref}
 def want(k):return selected is None or k in selected
 for a in [0,.2,.45,.7,1.]:
  for method in ('average','complete'):
   if selected and not any(k.startswith(f'C:{a}:{method}:') for k in selected):continue
   dend=lab((1-a)*sim0+a*learned,method)
   for d in [.42,.5,.56,.6,.64,.68,.7,.72,.74,.76,.8,.84,.88,.92]:
    k=f'C:{a}:{method}:{d}'
    if not want(k):continue
    g=fcluster(dend,d,criterion='distance')
    aris[k]=ari(g)
    pred=exact(g).argmax(1)
    scores[k]=w@(gt==pred)
    if selected:chosen[k]=pred
 top=np.argsort(-p,axis=1)[:,:2]
 close=(np.sort(top,axis=1)==[7,8]).all(1)
 margin=p[:,7]-p[:,8]
 mask=np.flatnonzero(close)
 gates=[.4,.9,1.6,3.,100.]
 weights=[.1,.25,.5,1.,1.8,3.]
 if not selected:
  gnames=[k for k in z if k.startswith('g_')]
  Z=np.stack([z[k][mask] for k in gnames])
  if len(mask):
   Z=Z/Z.std(1,keepdims=True).clip(1e-5)
   ans=np.where(margin[mask]+Z[:,None,:]*np.array(weights)[None,:,None]>=0,7,8)
   dif=(ans==gt[mask]).astype(float)-(ref[mask]==gt[mask])
   gains=(dif*w[mask])@(np.abs(margin[mask])[:,None]<=np.array(gates))
  else:gains=np.zeros((len(gnames),len(weights),len(gates)))
  scores.update({f'G:{k}:{g}:{h}':scores['base']+gains[u,l,j] for u,k in enumerate(gnames) for j,g in enumerate(gates) for l,h in enumerate(weights)})
 for name in (z if selected else []):
  if not name.startswith('g_'):continue
  if selected and not any(k.startswith('G:'+name+':') for k in selected):continue
  delta=z[name]/(max(np.std(z[name][mask]),.00001) if len(mask) else 1.)
  for gate in [.4,.9,1.6,3.,100.]:
   for weight in [.1,.25,.5,1.,1.8,3.]:
    k=f'G:{name}:{gate}:{weight}'
    if not want(k):continue
    m=mask[np.abs(margin[mask])<=gate]
    pr=np.where(margin[m]+weight*delta[m]>=0,7,8)
    scores[k]=scores['base']+w[m]@((pr==gt[m]).astype(int)-(ref[m]==gt[m]))
    if selected:
     chosen[k]=ref.copy();chosen[k][m]=pr
 views=['mask0.08','mask0.65','edge0.08','edge0.65','punct0.08','punct0.65','trees','rob','dist']
 for name in views:
  for alpha in [.025,.05,.1,.2,.35,.6]:
   k=f'I:{name}:{alpha}'
   if not want(k):continue
   pred=(p+alpha*z[name]).argmax(1)
   scores[k]=w@(gt==pred)
   if selected:chosen[k]=pred
 if selected:
  pred=ref.copy()
  for prefix in ['C','I','G']:
   k=selected[prefix]
   if k=='base':continue
   if prefix=='C':pred=chosen[k].copy()
   else:
    use=(chosen[k]!=ref)&(pred==ref)
    pred[use]=chosen[k][use]
  preds=np.stack([ref]+[chosen[selected[k]] for k in ['G','C','I']]+[pred,chosen[selected['ARI']]])
  assert all(np.isclose(scores[selected[k]],w@(preds[i]==gt)) for i,k in enumerate(['G','C','I'],1))
  np.savez(F/('outer_'+z['key']+'_'+str(z['rep'])+'_'+z['scene']+'.npz'),ix=ix,pred=preds)
  return [(w@(v==gt)) for v in preds]+[aris['base'],aris[selected['C']],aris[selected['ARI']]]
 return scores,aris
def run():
 rows=[]
 with ThreadPoolExecutor(5) as pool:
  for i in range(5):
   keys=[f'{i}-{k}' for k in range(3)]
   assert all(not set(G[foldlist18[k][1]])&set(G[foldlist18[str(i)][1]]) for k in keys)
   data=list(pool.map(predict,((z,None) for key in keys for z in batch(key,0))))
   d=pd.DataFrame([x[0] for x in data])
   a=pd.DataFrame([x[1] for x in data])
   gain=d.sub(d.base,axis=0)
   rank=gain.mean()-.2*gain.std()
   lock={}
   for family in ['G','C','I']:
    candidates=rank[rank.index.str.startswith(family+':')]
    lock[family]=candidates.idxmax()
   lock['ARI']=a.drop(columns='base').mean().idxmax()
   pd.DataFrame(dict(mean=gain.mean(),std=gain.std(),criterion=rank,ari=a.mean())).to_csv(F/f'inner{i}.csv')
   (F/f'lock{i}.json').write_text(json.dumps(lock))
   log('selected',i,len(d.columns),lock)
   work=[z for rep in range(3) for z in batch(str(i),rep)]
   for z,vals in zip(work,pool.map(predict,((z,listlock(lock)) for z in work))):
    rows.append([seed,i,z['rep'],z['scene'],*vals])
   pd.DataFrame(rows,columns=['seed','fold','rep','scene','base','gemini','cluster','independent','combined','ari_choice','ari0','ariC','ariBest']).to_csv(F/'outer.csv',index=False)
 log('done')
class listlock(dict):
 def __contains__(self,k):return k in self.values()
 def __iter__(self):return iter(self.values())
foldlist18={k:(a,b) for k,a,b in splits()}
if __name__=='__main__':run()
