from rapid17 import *
from scipy.special import log_softmax
from functools import lru_cache
def batches(i,rep):
 with load(folder/f'fold{i}.npz') as f:z=dict(f)
 b=z['ix']; assert np.array_equal(b,foldlist[i][1])
 rng=np.random.default_rng(11930+100*i+rep)
 for scene in ['full','half','sparse','rare','family','vary','blocks']:
  if scene=='full' and rep:continue
  pr={'full':1.,'half':.55,'sparse':.3,'rare':rng.permutation([1.]*9+[.2]*9),'family':np.repeat(rng.permutation([.3,.5,.6,.75,.9,1]),[5,4,2,5,1,1]),'vary':rng.permutation(np.linspace(.3,1,18)),'blocks':1.}[scene]
  keep=np.ones(len(b),bool)
  for c in range(18):
   j=np.flatnonzero(y[b]==c)
   if scene=='blocks':
    if c==0:
     topic_ids=pd.factorize(G[b])[0]
     parity=rng.permutation(np.arange(topic_ids.max()+1))%2
     class_half=rng.permutation(18)%2
    keep[j]=(parity[topic_ids[j]]==class_half[c]) if rep else (topic_ids[j]%2==c%2)
   else:keep[rng.permutation(j)[max(1,round(len(j)*np.broadcast_to(pr,18)[c])):]]=False
  ix=b[keep]
  v={k:t[keep] for k,t in z.items()}
  T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
  D=np.clip(1-.55*(T@T.T).toarray()-.45*mini[ix]@mini[ix].T,0,2)
  clusters=fcluster(linkage(squareform(D,checks=False),method='average'),.72,criterion='distance')
  v['groups']=[np.flatnonzero(clusters==g) for g in np.unique(clusters) if 2<=np.sum(clusters==g)<=18]
  v['size']=np.bincount(clusters)[clusters]
  v['truth']=y[ix];v['w']=1/(18*np.bincount(y[ix])[y[ix]])
  assert np.isclose(v['w'].sum(),1)
  yield f'{i}_{rep}_{scene}',v
def dp(z,v):
 p=log_softmax(z,axis=1)
 for j in v['groups']:p[j]=np.log(post(z[j]).clip(1e-25))
 return p
def base(v):return v['q']+.5*v['ll0.1']+.25*v['deb']
def delta(v):
 z=base(v);a=v['ll0.1'];p=v['pred']
 # cache all residuals; selected pair classifiers are gated by the initial top two
 raw=norm(z)
 gap=np.diff(np.sort(p,axis=1)[:,-2:],axis=1)
 effects={'zero':np.zeros_like(p)}
 for k in ['cat4','cat6','stack0.025','stack0.1','stack0.4','rob','lm','nb','multi','deb','ll0.025','ll0.4']:
  effects[k]=norm(v[k])-raw
 effects['atlas']=center(a)
 effects['dynamic']=center(a)*np.clip(1-gap/3,0,1)
 effects['confidence']=center(a)*np.tanh(np.std(a,axis=1,keepdims=True)-1.5)
 effects['group']=center(p-.65*z)
 effects['adaptive']=effects['group']*np.clip((18-v['size'][:,None])/14,0,1)
 freq=np.exp(p).mean(0)
 effects['prior']=np.broadcast_to(-np.log(freq*18),p.shape)
 effects['gate']=effects['prior']*(freq.std()/freq.mean()>.20)
 top=np.sort(np.argsort(-p,axis=1)[:,:2],axis=1)
 for c in [.01,.1,1.]:
  allpairs=np.zeros_like(p)
  for k,(u,w) in enumerate(pairs):
   mask=(top==[min(u,w),max(u,w)]).all(1)&(gap.ravel()<1.6)
   effect=np.zeros_like(p)
   effect[mask,u]=v['p%d_%s'%(k,c)][mask]*.5
   effect[mask,w]=-effect[mask,u]
   effects[f'pair{k}_{c}']=effect
   allpairs+=effect
  effects['pairs'+str(c)]=allpairs
 return effects
def configs(keys):
 cfg=[{}]
 for k in keys[1:]:
  for w in [-.5,-.25,-.1,.05,.1,.2,.35,.55,.8,1.2]:cfg.append({k:w})
 rng=np.random.default_rng(88411)
 for _ in range(3200):
  cand={}
  for pool,weights in [
  (['stack0.025','stack0.1','stack0.4','cat4','cat6','multi'],[.1,.25,.5,.8,1.2]),
  (['rob','nb','lm','deb','multi','cat4'],[-.1,.05,.15,.3]),
  (['atlas','dynamic','confidence'],[-.3,-.15,.1,.25]),
  (['adaptive','group'],[-.4,-.2,.2,.5]),
  (['prior','gate'],[-.35,.2,.5,.85]),
  (['pairs0.01','pairs0.1','pairs1.0'],[-.1,.1,.25,.45])]:
   if rng.random()<.68:cand[str(rng.choice(pool))]=float(rng.choice(weights))
  cfg.append(cand)
 return list({json.dumps(c,sort_keys=True):c for c in cfg}.values())
def calc(v,cs):
 eff=delta(v)
 K=list(eff)
 mat=np.stack(list(eff.values())).astype('f').reshape(len(K),-1)
 weights=np.array([[c.get(k,0) for k in K] for c in cs],dtype='f')
 ref=v['pred'].astype('f')
 pred=np.concatenate([(ref+(w@mat).reshape(-1,*ref.shape)).argmax(2).astype('uint8') for w in np.array_split(weights,max(1,len(cs)//80))])
 return pred, (pred==v['truth'])@v['w']
def prep(t):
 key,v=t
 v['pred']=dp(.65*base(v),v)
 return key,v
def evaluate(t):
 key,v=t
 pred,score=calc(v,cs)
 return key,score
def mapping(pool,fun,seq):
 return dict(pool.map(fun,seq))
if __name__=='__main__':
 with ThreadPoolExecutor(5) as pool:
  assert all((folder/f'fold{i}.npz').is_file() for i in range(5)), 'Fit all five folds before screening'
  devdata=mapping(pool,prep,(t for i in range(5) for t in batches(i,0)))
  log('DP cached',len(devdata))
  cs=configs(list(delta(next(iter(devdata.values())))))
  scores=pd.DataFrame(mapping(pool,evaluate,devdata.items()))
  diff=scores-scores.iloc[0]
  avg=diff.T.groupby([x.split('_')[-1] for x in diff.columns]).mean().T
  metrics=avg.copy()
  metrics['mean']=avg.mean(axis=1);metrics['worst']=avg.min(axis=1)
  metrics['criteria']=metrics['mean']+.35*metrics.worst
  metrics['config']=[json.dumps(c,sort_keys=True) for c in cs]
  metrics['variant']=['+'.join(c) if len(c)<2 else 'mix' for c in cs]
  metrics.to_csv(folder/'screen.csv',index=False)
  scores.to_csv(folder/'screen_absolute.csv',index=False)
  print(metrics.nlargest(4,'criteria')[['mean','worst','config']].to_string(),flush=True)
  idx=[0]+metrics.nlargest(4,'criteria').index.tolist()+metrics.groupby('variant').criteria.idxmax().tolist()
  idx=list(dict.fromkeys(idx))
  (folder/'locked.json').write_text(json.dumps([cs[i] for i in idx],indent=2))
  log('screen',len(cs),'locked',len(idx))
