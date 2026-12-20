from search18 import *
from sklearn.metrics import balanced_accuracy_score
root=Path('fusion/research19')
sources=sys.argv[2:]
out=root/('_'.join(sources)+'_'+str(seed))
out.mkdir(exist_ok=True)
features={}
for name in sources:
 with load(root/(name+'.npz')) as f:
  assert np.array_equal(f['ids'],tr.id.values) and np.isfinite(f['x']).all()
  features[name]=f['x'].astype(float)
features['roberta']=ft.robot[:,:768].astype(float)
family=np.array([s.split('-')[0] for s in names])
cfg=[(z,c,gate,w,agree) for z in list(features)+['mean'] for c in [.1,1.,10.] for gate in [.15,.35,.7,1.4,100.] for w in [.05,.15,.35,.7,1.5] for agree in ['all','family','gemini','strict']]
def model(a,b):
 heads={}
 for name,x in features.items():
  sc=StandardScaler().fit(x[a])
  zz=normalize(sc.transform(x).clip(-5,5))
  K=zz[a]@zz[a].T;B=zz[b]@zz[a].T
  for c in [.1,1.,10.]:
   heads[name,c]=norm(B@solve(K+c*np.eye(len(a)),Y[a],assume_a='pos'))
 for c in [.1,1.,10.]:
  heads['mean',c]=np.mean([heads[k,c] for k in features],0)
 return heads
def one(key):
 a,b=foldlist18[key]
 assert not set(G[a])&set(G[b])
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 f=out/f'pred{key}.npz'
 if not f.exists():
  h=model(a,b)
  np.savez(f,**{n+'_'+str(c):v for (n,c),v in h.items()},ix=b)
 with load(f) as fz:
  assert np.array_equal(fz['ix'],b)
  h={k:fz[k] for k in fz.files if k!='ix'}
 standalone={k:ba(y[b],v.argmax(1)) for k,v in h.items()}
 results=[]
 for rep in range(1 if '-' in key else 3):
  for z in batch(key,rep):
   ix=z['ix'];t=y[ix];w=1/(18*np.bincount(t)[t])
   T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
   sim=.55*(T@T.T).toarray()+.45*ft.kernels['semantic'][np.ix_(ix,ix)]
   g=fcluster(linkage(squareform(np.clip(1-sim,0,2),checks=False),method='average'),.72,criterion='distance')
   raw=.65*(q[ix]+.5*z['atlas']+.25*z['deb'])
   p=log_softmax(raw,axis=1)
   for j in np.unique(g):
    m=np.flatnonzero(g==j)
    if 2<=len(m)<=18:p[m]=np.log(post(raw[m]).clip(1e-25))
   u,v=np.argsort(-p,axis=1)[:,:2].T
   idx=np.arange(len(ix))
   gap=p[idx,u]-p[idx,v]
   same=family[u]==family[v]
   masks=np.array([np.ones_like(same),same,((u==7)&(v==8))|((v==7)&(u==8)),same])
   gain=w*((t==v).astype(int)-(t==u))
   pred=[];scores=[]
   for name,c in itertools.product(list(features)+['mean'],[.1,1.,10.]):
    hh=h[name+'_'+str(c)][loc[ix]]
    diff=hh[idx,v]-hh[idx,u]
    masks[3]=same&(hh.argmax(1)==v)&(diff>1.)&~np.isin(family[u],['glm','gpt','kimi'])
    valid=(gap<np.array([.15,.35,.7,1.4,100.])[:,None,None,None])&(gap<np.array([.05,.15,.35,.7,1.5])[:,None,None]*diff)&masks
    valid=valid.reshape(-1,len(t))
    scores.extend(valid@gain)
    if '-' not in key:pred.append(valid)
   results.append((z['scene'],scores))
   if '-' not in key:
    choices=np.concatenate(pred)[locked[key]]
    ans=np.where(choices,v,u)
    assert all(abs(ba(t,r)-ba(t,u)-scores[j])<1e-10 for r,j in zip(ans,locked[key]))
    with load(F/f'outer_{key}_{rep}_{z["scene"]}.npz') as ref:
     assert np.array_equal(ix,ref['ix']) and np.array_equal(u,ref['pred'][0])
    np.savez(out/f'check_{key}_{rep}_{z["scene"]}.npz',ix=ix,ref=u,pred=ans)
 return pd.DataFrame([x for _,x in results],index=[k for k,_ in results]).groupby(level=0).mean(),standalone
locked={}
if __name__=='__main__':
 with ThreadPoolExecutor(4) as pool:
  d=list(pool.map(one,[f'{i}-{j}' for i in range(5) for j in range(3)]))
  labels=list(features)+['mean','best','strict']
  for i in range(5):
   frame=pd.concat([x[0] for x in d[i*3:i*3+3]])
   score=frame.mean()-.30*frame.std()
   locked[str(i)]=[int(score[[j for j,c in enumerate(cfg) if c[0]==k or k=='best' or (k=='strict' and c[-1]=='strict')]].idxmax()) for k in labels]
   pd.DataFrame(dict(config=list(map(str,cfg)),mean=frame.mean(),criterion=score)).to_csv(out/f'dev{i}.csv')
  (out/'locks.json').write_text(json.dumps({k:[cfg[j] for j in ids] for k,ids in locked.items()},indent=2))
  log('locked',len(cfg))
  tests=list(pool.map(one,list(map(str,range(5)))))
  df=pd.concat([pd.DataFrame(v[0][locked[str(i)]].values,columns=labels,index=v[0].index).assign(fold=i) for i,v in enumerate(tests)])
  df.to_csv(out/'outer.csv')
  raw=pd.DataFrame([x[1] for x in tests]);raw.to_csv(out/'raw.csv')
  print('standalone',raw.mean().round(5).to_dict())
  print('gains',df.groupby('fold').mean().mean().round(6).to_dict())
  log('finished')
