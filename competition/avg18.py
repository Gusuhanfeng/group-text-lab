from search18 import *
def run2(task):
 key,opts=task
 rows=[]
 for rep in range(1 if '-' in key else 3):
  for z in batch(key,rep):
   ix=z['ix'];gt=y[ix]
   w=1/(18*np.bincount(gt)[gt])
   T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
   sim=.55*(T@T.T).toarray()+.45*ft.kernels['semantic'][np.ix_(ix,ix)]
   raw=.65*(q[ix]+.5*z['atlas']+.25*z['deb'])
   def solve_dp(s,t):
    g=fcluster(linkage(squareform(np.clip(1-s,0,2),checks=False),method='average'),t,criterion='distance')
    p=log_softmax(raw,axis=1)
    for h in np.unique(g):
     j=np.flatnonzero(g==h)
     if 2<=len(j)<=18:p[j]=np.log(post(raw[j]).clip(1e-25))
    return p
   p=solve_dp(sim,.72)
   models=[solve_dp(sim,.685),solve_dp(sim,.765),solve_dp(.55*sim+.45*expit(z['related']-2),.72)]
   consensus=np.mean([m-p for m in models],axis=0).clip(-2,2)
   features=np.mean([z[k] for k in ['mask0.65','punct0.65','edge0.65','dist','rob','trees']],axis=0)
   score=np.zeros_like(p)
   top=np.argsort(-p,axis=1)[:,:2]
   mask=(np.sort(top,axis=1)==[7,8]).all(1)
   if mask.sum()>1:
    signals=np.stack([z[k][mask] for k in z if k.startswith('g_')])
    vote=np.clip(signals/signals.std(1,keepdims=True).clip(1e-4),-2,2).mean(0)
    score[mask,7]=vote/2;score[mask,8]=-vote/2
   eff=np.stack([score,features,consensus])
   pred=np.concatenate([(p+np.einsum('ij,jkl->ikl',o,eff)).argmax(2) for o in np.array_split(opts,1+len(opts)//60)])
   if '-' not in key:
    np.savez(F/f'avg_{key}_{rep}_{z["scene"]}.npz',ix=ix,pred=pred)
   rows.append((z['scene'],(pred==gt)@w))
 return pd.DataFrame([v for k,v in rows],index=[k for k,v in rows]).groupby(level=0).mean()
cfg=np.array(list(itertools.product([0,.05,.1,.2,.3,.5,.7,1,1.4],[0,.025,.05,.1,.15,.25,.4],[0,.1,.2,.35,.5,.7,1.])))
def task_inner(k):return run2((k,cfg))
with ThreadPoolExecutor(5) as pool:
 d=list(pool.map(task_inner,[f'{i}-{j}' for i in range(5) for j in range(3)]))
 choices=[]
 for i in range(5):
  a=pd.concat(d[i*3:i*3+3])
  diff=a.sub(a[0],axis=0)
  quality=diff.mean()-.35*diff.std()
  best=int(quality.idxmax())
  choices.append((str(i),cfg[[0,best]]))
  pd.DataFrame(dict(config=list(map(str,cfg)),mean=diff.mean(),sd=diff.std(),rank=quality)).to_csv(F/f'avg_dev{i}.csv')
  log('locked',i,cfg[best])
 tests=list(pool.map(run2,choices))
 df=pd.DataFrame([x[1]-x[0] for x in tests])
 df.to_csv(F/'avg.csv')
 print(df.mean(axis=1).values,df.mean().mean())
