from screen17 import *
from tokenizers import Tokenizer
tok=Tokenizer.from_file('qa/qwen3token.json')
length=np.array([min(384,len(t.ids)+1) for t in tok.encode_batch(X[:N].tolist(),add_special_tokens=False)])
def dual(a,ix,old,weight):
 order=np.argsort(-old,axis=1)[:,:2]
 gap=np.take_along_axis(old,order,axis=1)@np.array([1,-1])
 result=old.argmax(1)
 for i,j in np.unique(order[gap<1.75],axis=0):
  if any(names[c].startswith(('glm-','gpt-','kimi-')) for c in (i,j)):continue
  selected=(order[:,0]==i)&(order[:,1]==j)&(gap<1.75)
  diff=(ll[:,j]-ll[:,i])*np.sqrt(length)
  u,v=diff[a[y[a]==i]],diff[a[y[a]==j]]
  delta=((diff[ix]-(u.mean()+v.mean())*.5)*(v.mean()-u.mean())/((v.var()+u.var())*.5+1e-8)).clip(-8,8)
  margin=gap-weight*delta
  result[selected&(margin<0)]=j
  if names[i].split('-')[0]!=names[j].split('-')[0]:continue
  l,r=ll[:,i],ll[:,j]
  x=np.c_[(r-l)*np.sqrt(length),(r+l)/2,np.log(length)]
  u,v=a[y[a]==i],a[y[a]==j]
  _,ii,jj=np.intersect1d(G[u],G[v],return_indices=True)
  p,t=x[u[ii]],x[v[jj]]
  cov=.25*(np.cov(p.T)+np.cov(t.T)+np.cov((p-t).T))
  w=np.linalg.solve(.55*cov+.45*np.diag(cov.diagonal()),t.mean(0)-p.mean(0))
  vote=((x[ix]-(p.mean(0)+t.mean(0))/2)@w).clip(-8,8)
  close=selected&(np.abs(margin)<=.35)
  result[close]=np.where((weight*vote)[close]>gap[close],j,i)
 return result
def run(t):
 key,v=prep(t)
 a=foldlist[int(key[0])][0]
 p=v['pred']
 gap=np.diff(np.sort(p,axis=1)[:,-2:],axis=1).ravel()
 ref=dual(a,v['ix'],p,.44)
 out={}
 for pivot in [.05,.25,.5]:
  for width in [.5,1.25]:
   for scale in [-.25,-.14,.14,.25]:
    name=f'{pivot}_{width}_{scale}'
    if chosen and name not in chosen:continue
    wt=.44+scale*np.clip((gap-pivot)/width,0,1)
    pred=dual(a,v['ix'],p,wt)
    out[name]=v['w']@((pred==v['truth']).astype(float)-(ref==v['truth']))
 return key,out
chosen=[]
for part in ['dev','test']:
 scores=pd.DataFrame(dict(run(t) for i in (range(5) if part=='dev' else [5]) for rep in range(1 if part=='dev' else 8) for t in batches(i,rep)))
 avg=scores.T.groupby([x.split('_')[-1] for x in scores]).mean().T
 avg['mean']=avg.mean(axis=1)
 avg=avg.sort_values('mean',ascending=False)
 avg.to_csv(folder/f'duel_{part}.csv')
 if part=='dev':chosen=avg.index[:3].tolist()
 log(part,avg.iloc[:3].round(6).to_string())
