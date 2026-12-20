from prep21 import *
from fusion23 import revise
from tokenizers import Tokenizer
tok=Tokenizer.from_file('qa/qwen3token.json')
length=np.array([min(len(x.ids)+1,384) for x in tok.encode_batch(X[:N].tolist(),add_special_tokens=False)])
rows23=[]
def one23(k):
 a,b=foldlist18[k]
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 with load(F/f'{k}.npz') as z:B=z['deb']
 for path in sorted(root21.glob(k+'_*.npz')):
  with load(path) as z:ix,g,p=z['ix'],z['g'],z['p']
  rank=np.argsort(-p,axis=1)[:,:2];u,v=rank.T
  j=np.arange(len(ix));gap=p[j,u]-p[j,v]
  skip=np.array([n.startswith(('glm-','gpt-','kimi-')) for n in names])
  r=np.flatnonzero((gap<1.75)&~skip[u]&~skip[v])
  votes=np.zeros(len(ix))
  for l,h in np.unique(rank[r],axis=0):
   m=np.flatnonzero((u==l)&(v==h))
   feat=(ll[:,h]-ll[:,l])*np.sqrt(length)
   left,right=feat[a[y[a]==l]],feat[a[y[a]==h]]
   votes[m]=np.clip((feat[ix[m]]-(left.mean()+right.mean())/2)*(right.mean()-left.mean())/((left.var()+right.var())/2+1e-8),-8,8)
  ref=u.copy();ref[r]=np.where(.44*votes[r]>gap[r],v[r],u[r])
  ans,stats=revise(p,g,B[loc[ix]],r,rank[r],gap[r],votes[r],u,ref,skip[u],post)
  ok=stats['changed']<=.02*len(ix)
  t=y[ix];diff=((ans==t).astype(float)-(ref==t))/(18*np.bincount(t)[t])
  assert np.isclose(diff.sum(),ba(t,ans)-ba(t,ref))
  scene=path.stem.split('_')[-1]
  np.savez(Path('fusion/v23')/f'{seed}_{path.name}',ix=ix,ref=ref,ans=ans,ok=ok)
  rows23.append([seed,k,scene,len(ix),stats['changed'],ok,diff.sum(),diff.sum()*ok])
Path('fusion/v23').mkdir(exist_ok=True)
with ThreadPoolExecutor(4) as pool:list(pool.map(one23,map(str,range(5))))
df=pd.DataFrame(rows23,columns='seed fold scene size changes ok delta guarded'.split())
assert len(df)==95
df.to_csv(f'fusion/v23/{seed}.csv',index=False)
print(df.groupby('scene')[['delta','guarded','ok']].mean().to_string())
