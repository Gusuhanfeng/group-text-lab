from search18 import *
root21=Path('fusion/mix21')/str(seed)
root21.mkdir(exist_ok=True)
def build(key):
 a,b=foldlist18[key]
 assert not set(G[a])&set(G[b])
 with load(F/f'{key}.npz') as f:
  assert np.array_equal(b,f['ix'])
  raw=.65*(q[b]+.5*f['atlas']+.25*f['deb'])
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 for f in Path('fusion/spec20').glob(f'b{seed}_{key}_*.npz'):
  path=root21/(f.stem.split('_',1)[1]+'.npz')
  if path.exists():continue
  with load(f) as z:ix,g,u=z['ix'],z['grp'],z['u']
  s=raw[loc[ix]];p=log_softmax(s,axis=1)
  for j in np.unique(g):
   m=np.flatnonzero(g==j)
   if 2<=len(m)<=18:p[m]=np.log(post(s[m]).clip(1e-25))
  assert np.array_equal(p.argmax(1),u)
  np.savez(path,ix=ix,g=g,p=p)
 log(key)
if __name__=='__main__':
 with ThreadPoolExecutor(4) as pool:list(pool.map(build,foldlist18))
