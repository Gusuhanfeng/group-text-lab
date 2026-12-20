from rapid17 import *
from scipy.special import softmax,log_softmax,logsumexp
D=Path('fusion/local28')
A=Path('fusion/local27')
native=load(A/'native.npz')['plain']
fam=np.array([n.split('-')[0] for n in names])
fs=[np.where(fam==f)[0] for f in np.unique(fam)]
skip=np.array([n.startswith(('glm-','gpt-','kimi-')) for n in names])
assert len(fs)==6
def centered(z):
 p=softmax(z,axis=1)
 return z-(p*z).sum(1,keepdims=True)
def preserve(z,add):
 e=z+add
 for a in fs:
  e[:,a]+=logsumexp(z[:,a],1,keepdims=True)-logsumexp(e[:,a],1,keepdims=True)
  assert np.allclose(logsumexp(e[:,a],1),logsumexp(z[:,a],1))
 return e
# Train on provider-specific responses only, grouped by prompt.
def fitpair(job):
 seed,k=job
 with load(f'fusion/nested18/{seed}/{k}.npz') as z:a,b=z['train'],z['ix']
 assert not set(G[a])&set(G[b])
 with load(A/f'fold{seed}_{k}.npz') as z:assert np.array_equal(b,z['b']);v=z['votes'];svc=z['svc']
 pair={}
 for C in [.001,.01,.1,1]:
  for mode in ['likelihood','all']:
   h=np.zeros((len(b),18))
   for ids in fs:
    if len(ids)<2:continue
    train=a[np.isin(y[a],ids)]
    cols=[center(L[:,ids]),center(S[:,ids]),center(q[:,ids]),center(native[:,ids])]
    if mode=='all':cols.extend([aux,L,S])
    z=np.column_stack(cols)
    x=StandardScaler().fit(z[train]).transform(z).clip(-5,5)
    model=LogisticRegression(C=C,max_iter=700).fit(x[train],y[train])
    assert np.array_equal(model.classes_,ids)
    h[:,ids]=model.predict_log_proba(x[b])
   pair[mode+str(C)]=h
 np.savez(D/f'heads{seed}_{k}',ix=b,**pair)
 log(seed,k)
jobs=list(itertools.product([18031,18079],range(5)))
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:list(pool.map(fitpair,jobs))
