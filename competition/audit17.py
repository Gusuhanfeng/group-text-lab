from screen17 import *
import itertools
# Compare optimized DP against all valid assignments on tiny groups.
rng=np.random.default_rng(321)
for n,k in [(1,4),(3,4),(4,4)]:
 z=rng.normal(size=(n,k));pr=np.zeros_like(z)
 for cols in itertools.permutations(range(k),n):
  idx=np.arange(n),cols
  pr[idx]+=np.exp(z[idx].sum())
 np.testing.assert_allclose(post(z),pr/pr.sum(1,keepdims=True))
for bad in (np.full((2,2),np.nan),np.zeros((3,2)),np.zeros((1,19))):
 try: post(bad)
 except ValueError:continue
 raise AssertionError('bad DP input accepted')
assert len(np.unique(G[dev]))==105 and len(np.unique(G[hold]))==45
assert np.array_equal(np.sort(np.concatenate([b for a,b in foldlist[:5]])),dev)
for i in range(6):
 with load(folder/f'fold{i}.npz') as z:
  assert np.array_equal(z['ix'],foldlist[i][1]) and all(np.isfinite(arr).all() for arr in z.values())
cs=json.loads((folder/'locked.json').read_text())
for key,v in map(prep,batches(0,0)):
 pred,score=calc(v,cs)
 e=delta(v)
 for i,c in enumerate(cs):
  # Independent float64, unbatched decision and sklearn metric.
  ans=(v['pred']+sum(w*e[k] for k,w in c.items())).argmax(1)
  assert np.array_equal(ans,pred[i])
  assert abs(score[i]-ba(v['truth'],ans))<1e-10
print('DP enumeration, invalid inputs, fold separation, finite features and 252 reference comparisons OK')
