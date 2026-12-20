from screen17 import *
cs=json.loads((folder/'locked.json').read_text())
best=(folder/'dp_locked.txt').read_text()
assert best=='stack0.025_0.5', 'Check the locked pre-DP choice before running'
names2=[json.dumps(c,sort_keys=True) for c in cs]+['preDP_Stack','joint']
def run(t):
 key,v=prep(t)
 p,s=calc(v,cs)
 pre=dp(.65*base(v)+.5*delta(v)['stack0.025'],v)
 extra=pre+.25*delta(v)['pairs1.0']-.15*delta(v)['dynamic']
 pred=np.vstack([p,pre.argmax(1),extra.argmax(1)]).astype('uint8')
 ix=v['ix'];w=v['w']
 assert len(np.unique(ix))==len(ix) and not np.isin(ix,dev).any()
 np.savez(folder/f'test_{key}.npz',pred=pred,ix=ix,w=w)
 return key,(pred==y[ix])@w
if __name__=='__main__':
 with ThreadPoolExecutor(5) as pool:
  scores=pd.DataFrame(mapping(pool,run,(t for rep in range(8) for t in batches(5,rep))))
 assert scores.shape==(len(names2),49)
 scores.index=names2
 scores.to_csv(folder/'test_scores.csv')
 scenes=[key.split('_')[-1] for key in scores.columns]
 diff=scores-scores.iloc[0]
 avg=diff.T.groupby(scenes).mean().T
 avg['mean']=avg.mean(axis=1)
 counts=np.zeros((len(cs)+2,45))
 for key in scores:
  with load(folder/f'test_{key}.npz') as d:
   ix,pred,w=d['ix'],d['pred'],d['w']
  assert np.allclose(scores[key],[(np.bincount(y[ix],weights=r==y[ix])/np.bincount(y[ix])).mean() for r in pred])
  assert np.all(np.isin(ix,hold))
  hit=(pred==y[ix]).astype(float)
  idx=np.searchsorted(np.unique(G[hold]),G[ix])
  for i,h in enumerate(hit-hit[0]):
   counts[i]+=np.bincount(idx,weights=h*w,minlength=45)/scenes.count(key.split('_')[-1])/7
 assert np.allclose(counts.sum(1),avg['mean'])
 # Resample prompt contributions together across all scenarios, keeping class weights fixed.
 weights=np.random.default_rng(669).multinomial(45,np.ones(45)/45,size=10000)
 avg['low'],avg['high']=np.quantile(counts@weights.T,[.025,.975],axis=1)
 avg.to_csv(folder/'test_summary.csv')
 print('baseline',scores.iloc[0].groupby(scenes).mean().to_dict())
 print(avg.iloc[[1,2,3,4,-2,-1]].round(5).to_string())
 print(avg.nlargest(6,'mean')[['mean','low','high']])
 log('verified')
