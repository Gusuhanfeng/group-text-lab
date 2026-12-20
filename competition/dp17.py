from screen17 import *
# Pre-DP evaluation on development folds; reuse DP outputs across strengths.
def grid(v):
 z=base(v)
 x=delta(v)
 res={'base':v['pred']}
 for temp in [.48,.82,1.05]:
  res[f'T{temp}']=dp(temp*z,v)
 for name in ['stack0.025','multi','pairs1.0','rob','cat4','dynamic','nb','lm']:
  for w in ([-.15,.15] if name=='dynamic' else [.2,.5]):
   res[f'{name}_{w}']=dp(.65*z+w*x[name],v)
 f=np.exp(v['pred']).mean(0)
 for a in [.25,.55,.85]:
  odds=np.clip(f/np.quantile(f,.85)*.87,.05,.93)
  j=(v['size']>=3)&(v['size']<18)
  pred=dp(.65*z+a*np.log(odds/(1-odds)),v)-a*np.log(f*18)
  for gate in [.1,.2,.25]:
   res[f'prior_{a}_{gate}']=np.where((j&(f.std()/f.mean()>gate))[:,None],pred,v['pred'])
 return res
def eval2(t):
 key,v=prep(t)
 res=grid(v)
 return key,{k:(val.argmax(1)==v['truth'])@v['w'] for k,val in res.items()}
if __name__=='__main__':
 with ThreadPoolExecutor(6) as pool:
  scores=pd.DataFrame(mapping(pool,eval2,(t for i in range(5) for t in batches(i,0))))
 diff=scores-scores.loc['base']
 avg=diff.T.groupby([x.split('_')[-1] for x in diff.columns]).mean().T
 avg['min']=avg.min(axis=1)
 avg['mean']=diff.mean(axis=1)
 avg['criteria']=avg['mean']+.35*avg['min']
 avg.sort_values('criteria',ascending=False).to_csv(folder/'dp_development.csv')
 best=avg.criteria.idxmax()
 (folder/'dp_locked.txt').write_text(best)
 log('DP best',best,avg.loc[best].to_dict())
