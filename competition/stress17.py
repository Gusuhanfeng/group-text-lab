from screen17 import *
def stress(t):
 key,v=prep(t)
 basez=.65*base(v)
 p=v['pred']
 sizes=v['size'][:,None]
 gain=np.clip((18-sizes)/14,0,1)
 def evalp(p):return (p.argmax(1)==v['truth'])@v['w']
 # Approximate competition-style competing votes without the unpublished hidden-split latents.
 def run(mode):
  soft=log_softmax(basez,axis=1)
  for j in v['groups']:
   if len(j)<6:continue
   u=soft[j]
   for step in range(5):
    a=np.log(np.clip(1-np.exp(u),1e-6,1))
    u=log_softmax(basez[j]+a.sum(axis=0)-a,axis=1)
   soft[j]=u
  def combine(weight):
   w=np.where((sizes>=6)&(sizes<=18),weight,1.)
   return np.log(np.maximum(np.exp(p)*w+(1.-w)*np.exp(soft),1e-30))
  ref=evalp(combine(.5))
  return [ref,evalp(combine(.5+.2*gain))-ref,evalp(combine(.5-.2*gain))-ref,evalp(p)-ref]
 orig=evalp(p)
 return key,[orig,evalp(p+.2*gain*(p-basez))-orig,*run('soft')]
def gen():
 for i in range(6):
  for key,v in batches(i,1):
   yield key,v
   rng=np.random.default_rng(i+5431)
   # Deliberate misgrouping; no changes to data or model scores.
   for rate in [.1,.25]:
    ix=np.arange(len(v['ix']))
    j=rng.choice(ix,int(len(ix)*rate),replace=False)
    ix[j]=rng.permutation(j)
    yield key+f'_{rate}',dict(v,groups=[ix[g] for g in v['groups']],size=v['size'][np.argsort(ix)])
if __name__=='__main__':
 with ThreadPoolExecutor(5) as pool:
  a=mapping(pool,stress,gen())
 df=pd.DataFrame.from_dict(a,orient='index',columns=['exact','adaptive','mix','more_exact','less_exact','exact_only'])
 df['noise']=[s.split('_')[3] if len(s.split('_'))>3 else '0' for s in df.index]
 df['split']=['test' if s[0]=='5' else 'dev' for s in df.index]
 df.to_csv(folder/'stress.csv')
 print(df.groupby(['split','noise']).mean().round(5).to_string())
 log('stress done')
