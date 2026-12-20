from screen17 import *
def build(t):
 key,v=t
 ix=v['ix'];z=.65*base(v)
 M=mini[ix]@mini[ix].T
 def tf(**kw):
  a=TfidfVectorizer(sublinear_tf=True,**kw).fit_transform(X[ix]);return (a@a.T).toarray()
 A=tf(stop_words='english')
 B=tf(analyzer='char_wb',ngram_range=(3,4),min_df=2)
 # identical groups across thresholds share one exact DP
 cache={}
 def score(clusters):
  preds=z.argmax(1)
  for g in np.unique(clusters):
   j=np.flatnonzero(clusters==g)
   if 2<=len(j)<=18:
    k=tuple(j)
    if k not in cache:cache[k]=post(z[j]).argmax(1)
    preds[j]=cache[k]
  return (preds==v['truth'])@v['w']
 scores={'base':score0(v,z)}
 for w,h in [(.55,0),(.35,0),(.7,0),(.5,.15),(.25,.25),(.15,.45)]:
  dist=np.clip(1-w*A-h*B-(1-w-h)*M,0,2)
  for method in ['average','complete']:
   link=linkage(squareform(dist,checks=False),method=method)
   for thresh in [.57,.61,.65,.68,.7,.72,.74,.76,.78,.81,.84]:
    name=f'{method}_{w}_{h}_{thresh}'
    if freeze is not None and name not in freeze:continue
    scores[name]=score(fcluster(link,thresh,criterion='distance'))
 return key,scores
def score0(v,z):return (dp(z,v).argmax(1)==v['truth'])@v['w']
freeze=None
if __name__=='__main__':
 for part in ['dev','test']:
  with ThreadPoolExecutor(6) as pool:
   items=(t for i in (range(5) if part=='dev' else [5]) for rep in range(2 if part=='dev' else 8) for t in batches(i,rep))
   df=pd.DataFrame(mapping(pool,build,items))
  if part=='dev':assert np.allclose(df.loc['base'],df.loc['average_0.55_0_0.72'])
  avg=(df-df.loc['base']).T.groupby([x.split('_')[-1] for x in df]).mean().T
  avg['min']=avg.min(axis=1);avg['mean']=avg.iloc[:,:7].mean(axis=1)
  avg['criteria']=avg['mean']+.35*avg['min']
  avg=avg.sort_values('criteria',ascending=False)
  avg.to_csv(folder/f'cluster_{part}.csv')
  df.to_csv(folder/f'cluster_raw_{part}.csv')
  if part=='dev':
   freeze=avg.drop(index='base').head(3).index.tolist()
   (folder/'cluster_lock.json').write_text(json.dumps(freeze))
  log(part,avg.head(4).round(5).to_string())
