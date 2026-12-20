from ot24 import correct
from pathlib import Path
s=Path('replay23.py').read_text()
prefix=s[:s.index(' for path in sorted')]
mid=s[s.index('  rank='):s.index('  ok=stats')]
tail="""
  if stats['changed']<=.02*len(ix):ref=ans
  pred=correct(raw,g,p,ref,skip[u]|(ref!=u))
  t=y[ix];w=1/(18*np.bincount(t)[t])
  gain=w*((pred==t).astype(float)-(ref==t))
  np.savez(d/f"stress{seed}_{k}_{rep}_{z['scene']}.npz",ix=ix,ref=ref,pred=pred,g=g,p=p)
  rows23.append([seed,k,z['scene'],rep,w@(ref==t),gain.sum(),sum(gain>0),sum(gain<0)])
with ThreadPoolExecutor(4) as pool:list(pool.map(one23,map(str,range(5))))
df=pd.DataFrame(rows23,columns='seed fold scene rep ref gain fixed lost'.split())
assert len(df)==150
df.to_csv(d/f'stress{seed}.csv',index=False)
print(df.groupby('scene').gain.mean())
"""
exec(prefix.replace('rows23=[]',"rows23=[];d=Path('fusion/local25')")+"""
 for rep in range(57,62):
  for z in batch(k,rep):
   ix=z['ix']
   T=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
   sim=.55*(T@T.T).toarray()+.45*ft.kernels['semantic'][np.ix_(ix,ix)]
   g=fcluster(linkage(squareform(np.clip(1-sim,0,2),checks=False),method='average'),.72,criterion='distance')
   raw=.65*(q[ix]+.5*z['atlas']+.25*z['deb'])
   p=log_softmax(raw,axis=1)
   for j in np.unique(g):
    m=np.flatnonzero(g==j)
    if 2<=len(m)<=18:p[m]=np.log(post(raw[m]).clip(1e-25))
"""+'\n'.join(' '+r for r in (mid+tail.split('with ThreadPoolExecutor')[0]).splitlines())+'\nwith ThreadPoolExecutor'+tail.split('with ThreadPoolExecutor')[1])
