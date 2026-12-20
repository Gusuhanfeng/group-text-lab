from pathlib import Path
s=Path('eval24.py').read_text()
prefix=s[:s.index('finger=')].replace('local24','local25')
part=s[s.index(' rec=[]'):s.index('  for k,h in heads.items()')]
tail=s[s.index("  features['keep']"):].replace("'finger','moe','bayes','tta','ot','cross','lora'","'ext','glm','gem','tok','read','dis','con','style','plain','both','mix'")
custom="""
ext=dict(load(d/'ext.npz'))
vec=np.load(d/'vec.npy')
stat=np.load(d/'stat.npy')
tf=load(d/'transfer.npz')
assert np.array_equal(tf['ids'],tr.id)
families={'glm':[0,9,10],'gem':[6,7,8]}
gates=[.1,.3,.75,1.5,100.]
weights=[.025,.05,.1,.2,.4,.8,1.5,3.]
sizes=[8,14,1000]
def one(key,sel=None):
 a,b=foldlist18[key];assert not set(G[a])&set(G[b])
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 heads={};limits={}
 with load(F/f'{key}.npz') as f:
  assert np.array_equal(b,f['ix'])
  A=f['atlas'];B=f['deb']
 for name in ['net','tok']:
  with load(d/f'{name}{seed}_{key}.npz') as z:
   assert np.array_equal(b,z['ix'])
   for k in z.files:
    if k!='ix':heads[k]=norm(z[k])
 for j,x in enumerate(np.split(vec,4,axis=1)+[stat]):
  Z=normalize(StandardScaler().fit(x[a]).transform(x).clip(-5,5))
  for alpha in [.2,2.]:
   heads[f'read{j}_{alpha}']=norm(Ridge(alpha=alpha).fit(Z[a],Y[a]).predict(Z[b]))
  if j in (1,3,4):
   for k,c in families.items():
    aa=a[np.isin(y[a],c)]
    for alpha in [.1,2.]:
     name=f'{k}ridge{j}_{alpha}'
     heads[name]=norm(Ridge(alpha=alpha).fit(Z[aa],Y[aa][:,c]).predict(Z[b]))
     limits[name]=c
 for k,c in dict(ext=list(range(18)),**families).items():
  for subset in ['both','all']:
   stack=[]
   for kind in ['word','char','shape']:
    name=k+kind+subset
    h=ext[('' if k=='ext' else k)+kind+subset][b]
    stack.append(norm(h))
    heads[name]=stack[-1];limits[name]=c
   heads[k+subset]=np.mean(stack,0);limits[k+subset]=c
  if k!='ext':
   h=tf['h'][:,c,:]
   assert (h<0).all()
   for name,x in [('avg',h.mean(2)),('median',np.median(h,2)),('one',h[:,:,0])]:
    x=center(x);heads['style'+k+name]=norm(x[b]-x[a].mean(0));limits['style'+k+name]=c
   heads[k+'blend']=heads[k+'both']+.3*heads[k+'ridge1_2.0']+.25*heads['tok12.0_0.35'][:,c]
   limits[k+'blend']=c
 heads['mix1']=heads['extall']+.35*heads['tok12.0_0.35']
 heads['mix2']=heads['extboth']+.3*heads['con8']+.2*heads['read1_2.0']
 for k,h in heads.items():
  assert np.isfinite(h).all()
  if k in limits and h.shape[1]!=18:
   z=np.zeros((len(b),18));z[:,limits[k]]=h;heads[k]=z
"""
middle="""
  for k,h in heads.items():
   add(k,h[ib])
   if k in limits:
    c=limits[k]
    features[k]*=np.isin(u,c)&np.isin(v,c)
  for name in ['avg','median','one']:
   features['style'+name]=sum(features.pop('style'+k+name) for k in families)
"""
Path('eval25.py').write_text(prefix+custom+part+middle+tail)
Path('audit25.py').write_text(Path('audit24.py').read_text().replace('local24','local25'))
