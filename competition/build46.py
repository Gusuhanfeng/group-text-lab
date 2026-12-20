from pathlib import Path
s=Path('overnight45.py').read_text(encoding='utf8').replace('local45','local46')
s=s[:s.index('odds=')]+"""from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
odds=['V6','mutual8','mutual12','mutual17','mass12','weightRank','relative','guarded']
def regroup(cos,threshold):
 tree=linkage(squareform(np.clip(1-cos,0,2),checks=False),method='average')
 n=len(cos)
 clusters={i:[i] for i in range(n)}
 g=np.arange(n)
 for j,(a,b,dist,size) in enumerate(tree):
  if dist>1-threshold:break
  if size<=18:
   idx=clusters[int(a)]+clusters[int(b)]
   clusters[n+j]=idx
   g[idx]=n+j
 assert np.unique(g,return_counts=True)[1].max()<=18
 return g
"""+s[s.index('def run(job)'):]
s=s[:s.index('  same=np.zeros_like')]+"""  g=regroup(cos,[.70,.70,.74,.66][r])
  same=g[:,None]==g
"""+s[s.index('  mask='):]
s=s[:s.index('  for k in [8,17]')]+"""  for k in [8,12,17]:
   mutual=topk(k)
   add(T*mutual*mutual.T)
  add(T/np.maximum(1,T.sum(1,keepdims=True)/12))
  m=topk(12)
  add(T*(.25+.75*m*m.T))
  floor=np.maximum(.02,np.max(T,axis=1,keepdims=True)*.15)
  add(T*(T>=floor)*(T>=floor.T))
  add(T*((m&m.T)|same))
"""+s[s.index('  Z=np.stack'):]
s=s.replace('[50,100,150]','[50,150]')
compile(s,'overnight46.py','exec')
Path('overnight46.py').write_text(s,encoding='utf8')
