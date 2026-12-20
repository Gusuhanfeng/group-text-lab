from pathlib import Path
s=Path('grid26.py').read_text()
s=s[:s.index('for k in [\'cold4')] + """
signals={'old15':old*.15,'old35':old*.35,'old60':old*.6,'mix35':mix*.35}
out=d/('confirm'+str(seed));out.mkdir(exist_ok=True)
def one(key):
 a,b=foldlist18[key]
 for f in Path('fusion/local25').glob(f'stress{seed}_{key}_*.npz'):
  with load(f) as z:ix,g,p,ref=z['ix'],z['g'],z['p'],z['ref']
  assert np.isin(ix,b).all()
  u=p.argmax(1);preds=[]
  groups=[np.flatnonzero(g==h) for h in np.unique(g)]
  def grouped(s):
   h=log_softmax(s,axis=1)
   for m in groups:
    if 2<=len(m)<=18:h[m]=np.log(post(s[m]).clip(1e-25))
   return h
  h0=grouped(p)
  for k,signal in signals.items():
   h=p+grouped(p+signal[ix])-h0
   r=h.argmax(1);r[u!=ref]=ref[u!=ref];preds.append(r)
  np.savez(out/('new_'+f.name),ix=ix,ref=ref,pred=preds,cols=list(signals),count=np.zeros(len(preds)))
with ThreadPoolExecutor(3) as pool:list(pool.map(one,map(str,range(5))))
"""
Path('confirm26.py').write_text(s)
Path('verify26.py').write_text(Path('verify25.py').read_text().replace("d.glob('methods*/new_","Path('fusion/local26').glob('confirm*/new_").replace("d/'new","Path('fusion/local26')/'new"))
