from pathlib import Path
s=Path('grid25.py').read_text()
s=s[:s.index('signals=')]+"""
from ot24 import correct
d=Path('fusion/local26')
old=stack.mean(0)
big=np.mean([norm(v) for v in dict(load(d/'largepred.npz')).values()],0)
assert len(load(d/'largepred.npz').files)==3
mix=(old+big)/2
signals={'old35':.35*old,'wide35':.35*big,'wide60':.60*big,'mix35':.35*mix,'mix60':.60*mix}
for k in ['cold4','warm0','warm2','warm4']:
 arr=np.zeros_like(q)
 for j in range(5):
  with load(d/f'lora{seed}_{j}.npz') as r:
   assert np.array_equal(r['ix'],foldlist18[str(j)][1])
   arr[r['ix']]=r[k]
 print(k,ba(y,arr.argmax(1)))
 signals[k]=.35*mix+.12*norm(arr)
labels=[]
for k in signals:labels.extend([k,k+'OT',k+'Delta'])
"""+s[s.index("out=d/"):]
s=s.replace("preds.append(pred)","""preds.append(pred)
   ot=correct(score,g,h,pred,(u!=ref))
   preds.append(ot)
   if k=='old35':
    base2=log_softmax(p,axis=1)
    for m in groups:
     if 2<=len(m)<=18:base2[m]=np.log(post(p[m]).clip(1e-25))
   more=p+signal[ix];delta=log_softmax(more,axis=1)
   for m in groups:
    if 2<=len(m)<=18:delta[m]=np.log(post(more[m]).clip(1e-25))
   r=(p+delta-base2).argmax(1);r[u!=ref]=ref[u!=ref];preds.append(r)""").replace("+list(signals)","+labels")
Path('grid26.py').write_text(s)
Path('audit26.py').write_text(Path('audit25.py').read_text().replace('local25','local26'))
