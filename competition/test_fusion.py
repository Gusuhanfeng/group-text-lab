import tempfile,sys,json,itertools
from unittest.mock import patch
from qa_eval import *
import fusion.rules as rules
sys.modules['rules_fusion']=rules
sys.modules['dp_fusion']=sys.modules['qa_eval']
from fusion import worker
nb=json.loads(Path('fusion/exact_atlas.ipynb').read_text('utf8'))
try:
 import nbformat
 nbformat.validate(nb)
 print('schema passed')
except ImportError: print('schema package absent')
assert len(set(c['id'] for c in nb['cells']))==46
for n,k in [(3,4),(4,5),(6,7)]:
 x=np.random.default_rng(7).normal(size=(n,k))
 u=np.zeros_like(x)
 for ii in itertools.permutations(range(k),n):
  key=np.arange(n),ii
  u[key]+=np.exp(x[key].sum())
 assert np.allclose(post(x),u/u.sum(1,keepdims=True))
for x in [np.full((3,18),np.nan),np.ones((19,18))]:
 try:post(x)
 except ValueError:continue
 raise AssertionError
with tempfile.TemporaryDirectory() as folder:
 p=Path(folder)
 tr.to_csv(p/'train.csv',index=False)
 te=tr.iloc[:90].copy()
 te.to_csv(p/'test.csv',index=False)
 names=enc.classes_[::-1].tolist()
 ll=pd.read_parquet('qa/oof_all.parquet').set_index('id').loc[te.id,['LL_'+s for s in names]].values
 z=np.load('qa/replay0.npz')['Qwen'][:90,::-1]
 old=z.argmax(1)
 old[0]=(old[0]+1)%18
 frame=pd.DataFrame({'id':te.id,'model':np.array(names)[old]})
 out=p/'submission.parquet'
 frame.to_parquet(out,index=False)
 ids=te.id.to_numpy(dtype='U')
 np.savez(p/'src.npz',ids=ids,labels=names[::-1],logits=z[:,::-1])
 groups=np.arange(90)//9
 np.savez(p/'group.npz',ids=ids,groups=groups)
 ix=dict(zip(te.text,range(90)))
 def reader(base,b,cfg,seq,classes,stop):
  return np.take_along_axis(ll[[ix[t] for t in seq]],classes,axis=1)
 real=np.load
 def loader(path,**kw):return real(p/'group.npz' if path=='/kaggle/temp/groups_fusion.npz' else path,**kw)
 with patch.object(worker,'assets',return_value=(Path('qa'),{'labels':names})),patch.object(worker,'read_pairs',side_effect=reader),patch.object(sys,'argv',['worker',str(p),str(out),str(p/'src.npz'),'unused','0']),patch.object(np,'load',side_effect=loader):
  worker.main()
  new=pd.read_parquet(out)
  assert new.id.equals(frame.id) and new.model[0]==frame.model[0]
  mask=frame.model.str.startswith(('glm-','gpt-'))
  assert frame.model[mask].equals(new.model[mask])
  np.savez(p/'group.npz',ids=ids[::-1],groups=groups)
  try:worker.main()
  except AssertionError:pass
  else:raise AssertionError
  assert pd.read_parquet(out).equals(new)
print('DP, invalid input, replayed LL, protected rows, IDs, atomic output passed')
