from joint33 import *
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd,json
from contextlib import redirect_stdout
import io
with TemporaryDirectory() as path,redirect_stdout(io.StringIO()):
 f=Path(path)/'grp.npz';rng=np.random.default_rng(128)
 labels=['glm-a','kimi-a','gpt-a']+[str(x) for x in range(15)]
 for trial in range(100):
  n=210
  data=pd.DataFrame(dict(id=np.arange(n).astype(str),text=['s']*n))
  g=rng.integers(0,24,size=n);np.savez(f,ids=data.id.to_numpy(str),groups=g)
  z=rng.normal(size=(n,18));cur=z.argmax(1);cur[:10]=1
  protected=rng.random(n)<.25
  h,p=correct33(data,labels,z,cur,protected,f,lambda *_:True)
  expected=z.copy()
  for j in np.unique(g):
   rows=np.flatnonzero(g==j)
   if 2<=len(rows)<=18:
    v=np.log1p(-softmax(z[rows],1).clip(0,.9999))
    expected[rows]+=np.maximum(v.sum(0)-v,-4.)
  frozen=protected|(cur!=z.argmax(1))|(z.argmax(1)<3)|(expected.argmax(1)<3)
  assert np.allclose(h,np.where(frozen[:,None],z,expected)) and np.all(p[frozen]==cur[frozen])
  assert np.all(p[~frozen]==expected.argmax(1)[~frozen])
  assert np.all(correct33(data,labels,z,cur,protected,f,lambda *_:False)[1]==cur)
 try:correct33(data.iloc[::-1],labels,z,cur,protected,f,lambda *_:True)
 except AssertionError:pass
 else:raise AssertionError()
 for bad in [np.ones((5,17)),np.full((5,18),np.nan)]:
  try:adjust(bad,np.arange(5))
  except ValueError:pass
  else:raise AssertionError()
print('100 randomized comparisons OK; row mismatch, nonfinite and invalid width rejected')
