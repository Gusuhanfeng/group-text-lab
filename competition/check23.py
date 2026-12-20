from fusion23 import *
from qa_eval import post
from pathlib import Path
import pandas as pd
rng=np.random.default_rng(42)
n=90;z=rng.normal(size=(n,18));g=np.arange(n)//5;deb=rng.normal(size=z.shape)
p=np.argsort(-z,axis=1)[:,:2];current=p[:,0];ix=np.arange(2,n)
locked=np.arange(n)<2
def run(z,g,deb,r):
 pairs=p[r];gap=z[r,pairs[:,0]]-z[r,pairs[:,1]]
 return revise(z,g,deb,r,pairs,gap,np.zeros(len(r)),current,current,locked,post)
out,stats=run(z,g,deb,ix);assert np.array_equal(out[:2],current[:2])
assert np.isin(out,np.arange(18)).all()
assert np.array_equal(run(z,np.arange(n),deb,ix)[0],current)
z[:,4]+=7
assert adjust(z,g,deb,post)[2]
for bad in [np.full_like(deb,np.nan),deb[:1]]:
 try:adjust(z,g,bad,post)
 except ValueError:pass
 else:raise AssertionError()
try:run(z,g,deb,np.arange(n))
except ValueError:pass
else:raise AssertionError()
print('checks ok',stats)
