from pathlib import Path
import pandas as pd,numpy as np
root=Path("fusion/v21_combined")
tr=pd.read_csv("data/train.csv")
labels=pd.factorize(tr.model,sort=True)[0]
d=pd.read_csv(root/"metrics.csv")
assert len(d)==405 and not d.duplicated(["seed","fold","rate","model"]).any()
for (seed,f,rate),rows in d.groupby(["seed","fold","rate"]):
 with np.load(root/f"{seed}_{f}_{rate}.npz") as t:
  y=t["y"]
  assert np.array_equal(y,labels[t["ix"]])
  for r in rows.itertuples():
   def metric(pred):
    return np.mean([(pred[y==i]==i).mean() for i in range(18)])
   assert abs(metric(t[r.model])-metric(t["baseline"])-r.delta)<1e-10
   assert np.sum(t[r.model]!=t["baseline"])==r.changes
z=d[d.model=="combined"]
print(z.groupby("rate").delta.mean(),z[z.rate!="rare"].delta.mean())
print(z.groupby("seed").delta.mean())
