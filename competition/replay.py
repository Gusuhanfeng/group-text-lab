from pathlib import Path
import numpy as np
import pandas as pd
import json
for n in (73,74):
    r=Path(f'fusion/local{n}')
    grid=json.loads((r/'grid.json').read_text())
    with np.load(r/'counts.npz',allow_pickle=False) as f:
        data,hold=f['mc'],f['hold']
    assert data.shape==(2,5,len(grid)+3,150,18)
    dev=np.setdiff1d(np.arange(150),hold)
    def score(ids):
        totals=data[:,:,:,ids,:].sum(3)
        assert (totals[:,:,0]>0).all()
        return (totals[:,:,1:]/totals[:,:,:1]).mean(-1)
    d=score(dev)
    delta=d[:,:,2:]-d[:,:,1:2]
    quality=delta.mean((0,1))-.4*delta.std((0,1))
    v=score(hold)
    ref=pd.read_csv(r/'review.csv')
    for kind in ['cap','iter','style']:
        j=max((i for i,g in enumerate(grid) if g[0]==kind),key=lambda i:quality[i])
        assert grid[j] in json.loads((r/'selected.json').read_text())
        for i,name in enumerate(['LP22','V8']):
            diff=v[:,:,j+2]-v[:,:,i]
            row=ref[(ref.method==kind)&(ref.ref==name)].iloc[0]
            np.testing.assert_allclose([diff.mean(),*diff.mean(1),*diff.mean(0)],row[['mean','s1','s2','random','short','long','family','rare']].astype(float),atol=1e-10)
        print(n,grid[j],round(diff.mean(),7))
