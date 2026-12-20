"""CPU grid from the original competition CSV. No external model downloads."""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
from methods73 import style73
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import model

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--train",default="data/train.csv")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--folds",type=int,default=5)
    parser.add_argument("--C",nargs="+",type=float,default=[.25,1.,4.])
    parser.add_argument("--style",nargs="+",type=float,default=[0.,.15,.3])
    parser.add_argument("--out",default="runs/first")
    a=parser.parse_args()
    if a.workers<1 or a.folds<2 or not all(np.isfinite(x) and x>0 for x in a.C) or not all(0<=x<=1 for x in a.style):
        parser.error("invalid grid")
    df=pd.read_csv(a.train)
    if df.id.duplicated().any() or df[['text','model','prompt_id']].isna().any().any():
        raise ValueError("duplicate IDs or missing values")
    labels,y=np.unique(df.model,return_inverse=True)
    x=df.text.to_numpy()
    if len(labels)!=18: raise ValueError("expected 18 classes")
    splits=list(GroupKFold(a.folds).split(x,y,df.prompt_id))
    dest=Path(a.out)
    dest.mkdir(exist_ok=False,parents=True)
    def run(pair):
        k,(tr,va)=pair
        assert not set(df.prompt_id.iloc[tr]) & set(df.prompt_id.iloc[va])
        if len(set(y[tr]))!=18: raise ValueError("missing training class")
        sty=style73(x,tr,va,y)
        out={}
        for feat in ['char','word']:
            for c in a.C:
                z=model(feat,'svm',c).fit(x[tr],y[tr]).decision_function(x[va])
                for w in a.style:
                    out[feat,c,w]=((1-w)*z+w*sty).argmax(1)
        return va,out
    with threadpool_limits(1),ThreadPoolExecutor(a.workers) as pool:
        parts=list(pool.map(run,enumerate(splits)))
    ix=np.concatenate([v for v,_ in parts])
    assert np.array_equal(np.sort(ix),np.arange(len(df)))
    records=[]
    pred={}
    for cfg in parts[0][1]:
        p=np.concatenate([o[cfg] for _,o in parts])[np.argsort(ix)]
        pred[str(cfg)]=labels[p]
        records.append([*cfg,balanced_accuracy_score(y,p)])
    scores=pd.DataFrame(records,columns=['feature','C','style','macro_recall']).sort_values('macro_recall',ascending=False)
    scores.to_csv(dest/'scores.csv',index=False)
    pd.DataFrame(pred,index=df.id).to_csv(dest/'oof.csv')
    print(scores.head(3).to_string(index=False))

if __name__=='__main__':
    main()
