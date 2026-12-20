from pathlib import Path
import json,subprocess,sys,time,os
import pandas as pd,numpy as np
subprocess.run(['g++','-shared','-fPIC','-O3','-mpopcnt','distinct.cpp','-o','distinct.so'],check=True)
from run8 import run8
def evaluate8():
    heads=json.loads(Path('heads.json').read_text())
    names=heads['names']
    if FAST_COMMIT:
        sample=json.loads(Path('timing.json').read_text())
        frame=pd.read_csv(Path(DATA)/'train.csv',dtype={'id':str}).set_index('id').loc[sample['ids']].reset_index()
        z=np.array(sample['scores'])
        groups=pd.factorize(frame.prompt_id)[0]
        old=z.argmax(1)
        pred=run8(_clm_find()[1],frame,z,old,groups,heads,time.time()+850,True,'fixed')
        assert pred.shape==old.shape
        print('TOP8 GPU BENCHMARK PASSED; timing only, no validation score',flush=True)
    else:
        deadline=NB_T0+9*3600-300
        if deadline-time.time()<240:
            print('Top8 skipped due to time budget')
            return
        frame=pd.read_csv(V1_TEST_CSV,dtype={'id':str})
        sub=pd.read_parquet(OUT)
        report=Path(V1_OUT)/'report.json'
        src=CLM_POST if report.exists() and json.loads(report.read_text()).get('status')=='applied' else FINAL_LOGITS
        with np.load(src,allow_pickle=False) as d,np.load('/kaggle/temp/groups_fusion.npz',allow_pickle=False) as g:
            assert frame.id.tolist()==sub.id.tolist()==d['ids'].tolist()==g['ids'].tolist()
            groups=g['groups']
            z=d['logits'][:,[d['labels'].tolist().index(n) for n in names]]
        old=np.array([names.index(s) for s in sub.model])
        pred=run8(_clm_find()[1],frame,z,old,groups,heads,deadline,False,'fixed')
        sub['model']=np.array(names)[pred]
        tmp=str(OUT)+'.tmp'
        sub.to_parquet(tmp,index=False)
        assert pd.read_parquet(tmp).equals(sub)
        os.replace(tmp,OUT)
if FAST_COMMIT:evaluate8()
else:
    try:evaluate8()
    except Exception as e:print('Top8 preserved baseline',repr(e))
