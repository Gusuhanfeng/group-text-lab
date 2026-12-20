import json,ast,hashlib
from pathlib import Path
src=next((Path.home()/'Downloads').glob('0-734*.ipynb'))
nb=json.loads(src.read_text('utf8'))
cells=nb['cells']
def cell(s,kind='code'):
    c=dict(cell_type=kind,metadata={},source=s.splitlines(True))
    if kind=='code':c.update(outputs=[],execution_count=None)
    return c
for c in cells:
    if c['cell_type']=='code':c.update(outputs=[],execution_count=None)
s=''.join(cells[23]['source'])
assert s.count('\nLP = {}\n')==1
cells[23]=cell(s.replace('\nLP = {}\n',"\nnp.savez('/kaggle/temp/groups_fusion.npz',ids=test.id.astype(str).values.astype('U'),groups=Gte)\nLP = {}\n"))
cpp=Path('qa/distinct.cpp').read_text().replace('__declspec(dllexport) ','')
dp=Path('qa_eval.py').read_text().split('if __name__')[0].replace('from strict import *','import numpy as np\nfrom pathlib import Path').replace('qa/distinct.dll','distinct.so')
pre=[cell('%%writefile '+n+'\n'+s) for n,s in [('rules_fusion.py',Path('fusion/rules.py').read_text()),('worker_fusion.py',Path('fusion/worker.py').read_text()),('distinct.cpp',cpp),('dp_fusion.py',dp)]]
pre.append(cell("""import subprocess,sys,time,os
subprocess.run(['g++','-shared','-fPIC','-O3','-mpopcnt','distinct.cpp','-o','distinct.so'],check=True)
from dp_fusion import post
import numpy as np
assert np.allclose(post(np.zeros((6,18))),1/18)
if FAST_COMMIT:
    from worker_fusion import assets
    assets()
    _clm_find()
    import torch
    if torch.cuda.is_available():
        subprocess.run([sys.executable,'-c', '''
from worker_fusion import assets,read_pairs
from pathlib import Path
import sys,pandas as pd,numpy as np,time
b,cfg=assets()
seq=pd.read_csv(Path(sys.argv[1])/'train.csv').text.iloc[:2].tolist()
scores=read_pairs(Path(sys.argv[2]),b,cfg,seq, np.array([[0,1],[2,3]]),time.time()+600)
assert scores.shape==(2,2) and np.isfinite(scores).all() and (scores<=0).all() and (scores[:,0]!=scores[:,1]).any()
print('ATLAS GPU preflight passed')
''',str(DATA),str(_clm_find()[1])],env=_clm_env(0),check=True,timeout=720)
    else:
        print('GPU preflight unavailable')
else:
    _report_path=Path(V1_OUT)/'report.json'
    _used_post=_report_path.exists() and json.loads(_report_path.read_text()).get('status')=='applied'
    _pred_path=CLM_POST if _used_post else FINAL_LOGITS
    _stop=NB_T0+9*3600-300
    if _stop-time.time()>180:
        try:
            subprocess.run([sys.executable,'worker_fusion.py',str(DATA),str(OUT),str(_pred_path),str(_clm_find()[1]),str(_stop)],env=_clm_env(0),timeout=_stop-time.time()+45,check=True)
        except (subprocess.SubprocessError,OSError) as err:
            print('Fusion failed; preserved baseline',repr(err))
    else:
        print('Insufficient runtime remaining; preserved baseline')
"""))
cells[37:37]=pre
cells[0:0]=[cell("""# Name That LLM — exact assignment and ATLAS review
Experimental extension of lightningv08's 0.734 Qwen3.8-27B + GLM + GPT Style Pairs. Original notes below refer to the upstream notebook. The new stage compares posterior assignments for groups of 6–18 and scores close pairs with Harshita Kumari's [ATLAS 4B v1](https://www.kaggle.com/datasets/harshitakumari256/ntl-atlas-bundle/versions/1), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Inspired by [Kirill Tymchishin's V27](https://www.kaggle.com/code/kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets?scriptVersionId=381952214). No scores claimed for this variant.
""",'markdown')]
cells[-2]=cell(''.join(cells[-2]['source']).replace("variant='calibration'","variant='exact_atlas_candidate'"))
m=nb['metadata']['kaggle']
assert not m['isInternetEnabled']
m['dataSources'].append(dict(sourceType='datasetVersion',sourceId=21159757))
for i,c in enumerate(cells):
    c['id']='ntl-%03d'%i
    if c['cell_type']!='code':continue
    s=''.join(c['source'])
    if s.startswith('%%writefile distinct.cpp'):continue
    if s.startswith('%%writefile'):s=s.split('\n',1)[1]
    ast.parse(s,filename=str(i))
nb['nbformat_minor']=5
Path('fusion/exact_atlas.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
print(len(cells),len(m['dataSources']),hashlib.sha256(src.read_bytes()).hexdigest())
