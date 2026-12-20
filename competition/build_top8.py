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
import numpy as np,pandas as pd
q=np.load('qa/oof__q38r4__oof.npz',allow_pickle=False)
tr=pd.read_csv('data/train.csv')
ids=tr.loc[tr.prompt_id.isin(tr.prompt_id.drop_duplicates().sample(4,random_state=11)),'id'].tolist()
scores=pd.DataFrame(q['lp'],index=q['ids'],columns=q['labels']).loc[ids,json.loads(Path('fusion/heads.json').read_text())['names']].values
timing=json.dumps(dict(ids=ids,scores=scores.round(5).tolist()))
pre=[cell('%%writefile '+n+'\n'+v) for n,v in [('distinct.cpp',cpp),('dp_fusion.py',dp),('timing.json',timing)]+[(n,Path('fusion',n).read_text('utf8')) for n in ['top8.py','run8.py','reader8.py','heads.json']]]
pre.append(cell(Path('fusion/stage8.py').read_text('utf8')))
cells[37:37]=pre
cells[0:0]=[cell("""# Name That LLM — Top 8 ATLAS benchmark
Experimental extension of lightningv08's 0.734 Qwen3.8-27B + GLM + GPT Style Pairs. Original notes below refer to the upstream notebook. Calibration uses [Qwen OOF](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-code/versions/1). The extension scores eight candidates before group matching with Harshita Kumari's [ATLAS 4B v1](https://www.kaggle.com/datasets/harshitakumari256/ntl-atlas-bundle/versions/1), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Inspired by [Kirill Tymchishin's V27](https://www.kaggle.com/code/kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets?scriptVersionId=381952214). No scores claimed for this variant.
""",'markdown')]
cells[-2]=cell(''.join(cells[-2]['source']).replace("variant='calibration'","variant='top8_benchmark_candidate'"))
m=nb['metadata']['kaggle']
assert not m['isInternetEnabled']
m['dataSources'].append(dict(sourceType='datasetVersion',sourceId=21159757))
for i,c in enumerate(cells):
    c['id']='ntl-%03d'%i
    if c['cell_type']!='code':continue
    s=''.join(c['source'])
    if s.startswith('%%writefile distinct.cpp') or s.partition('\n')[0].endswith('.json'):continue
    if s.startswith('%%writefile'):s=s.split('\n',1)[1]
    ast.parse(s,filename=str(i))
nb['nbformat_minor']=5
Path('fusion/top8_benchmark.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
print(len(cells),len(m['dataSources']),hashlib.sha256(src.read_bytes()).hexdigest())
