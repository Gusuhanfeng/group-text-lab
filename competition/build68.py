import json,ast
from pathlib import Path
from blend68 import blend68
import numpy as np
p=Path('fusion/local68')
for key,a,b in json.loads((p/'selected.json').read_text()):
 v9=key=='V9'
 n=json.loads(Path('fusion/'+('local33/LP22Joint' if v9 else 'local60/Priority60')+'.ipynb').read_text('utf8'))
 c=n['cells'][48]
 s=''.join(c['source'])
 assert s.count('def correct33(')==1
 s=s.replace('def correct33(',Path('blend68.py').read_text('utf-8-sig')+'\ndef correct33(')
 anchor='    protected=np.array([x.startswith'
 assert s.count(anchor)==1
 s=s.replace(anchor,f"    h=blend68(z,h,h,labels,frame.text.str.len().to_numpy(),'{key}',{a},{b})\n"+anchor)
 c['source']=s.splitlines(True)
 for i,c in enumerate(n['cells']):
  if c['cell_type']!='code':continue
  c.update(outputs=[],execution_count=None)
  src=''.join(c['source'])
  if src.startswith('%%'):src=src.split('\n',1)[1]
  compile(src,str(i),'exec')
  if i==48:
   env={'np':np}
   exec(ast.get_source_segment(src,next(x for x in ast.parse(src).body if getattr(x,'name','')=='blend68')),env)
   labels=['claude-a','gemini-b','qwen-c']
   z=np.eye(3)
   for lengths in [[1,1,1],[0,50,100]]:
    test=env['blend68'](z,z+1,z+1,labels,lengths,key,a,b)
    assert np.isfinite(test).all() and np.allclose(test,blend68(z,z+1,z+1,labels,lengths,key,a,b))
    assert np.allclose(test-z,np.array({'V9':[a]*3,'V10':[b,a,1.],'V11':[a,a if lengths[0] else (a+b)/2,a if lengths[0] else b]}[key])[:,None])
 meta=n['metadata']['kaggle']
 meta.update(isInternetEnabled=False,isGpuEnabled=True)
 print(key,meta['accelerator'],len(meta['dataSources']))
 (p/(key+'.ipynb')).write_text(json.dumps(n,ensure_ascii=False),encoding='utf8')
