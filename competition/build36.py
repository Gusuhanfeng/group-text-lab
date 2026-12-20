from pathlib import Path
import json
T=Path('fusion/local36')
nb=json.loads(Path('fusion/local33/LP22Joint.ipynb').read_text('utf8'))
def get(i):return ''.join(nb['cells'][i]['source'])
def put(i,s):
 compile(s.split('\n',1)[1] if s.startswith('%%') else s,str(i),'exec')
 nb['cells'][i]['source']=s.splitlines(True)
put(2,get(2)+'\n'+Path('budget36.py').read_text())
for i,mod,field,end in [(35,None,'report',26300),(41,'kimi_apply','kimi_report',27600),(43,None,'_clm_report',29200),(49,'duel_apply','atlas_report',30600)]:
 code=get(i)
 if mod:
  code='import '+mod+'\n'+mod+'.subprocess=budget36\n'+code
 elif i==43:code=code.replace('    CLM_MAX_CHANGED, CLM_BS =','    subprocess=budget36\n    CLM_MAX_CHANGED, CLM_BS =')
 else:code='subprocess=budget36\n'+code
 compile(code,str(i),'exec')
 body=f'if not FAST_COMMIT:\n    guarded36({code!r},globals(),NOTEBOOK_STARTED,{end},{field!r})\n'
 if i==35:body+='    (V1_OUT / "report.json").write_text(json.dumps(report))\n'
 put(i,body)
for c in nb['cells']:
 if c['cell_type']=='code':c.update(outputs=[],execution_count=None)
(T/'LP22JointBudget.ipynb').write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
