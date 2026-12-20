from pathlib import Path
import json
r=Path('fusion/local71')
_,threshold,amount=json.loads((r/'selected.json').read_text())[0]
n=json.loads(Path('fusion/local60/Priority60.ipynb').read_text('utf8'))
c=n['cells'][48]
s=''.join(c['source'])
s=s.replace('def correct33(',Path('adaptive71.py').read_text('utf-8-sig')+'\ndef correct33(')
anchor='    protected=np.array([x.startswith'
assert s.count(anchor)==1
s=s.replace(anchor,f'    h=adaptive71(z,h,labels,g,{threshold},{amount})\n'+anchor)
compile(s.split('\n',1)[1],'duel_apply','exec')
c['source']=s.splitlines(True)
(r/'V10d.ipynb').write_text(json.dumps(n,ensure_ascii=False),encoding='utf8')
