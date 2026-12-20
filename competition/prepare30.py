from pathlib import Path
import json
T=Path('fusion/local30')
nb=json.loads(Path('fusion/local28/NTL_Paysis_28.ipynb').read_text('utf8'))
a,b=(T/'public_delta.txt').read_text('utf8').splitlines()[-2:]
assert a.startswith('-') and b.startswith('+') and a[1:].replace('2.0','2.2')==b[1:]
count=0
for cell in nb['cells']:
 s=''.join(cell['source'])
 count+=s.count(a[1:])
 cell['source']=s.replace(a[1:],b[1:]).replace('lp_weight=2.0','lp_weight=2.2').splitlines(True)
assert count==1
out=T/'NTL_Paysis_LP22_preview.ipynb'
out.write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
assert b[1:] in out.read_text('utf8').replace('\\"','"')
