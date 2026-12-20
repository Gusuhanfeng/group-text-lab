import json,requests,pathlib,difflib
d=pathlib.Path('fusion/local30')
r=requests.get('https://www.kaggle.com/api/v1/kernels/pull/kozykappa/lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20',timeout=22);r.raise_for_status()
z=r.json();nb=json.loads(z['blob']['source']);print(z['metadata']['currentVersionNumber'])
s='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
v=json.loads(pathlib.Path('fusion/local28/paysis_v1.ipynb').read_text(encoding='utf8'))
old='\n'.join(''.join(c['source']) for c in v['cells'] if c['cell_type']=='code')
delta=[l for l in difflib.unified_diff(old.splitlines(),s.splitlines(),n=0) if l[:1] in '+-']
(d/'public_delta.txt').write_text('\n'.join(delta),encoding='utf8')
print(len(delta),[l[:145] for l in delta if any(k in l.lower() for k in ['weight','2.2','2.0','0.754','alpha','27b'])][:18])
print(s[:380])
