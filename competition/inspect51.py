import json,pathlib,ast,hashlib
p=next((pathlib.Path.home()/'Downloads').glob('name-that-llm-5*ipynb'))
n=json.loads(p.read_text('utf8'))
m=n['metadata']['kaggle']
print(m.keys())
print(m['dataSources'][:2])
for i,c in enumerate(n['cells']):
 if c['cell_type']!='code':continue
 s=''.join(c['source'])
 if 'preview' in s.lower():print(i,[x.strip()[:95] for x in s.splitlines() if 'preview' in x.lower() and 'gemini' not in x][:3])
for i,c in enumerate(n['cells']):
 s=''.join(c['source'])
 lines=[x.strip()[:100] for x in s.splitlines() if any(k in x.lower() for k in ('prior','odds','inclusion','prevalence','logit_adj','posterior(')) and not x.lstrip().startswith('#')]
 if lines:print(i,lines[:7])
s=''.join(n['cells'][25]['source'])
for i,x in enumerate(s.splitlines()):
 if any(k in x for k in ['MIX_FROM','exact','distinct','posterior','marg =','target =','rho =']):print(i,x[:105])
print('\n'.join(s.splitlines()[405:445]))
for c in n['cells']:
 for x in ''.join(c['source']).splitlines():
  if any(k in x for k in ['3600','BUDGET_S','9 * 60','9*60','8.8 *','8.8*']) and len(x)<140:print(x[:130])
