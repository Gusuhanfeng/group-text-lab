import hashlib,json,pathlib
p=next((pathlib.Path.home()/'Downloads').glob('name-that-llm-atlas-0-44*.ipynb'))
nb=json.loads(p.read_text('utf8'))
m=nb['metadata']['kaggle']
print(m['isInternetEnabled'],len(m['dataSources']),hashlib.sha256(p.read_bytes()).hexdigest())
for i,c in enumerate(nb['cells']):
 s=''.join(c['source'])
 if c['cell_type']!='code':continue
 for x in s.splitlines():
  if any(k in x for k in ['PAIR_FUSION','PROBE_WEIGHT =','WEIGHT = 0.44','JOINT_FAMILIES =','def fuse_pair','def choose(','if FAST_COMMIT','to_parquet(','def sizes(','def validate(']): print(i,x.strip()[:120])
s=''.join(nb['cells'][48]['source'])
print(s[s.index('def fuse_pair'):s.index('def propose')][:2100])
print(''.join(nb['cells'][50]['source'])[:660])
for i in [30,31,32,33,34,35]:
 s=''.join(nb['cells'][i]['source'])
 print(i,s[:68], [x.strip()[:90] for x in s.splitlines() if ('probe' in x.lower() or 'oof' in x.lower())][:4])
