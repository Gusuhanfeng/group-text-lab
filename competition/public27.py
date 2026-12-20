import json,requests,pathlib
d=pathlib.Path('fusion/local27')
for file,slug in [('pub','paysis/ntl-743-pub27lp20'),('vote','kirilltym/glm-kimi-atlas-which-vote-changed-the-score')]:
 f=d/(file+'.json')
 if not f.exists():
  r=requests.get('https://www.kaggle.com/api/v1/kernels/pull/'+slug,timeout=20);r.raise_for_status();r.json();f.write_bytes(r.content)
 z=json.loads(f.read_text('utf8'));nb=json.loads(z['blob']['source']);print(file,z['metadata']['currentVersionNumber'])
 s='\n'.join(''.join(c['source']) for c in nb['cells'])
 (d/(file+'.txt')).write_text(s,encoding='utf8')
 print(s[:850].encode('ascii','replace').decode())
 print([l[:110] for l in s.splitlines() if any(k in l.lower() for k in ['lp27','27b_weight','27_weight','q27_weight','atlas_weight','gsq_share','lp_weight','q27_lp'])][:14])
