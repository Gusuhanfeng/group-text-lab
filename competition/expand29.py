from pathlib import Path
s=Path('grid29.py').read_text()
x=Path('fresh28.py').read_text()
s=s.replace('from fit28 import *',x[:x.index('def matched')])
s=s[:s.index(' for f in sorted')]+""" with load(f'fusion/nested18/{seed}/{k}.npz') as z:
  assert np.array_equal(b,z['ix'])
  raw=.65*(q[b]+.5*z['atlas']+.25*z['deb'])
 rng=np.random.default_rng(seed*83+k)
 for rep in range(24):
  scene=['even','uneven','few_glm','many_glm'][rep%4]
  rates=rng.uniform(.18,1,18)
  if scene=='even':rates[:]=.55
  if scene=='few_glm':rates[9:11]=.15
  if scene=='many_glm':rates[9:11]=1.
"""+x[x.index('  m=np.concatenate'):x.index('  z=.6*')]+s[s.index('  z=.6*'):]
s=s[:s.index("  for alpha in")]+"""  for cov in [.20,.25,.30,.35]:
   variants['coverage'+str(cov)]=mix(.55,cov)
  for alpha in [.45,.65]:
   variants['alpha'+str(alpha)]=mix(alpha)
"""+s[s.index('  ab=np.sort'):]
s=s.replace('  z=.6*','  j=np.arange(len(ix));z=.6*')
s=s.replace('for key,h in heads.items():',"for key in ['old','prefix0.01']:\n   h=heads[key]").replace('for wt in [.25,.5,.7,1.]:','for wt in [.25,.7]:').replace("sc.append(f.stem.split('_')[-1])","sc.append(scene)").replace("O/f'grid","O/f'fresh")
Path('confirm29.py').write_text(s)
a=Path('audit29.py').read_text().replace('grid*.npz','fresh*.npz').replace('/300','/240').replace('results.csv','confirm.csv').replace('.min(1)','.min(axis=1)').replace("print('pass'",'''print(r.query("head=='coverage0.25' and atlas in [.2,.32,.44]").round(6).to_string(index=False))
print('pass' ''')
Path('verify29.py').write_text(a)
