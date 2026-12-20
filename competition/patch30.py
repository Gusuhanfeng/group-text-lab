import json,difflib,pathlib
T=pathlib.Path('fusion/local30')
nb=json.loads(pathlib.Path('fusion/local28/paysis_v1.ipynb').read_text(encoding='utf-8-sig'))
patch=[]
for k,changes in [(35,[('"0.40"','"0.32"')]),(47,[('0.5 * cov + 0.25 * np.cov((first - second).T)','cov'),('0.55 * cov + 0.45','0.15 * cov + 0.85')])]:
 s=''.join(nb['cells'][k]['source'])
 new=s
 for a,b in changes:
  assert new.count(a)==1
  new=new.replace(a,b)
 if k==47:
  start=new.index('    if method == "paired":',new.index('    cov = (np.cov'))
  new=new[:start]+new[new.index('    shrunk =',start):]
  compile(new.split('\n',1)[1],'<contrast>','exec')
 patch.extend(difflib.unified_diff(s.splitlines(True),new.splitlines(True),f'V1/cell{k}',f'candidate/cell{k}'))
(T/'candidate.diff').write_text(''.join(patch),encoding='utf8')
