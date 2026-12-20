from pathlib import Path
import json,ast
nb=json.loads(Path('v21_guarded.ipynb').read_text(encoding='utf8'))
c=nb['cells']
def patch(i,start,addition):
 s=''.join(c[i]['source']);assert s.count(start)==1
 c[i]['source']=s.replace(start,start+addition).splitlines(True)
patch(21,'tot = sum(LP.values())',"""
if 'deb' in LP:
    try:
        np.savez('/kaggle/temp/fusion23.npz',ids=np.asarray(test.id,dtype='U'),labels=np.asarray(LABELS,dtype='U'),groups=Gte,deb=LP['deb'])
    except Exception as exc:
        log('fusion context unavailable',repr(exc))
""")
patch(43,'            report["review_error"] = repr(exc)[:200]',"""
        try:
            import fusion23
            original=np.array([labels.index(x) for x in prior.model])
            report['fusion']=fusion23.finalize(output,frame,labels,logits,original,locked,keep_kimi,captured,validate)
        except Exception as exc:
            report['fusion_skip']=repr(exc)[:200]
""")
patch(47,"    print('Checkpoint restore OK',len(validate_submission(OUT)))","\n"+Path('valid23.py').read_text())
patch(1,''.join(c[1]['source']),"\n\nValidation fork. The visible run compares grouped training folds using GPU encoder features and archived ATLAS likelihoods. The competition path retains the V2 readers and applies guarded corrections after ATLAS.")
c.insert(43,dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=('%%writefile fusion23.py\n'+Path('fusion23.py').read_text()).splitlines(True),id='fusion23'))
for i,z in enumerate(c):
 if z['cell_type']!='code':continue
 s=''.join(z['source'])
 if s.startswith('%%writefile'):
  name,s=s.split('\n',1)
  if not name.endswith('.py'):continue
 ast.parse(s)
Path('NTL_V2_Fusion23.ipynb').write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
print(len(c),nb.get('metadata',{}).keys())
