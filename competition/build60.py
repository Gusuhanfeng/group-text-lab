import json,ast
from pathlib import Path
root=Path('fusion/local60')
nb=json.loads(Path('fusion/local43/Calibrated43.ipynb').read_text('utf8'))
def get(i):return ''.join(nb['cells'][i]['source'])
def put(i,s):nb['cells'][i]['source']=s.splitlines(True)
def change(i,a,b):
 s=get(i);assert s.count(a)==1,(i,a);put(i,s.replace(a,b))
put(2,get(2)+'\n'+Path('policy60.py').read_text())
change(31,'TOKEN_LIMIT = 184_000','TOKEN_LIMIT = int(os.environ.get("NTL_GLM_LIMIT60","184000"))\nassert TOKEN_LIMIT in (73600,110400,147200,184000)')
put(35,'''if not FAST_COMMIT:
    tokens60,g60,k60,c60,a60=plan60(time.monotonic()-NOTEBOOK_STARTED)
    V1_ENV["NTL_GLM_LIMIT60"]=str(tokens60)
    print("GLM plan",tokens60,flush=True)
'''+get(35)+'''
    require60(report)
''')
for i,old,new in [(35,26300,'g60'),(41,27600,'k60'),(43,29200,'c60'),(49,30600,'a60')]:
 change(i,f'NOTEBOOK_STARTED,{old},',f'NOTEBOOK_STARTED,{new},')
 if i in [41,43]:
  need=1250 if i==41 else 1450
  field='kimi_report' if i==41 else '_clm_report'
  change(i,'if not FAST_COMMIT:\n',f'if not FAST_COMMIT and {new}-(time.monotonic()-NOTEBOOK_STARTED)>={need}:\n')
  put(i,get(i)+f'\nelif not FAST_COMMIT:\n    {field}=dict(status="skipped",reason="reserve pair review")\n')
put(54,get(54)+'''
if FAST_COMMIT:
    for elapsed60,expected60 in [(0,184000),(21500,147200),(23000,110400),(25000,73600)]:
        assert plan60(elapsed60)[0]==expected60
    require60(dict(status="applied"))
    try:
        require60(dict(status="fallback_s10"))
    except RuntimeError:
        print("PRIORITY60_OK",flush=True)
    else:
        raise AssertionError("fallback accepted")
''')
for i,c in enumerate(nb['cells']):
 if c['cell_type']=='code':
  c.update(outputs=[],execution_count=None)
  s=get(i);compile(s.split('\n',1)[1] if s.startswith('%%') else s,str(i),'exec')
  if i in (35,41,43,49):
   call=next(x for x in ast.walk(ast.parse(s)) if isinstance(x,ast.Call) and getattr(x.func,'id','')=='guarded36')
   compile(ast.literal_eval(call.args[0]),str(i),'exec')
(root/'Priority60.ipynb').write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
print('compiled')
