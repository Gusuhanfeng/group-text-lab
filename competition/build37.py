import json
from pathlib import Path
T=Path('fusion/local37')
n=json.loads(Path('fusion/local36/LP22JointBudget.ipynb').read_text('utf8'))
print({k:v for k,v in n['metadata']['kaggle'].items() if k!='dataSources'}.__str__()[:300])
s="""if FAST_COMMIT:
    import sys, tempfile
    def preview37():
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.parquet'
            original=validate_submission(OUT)
            original.to_parquet(path,index=False)
            ns=dict(OUT=path,validate_submission=validate_submission,sys=sys)
            for cmd in ["budget36.run([sys.executable,'-c','import time;time.sleep(20)'])","budget36.Popen([sys.executable,'-c','import time;time.sleep(20)']).wait()"]:
                guarded36("OUT.write_bytes(b'invalid')\\n"+cmd,ns,time.monotonic(),.5,'report')
                assert ns['report']['reason']=='Expired()'
                assert validate_submission(path).equals(original)
                assert all(p.poll() is not None for p in ns['budget36'].children)
            guarded36("budget36.run([sys.executable,'-c','pass'],check=True)\\nreport={'status':'ok'}",ns,time.monotonic(),12,'report')
            assert ns['report']['status']=='ok'
            assert validate_submission(OUT).equals(original)
            print('BUDGET37_OK run timeout, wait timeout, restore, normal',flush=True)
    preview37()
"""
c=n['cells'][54];c['source']=s.splitlines(True)+c['source']
compile(''.join(c['source']),'54','exec')
n['metadata']['kaggle']['isInternetEnabled']=False
n['metadata']['kaggle']['isGpuEnabled']=True
(T/'Budget37.ipynb').write_text(json.dumps(n,ensure_ascii=False),encoding='utf8')
