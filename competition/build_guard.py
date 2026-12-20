from pathlib import Path
import json,hashlib,ast,uuid
p=next((Path.home()/'Downloads').glob('name-that-llm-atlas-0-44*.ipynb'))
assert hashlib.sha256(p.read_bytes()).hexdigest()=='9680e1209981c3a810d18556b041abe771de6441368d62c93d59f5fa0cd1f070'
nb=json.loads(p.read_text('utf8'))
cells=nb['cells']
C=[''.join(c['source']) for c in cells]
def replace(i,a,b):
 assert C[i].count(a)==1
 C[i]=C[i].replace(a,b)
replace(31,'TOKEN_LIMIT = 184_000','TOKEN_LIMIT = int(os.environ.get("NTL_GLM_CAP", "184000"))')
replace(30,'KIMI_POSITIONS = 104_000','import os\nKIMI_POSITIONS = int(os.environ.get("NTL_KIMI_CAP", "104000"))')
replace(48,'MAX_POSITIONS = 500_000','MAX_POSITIONS = int(os.environ.get("NTL_ATLAS_CAP", "500000"))')
replace(41,'if USE_KIMI:', 'if USE_KIMI and left() >= 3600:')
replace(49,'if USE_ATLAS:', 'if USE_ATLAS and left() >= 540:')
replace(43,'_clm_report = _clm_member(OUT, V1_TEST_CSV, V1_OUT, FINAL_LOGITS, NB_T0, CLM_DIR)', '_clm_report = _clm_member(OUT, V1_TEST_CSV, V1_OUT, FINAL_LOGITS, NB_T0, CLM_DIR) if left() >= 1350 else dict(status="skipped")')
guard="""import os, signal, subprocess, sys, time, shutil
from pathlib import Path

def supervise(cmd, end):
    if end <= time.monotonic():
        return "skipped"
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        code = proc.wait(timeout=max(0.,end-time.monotonic()))
        return "ok" if code == 0 else f"exit-{code}"
    except subprocess.TimeoutExpired:
        return "timeout"
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=15)

def snapshot(src, dest, validate):
    validate(src)
    temp = Path(dest).with_suffix(".partial")
    shutil.copyfile(src, temp)
    validate(temp)
    os.replace(temp, dest)

def caps(seconds):
    if seconds >= 13200: return 184000,104000,500000
    if seconds >= 9600: return 153000,78000,405000
    return 128000,58000,320000
"""
worker="""import sys, re, shutil, glob, subprocess
import numpy as np
from v21_budget import snapshot
""" + C[3]+ '\n'+C[8]+"""
assert not FAST_COMMIT
NB_T0 = float(os.environ["NTL_START_TIME"])
FINAL_LOGITS = "/kaggle/temp/final-logits.npz"
def left():
    return float(os.environ["NTL_STOP"]) - time.monotonic()
def checkpoint(stage):
    snapshot(OUT, os.environ["NTL_SAFE"], validate_submission)
    print("Checked",stage,"seconds left",int(left()),flush=True)
with np.load(FINAL_LOGITS,allow_pickle=False) as z:
    base_class_order=z["labels"].astype(str)
"""
for i in [23,34,35,37,41,43,49]:
 worker+='\n'+C[i]+'\n'
 if i in [35,37,41,43,49]:worker+=f'checkpoint({i})\n'
control="""from v21_budget import supervise, snapshot, caps
import sys, os, time
from tempfile import TemporaryDirectory
with TemporaryDirectory(dir='/kaggle/working') as job:
    safe = Path(job)/'checked.parquet'
    snapshot(OUT,safe,validate_submission)
    if FAST_COMMIT:
        end=time.monotonic()
        assert supervise([sys.executable,'-c','pass'],end-1)=='skipped'
        assert supervise([sys.executable,'-c','pass'],end+10)=='ok'
        assert supervise([sys.executable,'-c','raise SystemExit(7)'],end+15)=='exit-7'
        assert supervise([sys.executable,'-c','import time; time.sleep(60)'],time.monotonic()+1)=='timeout'
        import torch
        assert torch.cuda.device_count()==2
        print("Budget tests OK",torch.cuda.get_device_name(0),torch.cuda.get_device_name(1))
    else:
        end=NOTEBOOK_STARTED+8*3600+40*60
        available=end-time.monotonic()
        limits=caps(available)
        os.environ.update(NTL_SAFE=str(safe),NTL_START_TIME=str(NB_T0),NTL_STOP=str(end),
                          NTL_GLM_CAP=str(limits[0]),NTL_KIMI_CAP=str(limits[1]),NTL_ATLAS_CAP=str(limits[2]))
        print('Optional seconds',int(available),'limits',limits,flush=True)
        status=supervise([sys.executable,'-u','v21_optional.py'],end) if available>=2500 else 'skipped'
        print("Optional pipeline",status,flush=True)
    snapshot(safe,OUT,validate_submission)
    assert validate_submission(OUT).equals(validate_submission(safe))
    print('Checkpoint restore OK',len(validate_submission(OUT)))
"""
def code(source):
 return dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=source.splitlines(True),id=uuid.uuid4().hex[:8])
result=[]
for i in range(51):
 if i in (23,34,35,37,41,43,49):continue
 if i==1:
  result.append(dict(cell_type='markdown',metadata={},source=['Runtime revision of mizeroluckygall V21. The optional stages share a deadline. Each completed stage saves a validated checkpoint.'],id=uuid.uuid4().hex[:8]))
 if cells[i]['cell_type']=='markdown':result.append(cells[i])
 else:result.append(code(C[i]))
result.extend(map(code,['%%writefile v21_budget.py\n'+guard,'%%writefile v21_optional.py\n'+worker,control,C[52]]))
result.extend(cells[53:])
for c in result:
 if c['cell_type']!='code':continue
 s=''.join(c['source'])
 if s.startswith('%%writefile'):
  name,s=s.split('\n',1)
  if name.endswith('.json'):json.loads(s);continue
 compile(s,'cell','exec')
nb['cells']=result
assert not nb['metadata']['kaggle']['isInternetEnabled']
Path('v21_guarded.ipynb').write_text(json.dumps(nb,ensure_ascii=False),'utf8')
Path('v21_budget.py').write_text(guard,'utf8')
print(Path('v21_guarded.ipynb').resolve(),len(result))
