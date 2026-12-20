import hashlib,os,subprocess,sys,time
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
root=Path('fusion/rapid17')
root.mkdir(exist_ok=True,parents=True)
files=['rapid17.py','qa_eval.py','strict.py','kernels.py','data/train.csv','qa/oof__q38r4__oof.npz','qa/oof_all.parquet','fusion/distil15.npz','qa/distinct.dll']+sorted(str(p) for p in Path('qa').glob('*.features.npy'))
def hash_inputs():
 h=hashlib.sha256()
 for name in files:
  h.update(Path(name).read_bytes())
 return h.hexdigest()
def run(*cmd):
 start=time.perf_counter()
 subprocess.run([sys.executable,*cmd],check=True)
 print('seconds',cmd[0],round(time.perf_counter()-start,2),flush=True)
stamp=root/'cache.sha256'
sig=hash_inputs()
if not stamp.exists() or stamp.read_text()!=sig or '--fit' in sys.argv or not all((root/f'fold{i}.npz').exists() for i in range(6)):
 stamp.unlink(missing_ok=True)
 run('rapid17.py','fit')
 run('screen17.py')
 run('dp17.py')
 run('-c','from rapid17 import train;train(5)')
 assert hash_inputs()==sig
 stamp.write_text(sig)
else:
 run('screen17.py')
 if '--full' in sys.argv or not (root/'dp_locked.txt').exists():run('dp17.py')
run('verify17.py')
if '--full' in sys.argv:
 run('stress17.py')
 run('cluster17.py')
 run('duel17.py')
 run('audit17.py')
print(root.resolve())
