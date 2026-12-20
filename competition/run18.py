from pathlib import Path
import sys,subprocess,os,hashlib
os.chdir(Path(__file__).resolve().parent)
root=Path('fusion/nested18')
def run(*args):subprocess.run([sys.executable,*args],check=True)
if '--audit' not in sys.argv:
 for seed in ('18031','18079'):
  for step in ('fit18','search18','swaps18','avg18'):
   run(step+'.py',seed)
run('audit18.py')
run('check18.py')
