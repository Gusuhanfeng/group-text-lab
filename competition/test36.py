from budget36 import *
from tempfile import TemporaryDirectory
import sys
with TemporaryDirectory() as root:
 out=Path(root)/'out'
 out.write_text('valid')
 def validate(p):assert p.read_text() in ('valid','new')
 ns=dict(OUT=out,validate_submission=validate,sys=sys)
 for s in ["budget36.run([sys.executable,'-c','import time;time.sleep(12)'])","budget36.Popen([sys.executable,'-c','import time;time.sleep(12)']).wait()","raise ValueError()","pass"]:
  t=time.monotonic()
  guarded36("OUT.write_text('bad')\n"+s,ns,t,.25,'report')
  assert out.read_text()=='valid' and time.monotonic()-t<3
 guarded36("OUT.write_text('new')",ns,time.monotonic(),-1,'report')
 assert out.read_text()=='valid'
 guarded36("assert budget36.run(['echo','ok'],capture_output=True,text=True,check=True).stdout.strip()=='ok'\nOUT.write_text('new')",ns,time.monotonic(),3,'report')
 assert out.read_text()=='new'
 print('6 tests passed')
